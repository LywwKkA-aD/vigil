"""Checks by the tool a file is meant for, before a final answer is accepted: OpenTofu files must parse, a sudoers
drop-in must pass visudo, an Ansible playbook must pass the syntax check. Each runs in the sandbox and reports only
what is wrong beyond doubt: a file that is merely not formatted, a role or a collection that is not on this machine,
a vault that cannot be opened are not reported."""
import shutil

import pytest

from tests.test_agent import call
from tests.test_deliverables import notes, run
from vigil.config import Config
from vigil.deliverables import invalid
from vigil.sandbox import HOMEBREW, sandbox_available


def have(name: str) -> bool:
    return bool(shutil.which(name) or (HOMEBREW / "bin" / name).exists())


needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
needs_tofu = pytest.mark.skipif(not have("tofu"), reason="tofu is not installed")
needs_visudo = pytest.mark.skipif(not shutil.which("visudo", path="/usr/sbin:/usr/bin:/sbin:/bin"), reason="visudo is not installed")
needs_ansible = pytest.mark.skipif(not have("ansible-playbook"), reason="ansible-playbook is not installed")


def put(root, files: dict) -> list[str]:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return ["/" + name for name in files]


@needs_sandbox
@needs_tofu
async def test_an_opentofu_file_that_does_not_parse_is_reported_with_its_line_and_a_badly_formatted_one_is_not(tmp_path):
    paths = put(tmp_path, {
        "main.tf": 'resource "libvirt_domain" "vm" {\n  name   = "a"\n  memory = \n}\n',
        "vars.tf": 'variable "n" {\n      type = number\n}\n',                       # valid, only not formatted
        "prod.tfvars": 'n = 3\nname = "a\n',
        "notes.txt": "resource {",
    })
    got = await invalid(Config.load(None, workspace=tmp_path), paths)
    assert set(got) == {"/main.tf", "/prod.tfvars"}
    assert got["/main.tf"] == "line 3 is not valid OpenTofu: Invalid expression"
    assert got["/prod.tfvars"].startswith("line 2 is not valid OpenTofu: ")


@needs_sandbox
@needs_visudo
async def test_a_sudoers_drop_in_that_visudo_rejects_is_reported_and_a_file_with_includes_is_left_alone(tmp_path):
    paths = put(tmp_path, {
        "remediation/app-01/etc/sudoers.d/40-deploy": "deploy ALL=(ALL) NOPASSWD: /usr/bin/systemctl restart app\n",
        "remediation/db-01/etc/sudoers.d/41-ops": "ops ALL=(ALL NOPASSWD /bin/x\n",
        "remediation/db-01/etc/sudoers": "Defaults env_reset\nroot ALL=(ALL:ALL) ALL\n@includedir /etc/sudoers.d\n",
        "docs/sudoers.md": "ops ALL=(ALL NOPASSWD /bin/x\n",
        # what sudo itself does not read from such a folder, and templates, are not sudoers files to check
        "roles/base/templates/sudoers.d/deploy.j2": "{{ deploy_user }} ALL=(ALL) NOPASSWD: /bin/x\n",
        "roles/base/templates/sudoers.d/ops": "{{ ops_user }} ALL=(ALL) NOPASSWD: /bin/x\n",
        "roles/base/files/sudoers.d/README.md": "Files here are copied to the hosts.\n",
        "roles/base/files/sudoers.d/40-old~": "ops ALL=(ALL NOPASSWD /bin/x\n",
        # a setting of classic sudo that sudo-rs (Ubuntu's visudo from 25.10) does not know: no error
        "hosts/db-02/etc/sudoers.d/00-defaults": "Defaults env_reset\nDefaults use_pty\nDefaults logfile=/var/log/sudo.log\n",
    })
    got = await invalid(Config.load(None, workspace=tmp_path), paths)
    assert set(got) == {"/remediation/db-01/etc/sudoers.d/41-ops"}
    [text] = got.values()
    assert text.startswith("line 1 is not a valid sudoers file: syntax error")


PLAY = "---\n- hosts: all\n  tasks:\n"


@needs_sandbox
@needs_ansible
async def test_a_playbook_with_a_structural_error_is_reported_and_what_only_this_machine_lacks_is_not(tmp_path):
    paths = put(tmp_path, {
        "two.yml": PLAY + "    - name: a\n      ansible.builtin.copy:\n        src: a\n        dest: /b\n      ansible.builtin.file:\n        path: /c\n",
        "key.yml": "---\n- hosts: all\n  taskz:\n    - ansible.builtin.debug:\n        msg: hi\n",
        "empty.yml": PLAY + "    - name: only a name\n",
        "good.yml": PLAY + "    - name: say\n      ansible.builtin.debug:\n        msg: \"{{ x }}\"\n",
        "elsewhere.yml": "---\n- hosts: all\n  roles: [not_written_here]\n  tasks:\n    - name: fw\n      community.general.ufw:\n        rule: allow\n",
        "roles/r/tasks/main.yml": "---\n- name: a tasks file is not a playbook\n  ansible.builtin.copy:\n    src: a\n  ansible.builtin.file:\n    path: /c\n",
        "values.yaml": "hosts: [a, b]\n",
    })
    got = await invalid(Config.load(None, workspace=tmp_path), paths)
    assert set(got) == {"/two.yml", "/key.yml", "/empty.yml"}
    assert got["/two.yml"] == ("line 4 is not a valid Ansible playbook: conflicting action statements: ansible.builtin.copy, "
                               "ansible.builtin.file")
    assert got["/key.yml"] == "line 3 is not a valid Ansible playbook: 'taskz' is not a valid attribute for a Play"
    assert got["/empty.yml"].startswith("line 4 is not a valid Ansible playbook: no module/action detected in task")


@needs_sandbox
async def test_nothing_is_reported_when_there_is_nothing_to_check_or_the_tools_are_not_shown(tmp_path):
    paths = put(tmp_path, {"main.tf": "resource {{{\n", "a.json": "{", "etc/sudoers.d/x": "ops ALL=(ALL NOPASSWD /bin/x\n"})
    assert await invalid(Config.load(None, workspace=tmp_path), ["/a.json", "/missing.tf"]) == {}
    got = await invalid(Config.load(None, workspace=tmp_path, tool_dirs="off"), paths)
    assert "/main.tf" not in got or shutil.which("tofu", path="/usr/local/bin:/usr/bin:/bin")     # no tofu without the prefix


@needs_sandbox
@needs_tofu
async def test_a_written_opentofu_file_that_does_not_parse_goes_back_once_with_the_line(mock_server, tmp_path):
    bad, good = 'variable "n" {\n  type = \n}\n', 'variable "n" {\n  type = number\n}\n'
    script = [call("write_file", file_path="/main.tf", content=bad), {"content": "Written."},
              call("write_file", file_path="/main.tf", content=good), {"content": "Fixed."}]
    events, srv, _, _ = await run(mock_server, tmp_path, script, "Write the module.", domain_checks=True)
    assert len(srv.requests) == 4
    [note] = notes(srv)
    assert "- `/main.tf` line 2 is not valid OpenTofu: " in note and note.endswith("give the final answer again.")


@needs_sandbox
@needs_tofu
async def test_with_the_setting_off_the_file_is_not_checked_this_way(mock_server, tmp_path):
    script = [call("write_file", file_path="/main.tf", content='variable "n" {\n  type = \n}\n'), {"content": "Written."}]
    events, srv, _, _ = await run(mock_server, tmp_path, script, "Write the module.", domain_checks=False)
    assert len(srv.requests) == 2 and notes(srv) == []


@needs_sandbox
@needs_ansible
async def test_an_error_inside_a_role_is_not_reported_against_the_playbook_that_uses_it(tmp_path):
    role = ("---\n" + "- name: fine\n  ansible.builtin.debug:\n    msg: hi\n" * 2
            + "- name: two actions\n  ansible.builtin.copy:\n    src: a\n    dest: /b\n  ansible.builtin.file:\n    path: /c\n")
    paths = put(tmp_path, {"site.yml": "---\n- hosts: all\n  roles:\n    - web\n", "roles/web/tasks/main.yml": role})
    assert await invalid(Config.load(None, workspace=tmp_path), paths) == {}


@needs_sandbox
@needs_tofu
async def test_the_checks_leave_nothing_behind_in_the_workspace(tmp_path):
    tmp_path = tmp_path / "ws"                 # the test's own config and state folders lie beside it
    put(tmp_path, {"main.tf": 'variable "n" {\n  type = number\n}\n', "etc/sudoers.d/ops": "ops ALL=(ALL) ALL\n",
                   "site.yml": PLAY + "    - name: say\n      ansible.builtin.debug:\n        msg: hi\n"})
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert await invalid(Config.load(None, workspace=tmp_path), ["/main.tf", "/etc/sudoers.d/ops", "/site.yml"]) == {}
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before


@needs_sandbox
@pytest.mark.skipif("rs" not in __import__("subprocess").run(["/usr/sbin/visudo", "--version"], capture_output=True, text=True).stdout,
                    reason="the system's visudo is not sudo-rs")
async def test_where_only_sudo_rs_is_there_sudoers_files_are_not_checked_at_all(tmp_path, monkeypatch):
    import vigil.deliverables as d
    assert 'shutil.which("visudo.ws")' in d._VALIDATOR
    monkeypatch.setattr(d, "_VALIDATOR", d._VALIDATOR.replace('shutil.which("visudo.ws")', "None"))     # a machine without classic sudo
    paths = put(tmp_path, {"etc/sudoers.d/deploy": "deploy ALL=(root) /usr/bin/systemctl restart app*\n",   # valid for classic sudo
                           "etc/sudoers.d/broken": "ops ALL=(ALL NOPASSWD /bin/x\n"})
    assert await invalid(Config.load(None, workspace=tmp_path), paths) == {}


@needs_sandbox
async def test_the_checks_run_with_the_state_folder_protected_like_the_run_tool(tmp_path, monkeypatch):
    import vigil.deliverables as d
    seen = []

    async def spy(workspace, command, **kw):
        seen.append(kw)
        return await real(workspace, command, **kw)

    real = d.run_sandboxed
    monkeypatch.setattr(d, "run_sandboxed", spy)
    put(tmp_path, {"main.tf": "x = 1\n"})
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / ".state")
    await invalid(cfg, ["/main.tf"])
    assert [kw.get("state_dir") for kw in seen] == [cfg.state_dir]


@needs_sandbox
@needs_ansible
async def test_a_playbook_is_not_run_through_ansible_when_the_engineer_has_a_rule_about_the_run_tool(tmp_path):
    bad = {"two.yml": PLAY + "    - name: a\n      ansible.builtin.copy:\n        src: a\n      ansible.builtin.file:\n        path: /c\n"}
    paths = put(tmp_path, bad)
    assert set(await invalid(Config.load(None, workspace=tmp_path), paths)) == {"/two.yml"}
    for rules in ({"deny": ("run",)}, {"ask": ("run: ansible-playbook *",)}):
        assert await invalid(Config.load(None, workspace=tmp_path, **rules), paths) == {}

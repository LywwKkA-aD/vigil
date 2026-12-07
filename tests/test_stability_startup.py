"""Start-up, settings and the command line: what the engineer meets when something around the program is wrong.
Each test states the right behaviour for a defect a stability hunt found; the program runs as a real subprocess."""
import asyncio
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import DOWN
from vigil.config import Config


def _env(tmp_path, **extra):
    env = {**os.environ, "VIGIL_STATE_DIR": str(tmp_path / "state"), "VIGIL_DATA_DIR": str(tmp_path / "data"),
           "XDG_CONFIG_HOME": str(tmp_path / "cfg"), "TERM": "xterm-256color"}
    for key, value in extra.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


async def vigil(tmp_path, *argv, env=None, cwd=None, stdin=b"", url=DOWN):
    """The program as the engineer starts it; the model and embedding URLs never point at a real server."""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "vigil", "--set", f"base_url={url}", "--set", f"embed_url={DOWN}", *argv,
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env=env or _env(tmp_path), cwd=cwd or tmp_path)
    try:
        out, err = await asyncio.wait_for(process.communicate(stdin), 120)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return process.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


def _fake(folder: Path, name: str, body: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    program = folder / name
    program.write_text("#!/bin/sh\n" + body)
    program.chmod(0o755)
    return folder


@pytest.fixture
def task(tmp_path):
    path = tmp_path / "task.txt"
    path.write_text("say hello")
    return path


# ---- the command line


async def test_run_does_not_lose_the_answer_when_the_json_path_cannot_be_written(mock_server, tmp_path, task):
    srv = await mock_server([{"content": "the firewall is fine"}])
    code, out, err = await vigil(tmp_path, "run", "--task", str(task), "--json", str(tmp_path / "missing" / "out.json"),
                                 url=srv.url)
    assert "Traceback" not in err
    assert not srv.requests or "the firewall is fine" in out          # refused before the model call, or answer kept


@pytest.mark.parametrize("where", ["dir", "missing-dir"])
async def test_a_json_path_that_is_not_a_writable_file_is_refused_before_the_model_is_asked(mock_server, tmp_path, task, where):
    srv = await mock_server([{"content": "the firewall is fine"}])
    target = tmp_path if where == "dir" else tmp_path / "missing" / "out.json"
    code, _, err = await vigil(tmp_path, "run", "--task", str(task), "--json", str(target), url=srv.url)
    assert code == 2 and not srv.requests and "Traceback" not in err and str(target) in err
    assert tmp_path.is_dir()


async def test_the_answer_is_printed_before_a_failing_json_write(mock_server, tmp_path, monkeypatch, capsys):
    from vigil import cli
    srv = await mock_server([{"content": "the firewall is fine"}])
    task = tmp_path / "task.txt"
    task.write_text("check")
    monkeypatch.setattr(cli, "_write_json", lambda out, result: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    code = await asyncio.to_thread(cli.main, ["--workspace", str(tmp_path), "--set", f"base_url={srv.url}", "run",
                                              "--task", str(task), "--json", str(tmp_path / "out.json")])
    captured = capsys.readouterr()
    assert code == 1 and "the firewall is fine" in captured.out and "No space left on device" in captured.err


async def test_the_json_result_is_kept_when_the_reader_of_the_answer_has_gone(mock_server, tmp_path, task):
    srv = await mock_server([{"content": "finding\n" * 4000}])          # longer than the output buffer
    reader, writer = os.pipe()
    os.close(reader)                                          # like `vigil run ... | grep -q finding` after its match
    out = tmp_path / "out.json"
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "vigil", "--set", f"base_url={srv.url}", "--set", f"embed_url={DOWN}", "run", "--task", str(task),
        "--json", str(out), stdout=writer, stderr=subprocess.PIPE, env=_env(tmp_path), cwd=tmp_path)
    os.close(writer)
    await asyncio.wait_for(process.communicate(), 120)
    assert out.is_file() and "finding" in out.read_text(encoding="utf-8")


@pytest.mark.parametrize("kind", ["missing", "file"])
async def test_a_workspace_that_is_not_a_directory_is_refused_before_the_model_is_asked(mock_server, tmp_path, task, kind):
    srv = await mock_server([{"tool_calls": [{"id": "id-run", "name": "run", "arguments": '{"command": "ls"}'}]},
                             {"content": "done"}])
    workspace = tmp_path / "ws"
    if kind == "file":
        workspace.write_text("not a folder")
    code, _, err = await vigil(tmp_path, "run", "--task", str(task), "--workspace", str(workspace), url=srv.url)
    assert code == 2 and "workspace" in err and not srv.requests


@pytest.mark.parametrize("command", [[], ["skills"]])
async def test_the_terminal_and_the_skill_list_refuse_a_workspace_that_is_not_a_directory(tmp_path, command):
    code, _, err = await vigil(tmp_path, "--workspace", str(tmp_path / "moved"), *command)
    assert code == 2 and f"workspace {tmp_path / 'moved'} is not a directory" in err


async def test_doctor_still_reports_a_workspace_that_is_not_a_directory_among_its_checks(tmp_path):
    code, out, _ = await vigil(tmp_path, "--workspace", str(tmp_path / "moved"), "doctor")
    assert code == 1 and "FAIL  workspace:" in out and "python" in out


# ---- settings


@pytest.mark.parametrize("line", ['max_tokens = "abc"', "workspace = 5", '[remote]\nhost = "gpu"', "max_tokens = 1.5",
                                  'temperature = "hot"', 'ask_writes = "yes"'])
async def test_a_wrong_type_in_the_settings_file_is_one_line_naming_the_setting(tmp_path, line):
    settings = tmp_path / "config.toml"
    settings.write_text(line + "\n")
    code, _, err = await vigil(tmp_path, "--config", str(settings), "doctor")
    assert "Traceback" not in err and code == 2
    assert line.split()[0].strip("[]") in err and len(err.strip().splitlines()) == 1


def test_a_whole_number_is_a_valid_value_for_a_setting_that_takes_a_fraction(tmp_path):
    settings = tmp_path / "config.toml"
    settings.write_text("temperature = 1\n")
    cfg = Config.load(settings, workspace=tmp_path)
    assert cfg.temperature == 1.0 and isinstance(cfg.temperature, float)


def test_a_tilde_in_a_path_setting_means_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home" / "project").mkdir(parents=True)
    settings = tmp_path / "config.toml"
    settings.write_text('state_dir = "~/vigil-state"\ndata_dir = "~/vigil-data"\nworkspace = "~/project"\n')
    cfg = Config.load(settings)
    assert cfg.state_dir == tmp_path / "home" / "vigil-state" and cfg.data_dir == tmp_path / "home" / "vigil-data"
    assert cfg.workspace == tmp_path / "home" / "project"


@pytest.mark.parametrize("setting", ["state_dir", "data_dir", "workspace"])
async def test_an_empty_path_setting_is_refused_and_not_read_as_the_current_folder(tmp_path, task, setting):
    here = tmp_path / "here"
    here.mkdir(mode=0o755)
    here.chmod(0o755)
    code, _, err = await vigil(tmp_path, "run", "--task", str(task), "--set", f"{setting}=", cwd=here)
    assert code == 2 and setting in err and "Traceback" not in err
    assert here.stat().st_mode & 0o777 == 0o755 and not (here / "sessions").exists()


def test_an_empty_path_in_the_settings_file_is_refused(tmp_path):
    settings = tmp_path / "config.toml"
    settings.write_text('state_dir = ""\n')
    with pytest.raises(ValueError, match="state_dir must be a path in quotes, not empty"):
        Config.load(settings, workspace=tmp_path)


@pytest.mark.parametrize("content", [b"this is not toml\n", b"model = \"\xff\"\n"])
async def test_a_settings_file_that_is_not_toml_is_named_in_the_message(tmp_path, content):
    settings = tmp_path / "config.toml"
    settings.write_bytes(content)
    code, _, err = await vigil(tmp_path, "--config", str(settings), "doctor")
    assert code == 2 and str(settings) in err and "Traceback" not in err



@pytest.mark.parametrize("url", ["http://[::1/v1", "http://127.0.0.1:99999/v1", "http:///v1", "http://a b/v1"])
async def test_a_malformed_base_url_is_refused_when_the_settings_are_read(tmp_path, task, url):
    code, _, err = await vigil(tmp_path, "run", "--task", str(task), "--set", f"base_url={url}", url=url)
    assert "Traceback" not in err and code == 2 and "base_url" in err


async def test_a_base_url_without_a_scheme_is_not_reported_as_a_server_that_is_down(mock_server, tmp_path, task):
    srv = await mock_server([{"content": "hello"}])
    url = srv.url.removeprefix("http://")                    # a server is listening there
    code, _, err = await vigil(tmp_path, "run", "--task", str(task), url=url)
    assert code == 2 and "check that it is running" not in err and "http://" in err.replace(url, "")


@pytest.mark.parametrize("value", ["127.0.0.1:8092/v1", "http://127.0.0.1:0x/v1"])
def test_a_malformed_embed_url_is_refused_and_an_empty_one_is_kept(tmp_path, value):
    with pytest.raises(ValueError, match="embed_url"):
        Config.load(None, workspace=tmp_path, embed_url=value)
    assert Config.load(None, workspace=tmp_path, embed_url="").embed_url == ""


@pytest.mark.parametrize("setting", ["run_timeout=0", "sandbox_memory_mb=-1"])
async def test_a_setting_out_of_its_range_is_refused_at_start(tmp_path, task, setting):
    code, _, err = await vigil(tmp_path, "run", "--task", str(task), "--set", setting)
    assert code == 2 and setting.partition("=")[0] in err


@pytest.mark.parametrize("setting", [{"run_timeout": -5}, {"run_limit": 0}, {"sandbox_processes": -1}, {"remote_chat_port": 70000},
                                     {"remote_embed_port": -1}, {"temperature": -0.1}, {"temperature": float("nan")},
                                     {"top_p": 0.0}, {"top_p": 1.5}])
def test_every_number_with_a_range_is_checked(tmp_path, setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        Config.load(None, workspace=tmp_path, **setting)


def test_the_zero_values_that_mean_no_limit_or_same_port_are_accepted(tmp_path):
    cfg = Config.load(None, workspace=tmp_path, sandbox_memory_mb=0, sandbox_processes=0, remote_chat_port=0, temperature=0)
    assert cfg.sandbox_memory_mb == 0 and cfg.temperature == 0


async def test_an_unbalanced_quote_in_ssh_options_is_one_line(tmp_path, task):
    fake = _fake(tmp_path / "bin", "ssh", "exit 255\n")      # never a real connection
    env = _env(tmp_path, PATH=f"{fake}:{os.environ['PATH']}")
    code, _, err = await vigil(tmp_path, "run", "--task", str(task), "--set", "remote=gpubox", "--set", 'ssh_options=-o "Port 22',
                               env=env)
    assert "Traceback" not in err and code == 2 and "ssh_options" in err


# ---- the task of vigil run


@pytest.mark.parametrize("source", ["file", "stdin"])
async def test_a_task_file_that_is_not_utf8_is_one_line(mock_server, tmp_path, source):
    srv = await mock_server([{"content": "ok"}])
    task = tmp_path / "task.txt"
    task.write_bytes(b"\xff\xfe check the firewall")
    if source == "file":
        code, _, err = await vigil(tmp_path, "run", "--task", str(task), url=srv.url)
    else:
        code, _, err = await vigil(tmp_path, "run", "--task", "-", stdin=task.read_bytes(), url=srv.url)
    assert "Traceback" not in err and code == 2 and "task" in err and "UTF-8" in err and not srv.requests


@pytest.mark.parametrize("content", [b"\n", b"", b"  \t\n\n"])
async def test_an_empty_task_is_refused_without_asking_the_model(mock_server, tmp_path, content):
    srv = await mock_server([{"content": "I need more details"}])
    code, _, err = await vigil(tmp_path, "run", "--task", "-", stdin=content, url=srv.url)
    assert code == 2 and not srv.requests and "empty" in err


@pytest.mark.parametrize("argv", [[], ["run", "--task", "-"]])
async def test_a_closed_standard_input_is_one_line(tmp_path, argv):
    (tmp_path / "ws").mkdir()
    process = await asyncio.create_subprocess_exec(
        "/bin/sh", "-c", 'p="$0" u="$1" w="$2"; shift 2; exec "$p" -m vigil --set base_url="$u" --set embed_url="$u" '
                        '--workspace "$w" "$@" <&-',
        sys.executable, DOWN, str(tmp_path / "ws"), *argv,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_env(tmp_path), cwd=tmp_path)
    _, err = await asyncio.wait_for(process.communicate(), 120)
    assert "Traceback" not in err.decode() and process.returncode == 2 and err.decode().count("\n") == 1


# ---- a locale that is not UTF-8


@pytest.fixture
def latin1(tmp_path):
    locales = tmp_path / "locales"
    locales.mkdir()
    made = subprocess.run(["localedef", "-i", "en_US", "-f", "ISO-8859-1", str(locales / "en_US.ISO-8859-1")],
                          capture_output=True) if shutil.which("localedef") else None
    if made is None or not (locales / "en_US.ISO-8859-1").exists():
        pytest.skip("cannot make an ISO-8859-1 locale here")
    return {"LOCPATH": str(locales), "LC_ALL": "en_US.ISO-8859-1", "LANG": None, "PYTHONUTF8": None,
            "PYTHONIOENCODING": None}


@pytest.mark.parametrize("source", ["file", "stdin"])
async def test_a_task_file_is_read_as_utf8_whatever_the_locale(mock_server, tmp_path, latin1, source):
    srv = await mock_server([{"content": "ok"}])
    task = tmp_path / "task.txt"
    task.write_text("Проверь правила firewall", encoding="utf-8")
    argv = ["run", "--task", str(task)] if source == "file" else ["run", "--task", "-"]
    await vigil(tmp_path, *argv, url=srv.url, env=_env(tmp_path, **latin1), stdin=task.read_bytes())
    assert srv.requests[0]["messages"][-1]["content"] == "Проверь правила firewall"


async def test_the_settings_file_is_read_as_utf8_whatever_the_locale(tmp_path, latin1):
    settings = tmp_path / "config.toml"
    settings.write_text('theme = "тема"\n', encoding="utf-8")
    code, _, err = await vigil(tmp_path, "--config", str(settings), "skills", env=_env(tmp_path, **latin1))
    assert code == 2 and "Traceback" not in err and "\\u0442\\u0435\\u043c\\u0430" in err   # escaped by stderr, not garbled


async def test_an_answer_the_locale_cannot_show_is_not_a_traceback(mock_server, tmp_path, task, latin1):
    srv = await mock_server([{"content": "Готово — правила в порядке"}])
    code, out, err = await vigil(tmp_path, "run", "--task", str(task), url=srv.url, env=_env(tmp_path, **latin1))
    assert "Traceback" not in err and code == 0 and "?" in out


# ---- the state of the machine


async def test_run_with_an_unwritable_state_directory_is_one_line(tmp_path, task):
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o555)
    try:
        code, _, err = await vigil(tmp_path, "run", "--task", str(task),
                                   env=_env(tmp_path, VIGIL_STATE_DIR=str(locked / "state")))
    finally:
        locked.chmod(0o755)
    assert "Traceback" not in err and code == 2 and str(locked / "state") in err


async def test_ctrl_c_during_run_is_one_line_and_exit_code_130(mock_server, tmp_path, task):
    srv = await mock_server([{"content": "late", "delay": 30}])
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "vigil", "--set", f"base_url={srv.url}", "--set", f"embed_url={DOWN}", "run", "--task", str(task),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_env(tmp_path), cwd=tmp_path)
    try:
        for _ in range(1200):                                 # up to a minute for the request to arrive
            if srv.requests or process.returncode is not None:
                break
            await asyncio.sleep(0.05)
        assert srv.requests
        process.send_signal(signal.SIGINT)
        _, err = await asyncio.wait_for(process.communicate(), 60)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert process.returncode == 130 and "Traceback" not in err.decode() and err.decode().strip() == "vigil: stopped"


async def test_ctrl_c_while_the_task_is_read_from_standard_input_is_one_line(mock_server, tmp_path):
    srv = await mock_server([{"content": "late"}])
    reader, writer = os.pipe()                                # a writer that never finishes: vigil waits for the task
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "vigil", "--set", f"base_url={srv.url}", "--set", f"embed_url={DOWN}", "run", "--task", "-",
        stdin=reader, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_env(tmp_path), cwd=tmp_path)
    os.close(reader)
    wchan = Path(f"/proc/{process.pid}/wchan")
    try:
        for _ in range(1200):                                 # up to a minute until it blocks reading the pipe
            if process.returncode is not None or "pipe" in (wchan.read_text() if wchan.exists() else ""):
                break
            await asyncio.sleep(0.05)
        if not wchan.exists() or process.returncode is not None:
            pytest.skip("cannot see where the program waits")
        process.send_signal(signal.SIGINT)
        _, err = await asyncio.wait_for(process.communicate(), 60)
    finally:
        os.close(writer)
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert process.returncode == 130 and err.decode().strip() == "vigil: stopped" and not srv.requests


@pytest.mark.parametrize("option", [["-c"], ["--resume", "20261207-101010-abcd"]])
async def test_continue_before_run_continues_the_last_session_or_is_refused(mock_server, tmp_path, task, option):
    srv = await mock_server([{"content": "one"}, {"content": "two"}])
    await vigil(tmp_path, "run", "--task", str(task), url=srv.url)
    code, _, err = await vigil(tmp_path, *option, "run", "--task", str(task), url=srv.url)
    assert code == 2 and len(srv.requests) == 1 and "terminal interface" in err      # not a new session in silence


@pytest.mark.parametrize("kind", ["directory", "dangling link"])
async def test_a_default_settings_file_that_cannot_be_read_is_not_ignored_in_silence(tmp_path, kind):
    settings = tmp_path / "cfg" / "vigil" / "config.toml"
    settings.parent.mkdir(parents=True)
    if kind == "directory":
        settings.mkdir()
    else:
        settings.symlink_to(tmp_path / "moved.toml")
    code, _, err = await vigil(tmp_path, "skills")
    assert code == 2 and str(settings) in err and "Traceback" not in err

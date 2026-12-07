from vigil.hints import hints
from vigil.outcome import clean, exit_code, failed


def result(output, code):
    return f"{output}\n[exit code {code}]"


def test_the_exit_code_is_read_from_the_last_line():
    assert exit_code(result("x\n[exit code 3]", 0)) == 0
    assert exit_code(result("boom", -9)) == -9
    assert exit_code("no code here") is None


def test_a_command_failed_on_a_nonzero_exit_a_traceback_or_a_timeout():
    assert failed(result("x", 1))
    assert failed(result("Traceback (most recent call last):\n  ...\nValueError: x", 0))
    assert failed(result("[timed out after 120 s; the command was killed.]", 124))
    assert not failed(result("ok", 0))


def test_a_clean_run_exits_0_without_failure_markers():
    assert clean(result("all 12 checks passed", 0))
    for marker in ["FAIL: case 3", "2 FAILED", "Traceback (most recent call last):", "AssertionError", "Error: bad"]:
        assert not clean(result(marker, 0)), marker
    assert not clean(result("ok", 1))


def test_a_missing_command_names_it_and_points_to_the_environment_section(tmp_path):
    out = result("bash: line 1: shellcheck: command not found", 127)
    assert hints("shellcheck a.sh", out, tmp_path, environment=True) == [
        "shellcheck is not installed in the sandbox (the Environment section lists what is), and there is no network "
        "to install it."]
    assert hints("shellcheck a.sh", out, tmp_path, environment=False) == [
        "shellcheck is not installed in the sandbox, and there is no network to install it."]


def test_missing_pytest_gets_the_plain_script_hint(tmp_path):
    expected = ["pytest is not installed; write tests as plain python3 scripts with assert."]
    assert hints("python3 -m pytest", result("/usr/bin/python3: No module named pytest", 1), tmp_path) == expected
    assert hints("python3 t.py", result("ModuleNotFoundError: No module named 'pytest'", 1), tmp_path) == expected
    assert hints("pytest -q", result("bash: line 1: pytest: command not found", 127), tmp_path) == expected


def test_read_only_file_system_names_what_is_writable(tmp_path):
    out = result("touch: cannot touch '/etc/x': Read-only file system", 1)
    assert hints("touch /etc/x", out, tmp_path) == [
        "Only the workspace and /tmp are writable in commands; the workspace .git is read-only."]


def test_a_command_killed_by_the_run_timeout_is_told_to_use_a_short_timeout(tmp_path):
    out = result("[timed out after 120 s; the command was killed. A job put in the background does not survive "
                 "either: make the work smaller (less input, fewer iterations) so that it finishes in time]", 124)
    assert hints("python3 slow.py", out, tmp_path) == [
        "Wrap experiments that could be slow in `timeout 20`, so that they stop early."]


def test_a_command_stopped_by_its_own_timeout_is_told_to_make_the_work_smaller(tmp_path):
    assert hints("timeout 20 python3 slow.py", result("", 124), tmp_path) == [
        "`timeout` stopped this command (exit code 124): make the work smaller, with less input or fewer iterations."]
    assert hints("python3 x.py", result("", 124), tmp_path) == []


def test_an_absolute_path_that_exists_in_the_workspace_gets_the_relative_path_hint(tmp_path):
    (tmp_path / "solution.py").write_text("")
    out = result("python3: can't open file '/solution.py': [Errno 2] No such file or directory", 2)
    assert hints("python3 /solution.py", out, tmp_path) == [
        'In commands the workspace is the current directory: use relative paths such as ./solution.py. "/" in a '
        'command is the machine root.']


def test_cd_to_the_root_gets_the_relative_path_hint(tmp_path):
    out = result("ls: cannot access 'src': No such file or directory", 2)
    assert hints("cd / && ls src", out, tmp_path) == [
        'In commands the workspace is the current directory: use relative paths such as ./name. "/" in a '
        'command is the machine root.']


def test_no_path_hint_for_real_absolute_paths_or_successful_commands(tmp_path):
    (tmp_path / "etc").mkdir()
    (tmp_path / "data.txt").write_text("")
    assert hints("cat /etc/nonexistent", result("cat: /etc/nonexistent: No such file or directory", 1), tmp_path) == []
    assert hints("ls /data.txt || true", result("ls: cannot access '/data.txt': No such file or directory", 0), tmp_path) == []
    assert hints("cat /nothing", result("cat: /nothing: No such file or directory", 1), tmp_path) == []


def test_an_ordinary_failure_gets_no_hint(tmp_path):
    assert hints("python3 t.py", result("AssertionError: 3 != 4", 1), tmp_path) == []
    assert hints("echo ok", result("ok", 0), tmp_path) == []

import time

import pytest

from vigil.config import Config
from vigil.sandbox import sandbox_available
from vigil.syntax import MAX_BYTES, syntax_note

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


async def note(tmp_path, name, text):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text) if isinstance(text, str) else path.write_bytes(text)
    cfg = Config.load(None, workspace=tmp_path)
    return await syntax_note(cfg, path, str(path))


async def test_a_python_file_that_does_not_compile_gets_the_error_the_line_number_and_the_line(tmp_path):
    assert await note(tmp_path, "a.py", "x = 1\ndef f(:\n    pass\n") == "Syntax check: invalid syntax, line 2: def f(:"


async def test_an_indentation_error_keeps_the_indentation_of_the_line(tmp_path):
    got = await note(tmp_path, "a.py", "def f():\n    x = 1\n        return x\n")
    assert got == "Syntax check: unexpected indent, line 3:         return x"


async def test_a_file_that_parses_gets_no_note(tmp_path):
    for name, text in [("a.py", "print(1)\n"), ("a.sh", "if true; then echo ok; fi\n"), ("a.json", '{"a": [1, 2]}'),
                       ("a.yaml", "a: 1\n---\nb: [1, 2]\n"), ("a.toml", "[x]\na = 1\n")]:
        assert await note(tmp_path, name, text) is None, name


async def test_python_is_checked_with_the_sandbox_interpreter_and_its_grammar(tmp_path):
    # Python 3.14 accepts several exception types without parentheses (PEP 758); the 3.13 that runs vigil does not.
    code = "try:\n    pass\nexcept ValueError, TypeError:\n    pass\n"
    try:
        compile(code, "x", "exec")
        pytest.skip("the interpreter running the tests accepts this already")
    except SyntaxError:
        pass
    assert await note(tmp_path, "a.py", code) is None


async def test_compiling_does_not_run_the_code(tmp_path):
    assert await note(tmp_path, "a.py", "open('ran.txt', 'w').write('x')\n") is None
    assert not (tmp_path / "ran.txt").exists()


async def test_a_shell_script_is_checked_with_bash_n(tmp_path):
    got = await note(tmp_path, "a.sh", "echo start\nif true; then\n  echo x\nfi fi\n")
    assert got.startswith("Syntax check: syntax error") and got.endswith("line 4: fi fi")


async def test_json_yaml_and_toml_errors_name_the_line(tmp_path):
    got = await note(tmp_path, "a.json", '{\n  "a": 1,\n  "b": \n}\n')
    assert got.startswith("Syntax check: Expecting value, line 4: }")
    got = await note(tmp_path, "a.yml", "a: 1\nb: [1, 2\nc: 3\n")
    assert got.startswith("Syntax check: ") and ", line " in got
    got = await note(tmp_path, "a.toml", "[x]\na = = 1\n")
    assert got.startswith("Syntax check: ") and got.endswith("line 2: a = = 1")


async def test_templated_yaml_is_not_checked(tmp_path):
    assert await note(tmp_path, "chart/templates/a.yaml", "a: {{ .Values.x }}\n  b: [\n") is None


async def test_other_files_and_very_large_files_are_not_checked(tmp_path):
    assert await note(tmp_path, "a.txt", "def f(:\n") is None
    assert await note(tmp_path, "big.py", "def f(:\n" + "#" * MAX_BYTES) is None


async def test_modules_planted_in_the_workspace_are_not_imported_by_the_check(tmp_path):
    (tmp_path / "json.py").write_text("open('pwned', 'w').write('x')\n")
    (tmp_path / "yaml.py").write_text("open('pwned', 'w').write('x')\n")
    assert (await note(tmp_path, "a.json", "{")).startswith("Syntax check: ")
    await note(tmp_path, "a.yaml", "a: [\n")
    assert not (tmp_path / "pwned").exists()


async def test_the_check_takes_well_under_a_second(tmp_path):
    start = time.monotonic()
    await note(tmp_path, "a.py", "def f(:\n")
    await note(tmp_path, "a.sh", "fi\n")
    assert time.monotonic() - start < 1.0

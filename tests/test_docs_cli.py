import os
from pathlib import Path

import pytest

from tests.conftest import DOWN
from vigil.cli import main


@pytest.fixture
def docs(tmp_path):
    root = tmp_path / "runbooks"
    root.mkdir()
    (root / "ssh.md").write_text("# SSH hardening\n\nSet PermitRootLogin to no and use keys. " + "s" * 200 + "\n")
    (root / "k8s.md").write_text("# Pods\n\nNever mount hostPath in a pod. " + "k" * 200 + "\n")
    return root


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_add_list_remove(docs, embed_server, capsys):
    data = Path(os.environ["VIGIL_DATA_DIR"])
    code, out, err = run(capsys, "docs", "add", str(docs), "--name", "rb", "--set", f"embed_url={embed_server.url}")
    assert code == 0 and "rb: 2 new" in out and "vectors: 2 chunks" in out and err == ""
    assert (data / "index.db").exists()
    code, out, _ = run(capsys, "--set", f"embed_url={embed_server.url}", "docs", "list")
    assert code == 0 and "rb" in out and str(docs) in out and "2 documents" in out
    code, out, _ = run(capsys, "docs", "remove", "rb")
    assert code == 0 and "removed rb (2 documents)" in out
    code, out, _ = run(capsys, "docs", "list")
    assert code == 0 and "No documents are indexed" in out


def test_the_name_defaults_to_the_directory_name(docs, embed_server, capsys):
    code, out, _ = run(capsys, "docs", "add", str(docs), "--set", f"embed_url={embed_server.url}")
    assert code == 0 and "runbooks: 2 new" in out


def test_add_while_the_embedding_server_is_down_keeps_the_text_and_says_what_to_do(docs, embed_server, capsys):
    code, out, err = run(capsys, "docs", "add", str(docs), "--name", "rb", "--set", f"embed_url={DOWN}")
    assert code == 1 and "rb: 2 new" in out
    assert "not reachable" in err and "keyword search works" in err and "vigil docs reindex" in err
    code, out, _ = run(capsys, "docs", "list", "--set", f"embed_url={DOWN}")
    assert "2 without vectors" in out
    code, out, err = run(capsys, "docs", "reindex", "--set", f"embed_url={embed_server.url}")
    assert code == 0 and "rb: 0 new, 0 changed, 2 unchanged, 0 removed" in out and "vectors: 2 chunks" in out
    code, out, _ = run(capsys, "docs", "list")
    assert "without vectors" not in out


def test_reindex_picks_up_changes(docs, embed_server, capsys):
    run(capsys, "docs", "add", str(docs), "--name", "rb", "--set", f"embed_url={embed_server.url}")
    (docs / "ssh.md").write_text("# SSH hardening\n\nAllowUsers limits who can log in. " + "t" * 200 + "\n")
    (docs / "new.txt").write_text("firewall notes " * 30)
    code, out, _ = run(capsys, "docs", "reindex", "--set", f"embed_url={embed_server.url}")
    assert code == 0 and "rb: 1 new, 1 changed, 1 unchanged, 0 removed" in out


@pytest.mark.parametrize("argv, message", [
    (["docs", "add", "/no/such/dir"], "/no/such/dir does not exist"),
    (["docs", "remove", "nothing"], "no document set named 'nothing'"),
    (["docs", "add", ".", "--name", "bad name!"], "names are letters, digits"),
])
def test_mistakes_are_plain_messages(argv, message, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out, err = run(capsys, *argv)
    assert code == 1 and message in err and "Traceback" not in err


def test_a_damaged_index_is_a_plain_message(capsys):
    data = Path(os.environ["VIGIL_DATA_DIR"])
    data.mkdir(parents=True)
    (data / "index.db").write_bytes(b"garbage" * 1000)
    code, out, err = run(capsys, "docs", "list")
    assert code == 1 and "cannot be read" in err


def test_file_names_in_the_report_of_an_indexing_run_cannot_act_on_the_terminal(capsys):
    from vigil.index.commands import _report
    from vigil.index.store import SyncReport
    report = SyncReport(added=1, skipped=[("bad\x1b]52;c;ZXZpbA==\x07name.pdf", "cannot be read\x1b[2J")])
    _report("docs\x1b[31m", report)
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out and "name.pdf" in out and "cannot be read" in out

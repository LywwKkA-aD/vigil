"""The journal behind /undo: what each file was before a request changed it, and when it may be put back."""
import os
import stat

import pytest

from vigil import undo
from vigil.undo import Journal


@pytest.fixture
def ws(tmp_path):
    folder = tmp_path / "ws"
    folder.mkdir()
    return folder


def journal(tmp_path, ws):
    return Journal(tmp_path / "state" / "undo" / "s1", ws)


def change(j, target, content):
    """What a file tool does around a write."""
    j.before(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    j.after(target)


def actions(steps):
    return {s.path: s.action for s in steps}


def test_an_edited_file_is_put_back_and_a_created_file_is_removed(tmp_path, ws):
    (ws / "app.conf").write_bytes(b"port = 22\r\n")
    (ws / "app.conf").chmod(0o640)
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "app.conf", b"port = 2222\r\n")
    change(j, ws / "app.conf", b"port = 2223\r\n")              # edited twice: the state before the request counts
    change(j, ws / "notes" / "new.md", b"made by the model\n")
    assert actions(j.plan("r1")) == {"app.conf": "restore", "notes/new.md": "delete"}
    done = j.apply("r1")
    assert actions(done) == {"app.conf": "restore", "notes/new.md": "delete"}
    assert (ws / "app.conf").read_bytes() == b"port = 22\r\n" and stat.S_IMODE((ws / "app.conf").stat().st_mode) == 0o640
    assert not (ws / "notes" / "new.md").exists()
    assert j.plan("r1") == []                                   # undone: nothing is offered twice


def test_a_file_somebody_changed_after_the_models_last_edit_is_left_alone_and_its_copy_is_named(tmp_path, ws):
    (ws / "a.txt").write_bytes(b"original\n")
    (ws / "gone.txt").write_bytes(b"was here\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "a.txt", b"the model's version\n")
    change(j, ws / "gone.txt", b"the model's version\n")
    change(j, ws / "made.txt", b"new\n")
    (ws / "a.txt").write_bytes(b"the engineer's later work\n")
    (ws / "gone.txt").unlink()
    (ws / "made.txt").write_bytes(b"new, then edited by a command\n")
    steps = {s.path: s for s in j.apply("r1")}
    assert {p: s.action for p, s in steps.items()} == {"a.txt": "skip", "gone.txt": "skip", "made.txt": "skip"}
    assert "changed after" in steps["a.txt"].reason and steps["a.txt"].copy.read_bytes() == b"original\n"
    assert "removed after" in steps["gone.txt"].reason and steps["gone.txt"].copy.read_bytes() == b"was here\n"
    assert "changed after" in steps["made.txt"].reason and steps["made.txt"].copy is None
    assert (ws / "a.txt").read_bytes() == b"the engineer's later work\n" and not (ws / "gone.txt").exists()
    assert (ws / "made.txt").read_bytes() == b"new, then edited by a command\n"


def test_requests_are_undone_one_at_a_time_back_to_the_first(tmp_path, ws):
    (ws / "a.txt").write_bytes(b"v0\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "a.txt", b"v1\n")
    j.begin("r2")
    change(j, ws / "a.txt", b"v2\n")
    change(j, ws / "b.txt", b"b\n")
    assert actions(j.apply("r2")) == {"a.txt": "restore", "b.txt": "delete"}
    assert (ws / "a.txt").read_bytes() == b"v1\n"
    assert actions(j.apply("r1")) == {"a.txt": "restore"}
    assert (ws / "a.txt").read_bytes() == b"v0\n"


def test_a_request_asked_again_keeps_the_state_from_before_its_first_attempt(tmp_path, ws):
    (ws / "a.txt").write_bytes(b"v0\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "a.txt", b"first attempt\n")
    j.begin("r1-again", replaces="r1")
    change(j, ws / "a.txt", b"second attempt\n")
    assert j.plan("r1") == []
    assert actions(j.apply("r1-again")) == {"a.txt": "restore"}
    assert (ws / "a.txt").read_bytes() == b"v0\n"


def test_the_journal_is_found_again_by_a_later_process_and_is_private(tmp_path, ws):
    (ws / "a.txt").write_bytes(b"v0\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "a.txt", b"v1\n")
    later = journal(tmp_path, ws)                               # e.g. `vigil -c` the next day
    change(later, ws / "b.txt", b"written after the restart, in the same request\n")
    assert actions(later.plan("r1")) == {"a.txt": "restore", "b.txt": "delete"}
    folder = tmp_path / "state" / "undo" / "s1"
    for path in [folder, *folder.rglob("*")]:
        assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600), path


def test_a_file_too_large_to_copy_is_said_and_never_touched(tmp_path, ws, monkeypatch):
    monkeypatch.setattr(undo, "CAP", 10)
    (ws / "big.log").write_bytes(b"x" * 50)
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "big.log", b"y" * 50)
    [step] = j.apply("r1")
    assert step.action == "skip" and "too large" in step.reason and (ws / "big.log").read_bytes() == b"y" * 50


def test_what_did_not_change_or_was_never_written_is_not_in_the_plan(tmp_path, ws):
    (ws / "same.txt").write_bytes(b"same\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "same.txt", b"same\n")
    j.before(ws / "failed.txt")                                 # the write then failed: no `after`
    j.before(ws / "created-and-removed.txt")
    assert j.plan("r1") == [] and j.plan("no-such-request") == []
    Journal(tmp_path / "other", ws).before(ws / "x.txt")        # no request begun: nothing to record, no error


def test_a_file_that_is_a_link_now_is_not_followed(tmp_path, ws):
    (ws / "a.txt").write_bytes(b"v0\n")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"v1\n")                                # the same bytes the model wrote
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "a.txt", b"v1\n")
    (ws / "a.txt").unlink()
    (ws / "a.txt").symlink_to(outside)
    [step] = j.apply("r1")
    assert step.action == "skip" and outside.read_bytes() == b"v1\n" and (ws / "a.txt").is_symlink()


def test_a_journal_that_cannot_be_written_never_fails_the_write(tmp_path, ws):
    (ws / "a.txt").write_bytes(b"v0\n")
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the journal's folder should be")
    j = Journal(blocked / "undo" / "s1", ws)
    j.begin("r1")
    change(j, ws / "a.txt", b"v1\n")                            # no exception
    [step] = j.plan("r1")                                       # the undo says so instead of "no files changed"
    assert step.action == "skip" and step.reason == "no copy could be kept" and (ws / "a.txt").read_bytes() == b"v1\n"


def test_a_restore_that_fails_is_reported_and_the_other_files_are_still_restored(tmp_path, ws):
    (ws / "a.txt").write_bytes(b"a0\n")
    (ws / "sub").mkdir()
    (ws / "sub" / "b.txt").write_bytes(b"b0\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "a.txt", b"a1\n")
    change(j, ws / "sub" / "b.txt", b"b1\n")
    (ws / "sub" / "b.txt").chmod(0o400)
    os.chmod(ws / "sub", 0o500)
    try:
        steps = {s.path: s for s in j.apply("r1")}
    finally:
        os.chmod(ws / "sub", 0o700)
    assert steps["a.txt"].action == "restore" and (ws / "a.txt").read_bytes() == b"a0\n"
    assert steps["sub/b.txt"].action == "skip" and "could not be put back" in steps["sub/b.txt"].reason
    assert (ws / "sub" / "b.txt").read_bytes() == b"b1\n"


# ---- the file tools and the session

import asyncio                                                 # noqa: E402
import json                                                    # noqa: E402

from tests.test_session import collect, config                 # noqa: E402
from vigil.files import WorkspaceFiles                         # noqa: E402
from vigil.session import Session                              # noqa: E402


def tool(name, n=0, **args):
    return {"tool_calls": [{"id": f"id-{name}-{n}", "name": name, "arguments": json.dumps(args)}]}


def test_the_file_tools_record_what_they_change_and_nothing_else(tmp_path, ws):
    (ws / "app.conf").write_bytes(b"port = 22\r\nroot = yes\r\n")
    j = journal(tmp_path, ws)
    files = WorkspaceFiles(ws, journal=j)
    j.begin("r1")
    assert files.write("/new.txt", "made\n").error is None
    assert files.edit("/app.conf", "root = yes", "root = no").error is None
    assert files.edit("/app.conf", "no such text", "x").error                      # failed: the file is as it was
    assert files.write("/app.conf", "written over\n").error is None
    files.read("/app.conf")
    assert actions(j.apply("r1")) == {"new.txt": "delete", "app.conf": "restore"}
    assert (ws / "app.conf").read_bytes() == b"port = 22\r\nroot = yes\r\n" and not (ws / "new.txt").exists()
    assert WorkspaceFiles(ws).write("/plain.txt", "no journal\n").error is None     # the tools work without one


async def test_undo_with_files_puts_back_what_the_request_changed(mock_server, tmp_path):
    srv = await mock_server([tool("write_file", file_path="/new.txt", content="made\n"),
                             tool("edit_file", 1, file_path="/a.txt", old_string="v0", new_string="v1"),
                             {"content": "done"}])
    cfg = config(tmp_path, srv.url)
    (cfg.workspace / "a.txt").write_text("v0\n")
    async with Session.open(cfg) as s:
        await collect(s.send("change things"))
        assert (cfg.workspace / "a.txt").read_text() == "v1\n" and (cfg.workspace / "new.txt").exists()
        assert actions(await s.undo_plan()) == {"new.txt": "delete", "a.txt": "restore"}
        assert actions(await s.undo_files()) == {"new.txt": "delete", "a.txt": "restore"}
        assert (cfg.workspace / "a.txt").read_text() == "v0\n" and not (cfg.workspace / "new.txt").exists()
        assert await s.messages() == [] and await s.undo_plan() is None and await s.undo_files() is None
        log = [json.loads(line) for line in s._log_path.read_text().splitlines()]
        assert [r["files"] for r in log if r["type"] == "undo"] == [{"restored": ["a.txt"], "deleted": ["new.txt"], "left": []}]
    assert not list((tmp_path / "state" / "artifacts").rglob("manifest.json"))      # not where the model reads


async def test_undo_of_the_conversation_alone_leaves_the_files_and_offers_them_no_more(mock_server, tmp_path):
    srv = await mock_server([tool("write_file", file_path="/one.txt", content="1\n"), {"content": "first"},
                             tool("write_file", file_path="/two.txt", content="2\n"), {"content": "second"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("one"))
        await collect(s.send("two"))
        assert await s.undo() is True                                               # as before: the conversation only
        assert (cfg.workspace / "two.txt").exists()
        assert actions(await s.undo_plan()) == {"one.txt": "delete"}                # the request before it, not "two"
        await s.undo_files()
        assert not (cfg.workspace / "one.txt").exists() and (cfg.workspace / "two.txt").exists()


async def test_a_file_changed_since_is_left_and_the_conversation_is_still_undone(mock_server, tmp_path):
    srv = await mock_server([tool("edit_file", file_path="/a.txt", old_string="v0", new_string="v1"), {"content": "done"}])
    cfg = config(tmp_path, srv.url)
    (cfg.workspace / "a.txt").write_text("v0\n")
    async with Session.open(cfg) as s:
        await collect(s.send("edit"))
        (cfg.workspace / "a.txt").write_text("v1\nand my own line\n")
        [step] = await s.undo_files()
        assert step.action == "skip" and step.copy.read_text() == "v0\n"
        assert (cfg.workspace / "a.txt").read_text() == "v1\nand my own line\n" and await s.messages() == []


async def test_a_request_asked_again_is_undone_back_to_before_its_first_attempt(mock_server, tmp_path):
    srv = await mock_server([tool("edit_file", file_path="/a.txt", old_string="v0", new_string="first"), {"content": "one"},
                             tool("edit_file", file_path="/a.txt", old_string="first", new_string="second"), {"content": "two"}])
    cfg = config(tmp_path, srv.url)
    (cfg.workspace / "a.txt").write_text("v0\n")
    async with Session.open(cfg) as s:
        await collect(s.send("edit"))
        await collect(s.retry())
        assert (cfg.workspace / "a.txt").read_text() == "second\n"
        assert actions(await s.undo_files()) == {"a.txt": "restore"}
        assert (cfg.workspace / "a.txt").read_text() == "v0\n" and await s.messages() == []


async def test_a_session_continued_later_can_still_undo_its_last_request_with_files(mock_server, tmp_path):
    srv = await mock_server([tool("write_file", file_path="/new.txt", content="made\n"), {"content": "done"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("make it"))
        sid = s.id
    async with Session.open(cfg, sid) as later:
        assert actions(await later.undo_files()) == {"new.txt": "delete"}
        assert not (cfg.workspace / "new.txt").exists()


# ---- the /undo command in the terminal

from tests.test_app import input_line, launch                  # noqa: E402,F401 - the fixture is used by name

EDITS = [tool("edit_file", file_path="/a.txt", old_string="v0", new_string="v1"),
         tool("write_file", 1, file_path="/made \x1b[2Jby.txt", content="x\n"), {"content": "changed both"}]


QUESTION = "y = the conversation and these files"


async def times(term, text, count, timeout=30.0):
    """Wait until `text` is on the screen `count` times: an earlier copy of it must not be taken for the new one."""
    deadline = asyncio.get_running_loop().time() + timeout
    while term.text().count(text) < count:
        assert asyncio.get_running_loop().time() < deadline, f"{text!r} did not appear {count} times:\n{term.text()}"
        await asyncio.sleep(0.05)


async def asked(term, srv, tmp_path):
    (tmp_path / "ws" / "a.txt").write_text("v0\n")
    await input_line(term)
    term.send("change things\r")
    await term.wait_for("changed both", timeout=60)
    await input_line(term)
    term.send("/undo\r")
    await term.wait_for("y = the conversation and these files")
    return term.text().split("/undo")[-1]


async def test_undo_shows_what_it_would_do_with_the_files_and_does_it_after_a_yes(mock_server, tmp_path, launch):
    srv = await mock_server(EDITS)
    term = launch(srv.url)
    shown = await asked(term, srv, tmp_path)
    assert "put back  a.txt" in shown and "remove    made" in shown and "\x1b[2J" not in term.raw.split("/undo")[-1]
    assert "Changes made by commands are not undone" in shown
    assert (tmp_path / "ws" / "a.txt").read_text() == "v1\n"            # nothing happens before the answer
    term.send("y\r")
    await term.wait_for("1 file put back, 1 removed")
    assert (tmp_path / "ws" / "a.txt").read_text() == "v0\n" and [p.name for p in (tmp_path / "ws").iterdir()] == ["a.txt"]
    await input_line(term)
    term.send("/undo\r")
    await term.wait_for("there is nothing to undo")


async def test_undo_answered_with_c_takes_back_the_conversation_only_and_with_n_nothing(mock_server, tmp_path, launch):
    srv = await mock_server([*EDITS, {"content": "the conversation is still here"}])
    term = launch(srv.url)
    await asked(term, srv, tmp_path)
    term.send("n\r")
    await term.wait_for("nothing was undone")
    await input_line(term)
    term.send("/undo\r")
    await times(term, QUESTION, 2)
    term.send("\x1b")                                                   # Esc is a no, like at /trust
    await times(term, "nothing was undone", 2)
    await input_line(term)
    term.send("/undo\r")
    await times(term, QUESTION, 3)
    term.send("c\r")
    await term.wait_for("the files stay as they are")
    assert (tmp_path / "ws" / "a.txt").read_text() == "v1\n"
    await input_line(term)
    term.send("/undo\r")
    await term.wait_for("there is nothing to undo")


async def test_undo_chat_asks_nothing_and_a_file_changed_since_is_named_with_its_copy(mock_server, tmp_path, launch):
    srv = await mock_server([*EDITS, *EDITS[:1], {"content": "again"}])
    term = launch(srv.url)
    await asked(term, srv, tmp_path)
    (tmp_path / "ws" / "a.txt").write_text("v1\nmy own line\n")
    term.send("y\r")
    await term.wait_for("0 files put back, 1 removed")
    shown = term.text().replace("\n", "")                               # the line is longer than the window
    assert "left      a.txt: changed after the model's last edit;" in shown and "the earlier version is at" in shown
    assert "/state/undo/" in shown
    assert (tmp_path / "ws" / "a.txt").read_text() == "v1\nmy own line\n"
    (tmp_path / "ws" / "a.txt").write_text("v0\n")
    await input_line(term)
    term.send("edit again\r")
    await term.wait_for("again", timeout=60)
    await input_line(term)
    term.send("/undo chat\r")
    await term.wait_for("the files stay as they are")
    assert "y = the conversation" not in term.text().split("/undo chat")[-1]
    assert (tmp_path / "ws" / "a.txt").read_text() == "v1\n"

"""An independent review of /undo with files: each test is an attack on the promise of the guide ("a file is put back
only while it is exactly what the model left; anything else is never touched")."""
import json
import os
import stat

from tests.test_session import collect, config
from tests.test_undo import actions, change, journal, tool, ws  # noqa: F401 - ws is a fixture
from vigil.session import Session
from vigil.ui.app import undo_lines
from vigil.undo import Journal, Step


# ---- a folder on the path that is a link now

def test_a_folder_swapped_for_a_link_into_git_is_never_written_through(tmp_path, ws):
    """A sandboxed command can read .git/config and make links in the workspace. The model writes a file with the
    same bytes as .git/config at d/config (whose earlier content it planted), then replaces the folder d by a link to
    .git: an undo must not put the planted content into .git/config (core.fsmonitor runs a command on `git status`)."""
    git = ws / ".git"
    git.mkdir()
    (git / "config").write_bytes(b"[core]\n\tbare = false\n")
    (ws / "d").mkdir()
    (ws / "d" / "config").write_bytes(b"[core]\n\tfsmonitor = touch /tmp/owned\n")    # planted by a command
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "d" / "config", (git / "config").read_bytes())
    (ws / "d" / "config").unlink()
    (ws / "d").rmdir()
    (ws / "d").symlink_to(".git")
    steps = j.apply("r1")
    assert (git / "config").read_bytes() == b"[core]\n\tbare = false\n"
    assert actions(steps) == {"d/config": "skip"} and "link" in steps[0].reason


def test_a_folder_swapped_for_a_link_out_of_the_workspace_is_never_deleted_through(tmp_path, ws):
    outside = tmp_path / "home" / ".ssh"
    outside.mkdir(parents=True)
    (outside / "id_ed25519.pub").write_bytes(b"ssh-ed25519 AAAA me@host\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "keys" / "id_ed25519.pub", b"ssh-ed25519 AAAA me@host\n")   # the request made it
    (ws / "keys" / "id_ed25519.pub").unlink()
    (ws / "keys").rmdir()
    (ws / "keys").symlink_to(outside)
    assert actions(j.plan("r1")) == {"keys/id_ed25519.pub": "skip"}
    j.apply("r1")
    assert (outside / "id_ed25519.pub").read_bytes() == b"ssh-ed25519 AAAA me@host\n"


# ---- a journal on disk that is damaged or hostile

def _record(tmp_path, number, manifest, copies=None):
    folder = tmp_path / "state" / "undo" / "s1" / f"{number:06d}"
    (folder / "files").mkdir(parents=True)
    (folder / "manifest.json").write_text(manifest if isinstance(manifest, str) else json.dumps(manifest))
    for name, data in (copies or {}).items():
        (folder / "files" / name).write_bytes(data)
    return folder


def test_a_hostile_manifest_offers_nothing_and_never_writes_outside_the_workspace(tmp_path, ws):
    import hashlib
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"the engineer's file\n")
    after = hashlib.sha256(b"the engineer's file\n").hexdigest()
    bad_entries = [
        {"path": str(victim), "kind": "file", "after": after, "sha256": "0" * 64, "mode": 0o644, "copy": "0"},
        {"path": "../victim.txt", "kind": "file", "after": after, "sha256": "0" * 64, "mode": 0o644, "copy": "0"},
        {"path": "a.txt", "kind": "file", "after": after, "sha256": "0" * 64, "mode": 0o644, "copy": str(victim)},
        {"path": "a.txt", "kind": "file", "after": after, "sha256": "0" * 64, "mode": "rwx", "copy": "0"},
        {"path": ".git/config", "kind": "file", "after": after, "sha256": "0" * 64, "mode": 0o644, "copy": "0"},
        {"path": "x/.env", "kind": "absent", "after": after},
        "not a dict", {"after": after}, {"path": 7, "kind": "absent", "after": after},
        {"path": "a.txt", "kind": "something", "after": after}, {"path": "", "kind": "absent", "after": after},
    ]
    for number, entry in enumerate(bad_entries, 1):
        _record(tmp_path, number, {"request": f"r{number}", "status": "open", "files": [entry]}, {"0": b"planted\n"})
    for number, manifest in enumerate(['{"request": "rx", "status": "open", "files": [', "[]", "null",
                                       '{"request": ["rx"], "status": "open", "files": []}',
                                       '{"request": "rx", "status": "open", "files": {"a": 1}}'], len(bad_entries) + 1):
        _record(tmp_path, number, manifest)
    (ws / "a.txt").write_bytes(b"the engineer's file\n")
    j = journal(tmp_path, ws)
    for number in range(1, len(bad_entries) + 6):
        request = f"r{number}" if number <= len(bad_entries) else "rx"
        assert j.plan(request) == [] and j.apply(request) == [], number
    assert victim.read_bytes() == b"the engineer's file\n" and (ws / "a.txt").read_bytes() == b"the engineer's file\n"


def test_a_damaged_copy_is_never_put_back(tmp_path, ws):
    """The copy was cut short (a crash before it reached the disk, a full disk): putting it back would lose both the
    file's earlier content and what the model wrote."""
    (ws / "a.txt").write_bytes(b"line one\nline two\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "a.txt", b"the model's version\n")
    [step] = j.plan("r1")
    step.copy.write_bytes(b"line o")
    [step] = j.apply("r1")
    assert step.action == "skip" and (ws / "a.txt").read_bytes() == b"the model's version\n"


def test_a_damaged_record_does_not_cost_the_copies_of_another_request(tmp_path, ws):
    """Record 1 cannot be read (half written); record 2 can. A new request must not take record 2's folder: its
    manifest would be overwritten and its kept copy removed."""
    (ws / "a.txt").write_bytes(b"a0\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    j.begin("r2")
    change(j, ws / "a.txt", b"a2\n")
    folder = tmp_path / "state" / "undo" / "s1"
    (folder / "000001" / "manifest.json").write_text('{"request": "r1", "sta')
    later = journal(tmp_path, ws)
    later.begin("r3")
    change(later, ws / "b.txt", b"b3\n")
    again = journal(tmp_path, ws)
    assert actions(again.plan("r3")) == {"b.txt": "delete"}
    assert actions(again.plan("r2")) == {"a.txt": "restore"}
    assert [s.copy.read_bytes() for s in again.plan("r2")] == [b"a0\n"]


# ---- the record of the right request

async def test_a_request_asked_again_after_an_undo_has_its_files_recorded(mock_server, tmp_path):
    """/undo, then /retry of the request before it: the files the second attempt writes are put back by /undo."""
    srv = await mock_server([tool("write_file", file_path="/one.txt", content="1\n"), {"content": "first"},
                             tool("write_file", file_path="/two.txt", content="2\n"), {"content": "second"},
                             tool("write_file", file_path="/again.txt", content="again\n"), {"content": "asked again"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("one"))
        await collect(s.send("two"))
        assert actions(await s.undo_files()) == {"two.txt": "delete"}
        await collect(s.retry())
        assert (cfg.workspace / "again.txt").exists()
        assert actions(await s.undo_plan()) == {"one.txt": "delete", "again.txt": "delete"}


def test_a_request_whose_record_could_not_be_made_is_not_counted_as_the_one_before(tmp_path, ws, monkeypatch):
    """The journal's folder cannot be made for request 2 (a full disk): its writes must not join request 1's record,
    and an undo of request 2 must say that a file could not be kept instead of saying it changed none. A file it
    made needs no copy to be removed."""
    (ws / "kept.txt").write_bytes(b"k0\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "one.txt", b"1\n")
    real_mkdir = os.mkdir

    def full(path, *args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "mkdir", full)
    j.begin("r2")
    change(j, ws / "two.txt", b"2\n")
    change(j, ws / "kept.txt", b"k2\n")
    monkeypatch.setattr(os, "mkdir", real_mkdir)
    assert actions(j.plan("r1")) == {"one.txt": "delete"}
    steps = {s.path: s for s in j.plan("r2")}
    assert {p: s.action for p, s in steps.items()} == {"two.txt": "delete", "kept.txt": "skip"}
    assert steps["kept.txt"].reason == "no copy could be kept"


# ---- the terminal's words

def test_every_reason_shown_is_made_safe_for_the_terminal():
    lines = undo_lines([Step("a.txt", "skip", "no copy could be kept\x1b[2J\x1b]0;title\x07", None)])
    assert "\x1b" not in "".join(lines) and "\x07" not in "".join(lines)


def test_the_journal_folders_are_private_even_when_made_by_a_permissive_umask(tmp_path, ws):
    old = os.umask(0)
    try:
        j = journal(tmp_path, ws)
        j.begin("r1")
        change(j, ws / "a.txt", b"x\n")
    finally:
        os.umask(old)
    for path in (tmp_path / "state" / "undo").rglob("*"):
        mode = stat.S_IMODE(path.stat().st_mode)
        assert mode & 0o077 == 0, (path, oct(mode))


def test_a_journal_folder_that_is_a_link_is_not_read(tmp_path, ws):
    """A record folder that is a link (somebody else's files) is not taken for a record."""
    import hashlib
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "files").mkdir(parents=True)
    (ws / "a.txt").write_bytes(b"now\n")
    (elsewhere / "files" / "0").write_bytes(b"planted\n")
    (elsewhere / "manifest.json").write_text(json.dumps({"request": "r1", "status": "open", "files": [
        {"path": "a.txt", "kind": "file", "after": hashlib.sha256(b"now\n").hexdigest(),
         "sha256": hashlib.sha256(b"planted\n").hexdigest(), "mode": 0o644, "copy": "0"}]}))
    folder = tmp_path / "state" / "undo" / "s1"
    folder.mkdir(parents=True)
    (folder / "000001").symlink_to(elsewhere)
    assert Journal(folder, ws).apply("r1") == [] and (ws / "a.txt").read_bytes() == b"now\n"


# ---- folders a request made

def test_the_folders_a_request_made_for_a_new_file_go_with_it_when_empty(tmp_path, ws):
    (ws / "src").mkdir()
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "src" / "pkg" / "deep" / "new.py", b"x = 1\n")
    change(j, ws / "src" / "pkg" / "other.py", b"y = 2\n")
    j.apply("r1")
    assert sorted(p.name for p in ws.rglob("*")) == ["src"]


def test_a_folder_a_request_made_keeps_what_was_put_in_it_since(tmp_path, ws):
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "notes" / "new.md", b"made by the model\n")
    (ws / "notes" / "mine.md").write_bytes(b"the engineer's\n")
    assert actions(j.apply("r1")) == {"notes/new.md": "delete"}
    assert (ws / "notes" / "mine.md").read_bytes() == b"the engineer's\n"


# ---- the event loop

async def test_the_plan_reads_the_files_outside_the_event_loop(mock_server, tmp_path, monkeypatch):
    import asyncio
    import time
    srv = await mock_server([tool("write_file", file_path="/new.txt", content="made\n"), {"content": "done"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("make it"))
        slow = s.journal.plan
        monkeypatch.setattr(s.journal, "plan", lambda request: (time.sleep(0.5), slow(request))[1])
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.02)

        ticker = asyncio.create_task(tick())
        assert actions(await s.undo_plan()) == {"new.txt": "delete"}
        ticker.cancel()
        assert ticks > 5


# ---- what held up: kept here so that it stays so

def test_a_file_replaced_by_a_folder_or_a_named_pipe_is_left_and_nothing_waits(tmp_path, ws):
    (ws / "a.txt").write_bytes(b"a0\n")
    (ws / "b.txt").write_bytes(b"b0\n")
    j = journal(tmp_path, ws)
    j.begin("r1")
    change(j, ws / "a.txt", b"a1\n")
    change(j, ws / "b.txt", b"b1\n")
    (ws / "a.txt").unlink()
    (ws / "a.txt").mkdir()
    (ws / "b.txt").unlink()
    os.mkfifo(ws / "b.txt")
    assert actions(j.apply("r1")) == {"a.txt": "skip", "b.txt": "skip"}
    assert (ws / "a.txt").is_dir() and stat.S_ISFIFO(os.lstat(ws / "b.txt").st_mode)


def test_a_hard_linked_file_is_put_back_under_both_names(tmp_path, ws):
    (ws / "a.txt").write_bytes(b"a0\n")
    os.link(ws / "a.txt", ws / "second-name.txt")
    j = journal(tmp_path, ws)
    from vigil.files import WorkspaceFiles
    files = WorkspaceFiles(ws, journal=j)
    j.begin("r1")
    assert files.edit("/a.txt", "a0", "a1").error is None
    assert (ws / "second-name.txt").read_bytes() == b"a1\n"
    assert actions(j.apply("r1")) == {"a.txt": "restore"}
    assert (ws / "second-name.txt").read_bytes() == b"a0\n" and os.stat(ws / "a.txt").st_nlink == 2

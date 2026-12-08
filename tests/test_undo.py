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
    assert j.plan("r1") == [] and (ws / "a.txt").read_bytes() == b"v1\n"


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

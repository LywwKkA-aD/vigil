"""/diff: what the model's file tools changed in the last request, as lines for the terminal."""
from vigil.ui.changes import lines
from vigil.undo import Change


def text(rows):
    return [row for row, _ in rows]


def test_a_changed_file_is_shown_as_a_diff_and_a_new_file_as_added_lines():
    rows = lines([Change("etc/app.conf", "changed", b"port = 22\nuser = app\n", b"port = 2222\nuser = app\n", ""),
                  Change("notes/new.md", "made", None, b"made by the model\n", "")])
    assert text(rows) == ["etc/app.conf", "  - port = 22", "  + port = 2222", "    user = app",
                          "notes/new.md (new file)", "  + made by the model"]
    assert [kind for _, kind in rows] == ["head", "rem", "add", "dim", "head", "add"]


def test_notes_binary_files_and_missing_copies_are_said_in_the_heading():
    rows = lines([Change("a.conf", "changed", b"one\n", b"three\n", "changed after the model's last edit"),
                  Change("b.conf", "changed", b"one\n", None, "removed after the model's last edit"),
                  Change("big.bin", "unkept", None, b"yyyy", "too large to keep a copy (over 20 MB)"),
                  Change("img.png", "changed", b"\x89PNG\x00\x01", b"\x89PNG\x00\x02\x03", "")])
    shown = text(rows)
    assert "a.conf (changed after the model's last edit: the difference to the file as it is now)" in shown
    assert "b.conf (removed after the model's last edit)" in shown and "  - one" in shown
    assert "big.bin (no earlier version to compare with: too large to keep a copy (over 20 MB))" in shown
    assert "img.png (binary: 6 bytes before, 7 bytes now)" in shown


def test_one_file_can_be_asked_for_and_a_long_difference_is_cut_with_a_line_that_says_so():
    before = b"".join(b"line %d\n" % n for n in range(400))
    now = b"".join(b"LINE %d\n" % n for n in range(400))
    changes = [Change("long.txt", "changed", before, now, ""), Change("etc/app.conf", "changed", b"a\n", b"b\n", "")]
    rows = text(lines(changes, most=50))
    assert len(rows) <= 54 and rows[0] == "long.txt" and any("more lines of long.txt: /diff long.txt shows them all" in r for r in rows)
    assert "etc/app.conf" in rows and "  + b" in rows                     # a long file does not push the others out
    only = text(lines(changes, only="etc/app.conf"))
    assert only == ["etc/app.conf", "  - a", "  + b"]
    assert len(text(lines(changes, only="long.txt"))) == 801
    assert text(lines(changes, only="nothing.txt")) == ["nothing.txt is not among the files the last request changed: long.txt, etc/app.conf"]
    assert text(lines([])) == ["the last request changed no files with the file tools (changes made by commands are not seen)"]


def test_names_and_content_cannot_write_to_the_terminal():
    rows = text(lines([Change("a\x1b[31m.conf", "changed", b"one\n", b"two \x1b]0;title\x07\n", "")]))
    assert all("\x1b" not in row and "\x07" not in row for row in rows)


def test_a_very_large_file_is_not_compared_line_by_line():
    """Comparing two versions of a 100 000-line file took three minutes, with the terminal standing still."""
    import time
    before = b"".join(b"line %d of the old file\n" % n for n in range(100_000))
    now = b"".join(b"LINE %d of the new file\n" % n if n % 3 else b"line %d of the old file\n" % n for n in range(100_000))
    started = time.monotonic()
    rows = text(lines([Change("big.log", "changed", before, now, "")]))
    assert time.monotonic() - started < 2
    assert rows == ["big.log (too large to compare here: 100000 lines before, 100000 lines now)"]

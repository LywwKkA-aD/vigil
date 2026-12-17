import io

import pyte
import pytest
from rich.console import Console

from vigil.ui.commands import parse
from vigil.ui.render import Renderer, Status, status_line
from vigil.ui.sanitize import sanitize


@pytest.mark.parametrize("dirty, clean", [
    ("\x1b[31mred\x1b[0m", "red"),
    ("\x1b[2J\x1b[Hwiped", "wiped"),
    ("see \x1b]8;;http://evil.example\x07here\x1b]8;;\x07", "see here"),
    ("\x1b]0;new title\x07text", "text"),
    ("\x1b]52;c;ZXZpbA==\x1b\\text", "text"),
    ("\x1bP1$r0m\x1b\\text", "text"),
    ("a\rb", "ab"),
    ("line\r\nnext", "line\nnext"),
    ("bell\x07 null\x00 del\x7f", "bell null del"),
    ("\x9b31mc1 csi\x9d0;t\x9c", "c1 csi"),
    ("rtl ‮evil‬ ⁦x⁩", "rtl evil x"),
    ("tab\tand\nnewline stay", "tab\tand\nnewline stay"),
    ("кириллица │ ✔ 日本 🙂", "кириллица │ ✔ 日本 🙂"),
    ("\x1b", ""),
    ("cut \x1b[3", "cut "),
])
def test_sanitize(dirty, clean):
    assert sanitize(dirty) == clean


def test_status_line_format():
    full = Status(model="qwen4", effort="high", context_used=12345, context_max=180224, tok_per_s=112.4, first_token_s=0.71)
    assert status_line(full) == "qwen4 high │ context 12K / 180K │ 112 tok/s │ first token 0.7 s"
    assert status_line(Status(model="qwen4", effort="off", context_max=180224)) == "qwen4 off │ context 0K / 180K │ – tok/s │ first token – s"


@pytest.mark.parametrize("line, expected", [
    ("/effort xhigh", ("effort", "xhigh")),
    ("  /help  ", ("help", "")),
    ("/resume 20261207-101500-ab12", ("resume", "20261207-101500-ab12")),
    ("/hepl", ("hepl", "")),
    ("/etc/passwd looks odd, why?", None),
    ("what does /etc/shadow hold?", None),
    ("/", None),
    ("", None),
])
def test_command_parser(line, expected):
    assert parse(line) == expected


EVENTS = [
    {"type": "thinking_delta", "text": "first I will "}, {"type": "thinking_delta", "text": "look at the file"},
    {"type": "usage", "prompt_tokens": 1000, "completion_tokens": 40, "tok_per_s": 110.0, "first_token_s": 0.5},
    {"type": "tool_call", "id": "c1", "name": "run", "args": {"command": "echo hi"}},
    {"type": "tool_result", "id": "c1", "name": "run", "text": "hi\n[exit code 0]", "ok": True},
    {"type": "tool_call", "id": "c2", "name": "edit_file", "args": {"file_path": "/a.py", "old_string": "x = 1", "new_string": "x = 2"}},
    {"type": "tool_result", "id": "c2", "name": "edit_file", "text": "Successfully replaced 1 instance", "ok": True},
    {"type": "tool_call", "id": "c3", "name": "run", "args": {"command": "false"}},
    {"type": "tool_result", "id": "c3", "name": "run", "text": "(no output)\n[exit code 1]", "ok": True},
    {"type": "requirements", "items": ["one function", "no imports"]},
    {"type": "check", "kind": "requirements", "total": 2, "unmet": ["no imports"]},
    {"type": "text_delta", "text": "## Result\n\nThe answer "}, {"type": "text_delta", "text": "is **4**.\n\n- point one\n- point two\n"},
    {"type": "usage", "prompt_tokens": 12000, "completion_tokens": 345, "tok_per_s": 112.4, "first_token_s": 0.71},
    {"type": "done", "reason": "answer"},
]


def render(events, **kw):
    console = Console(record=True, width=100, file=io.StringIO())
    renderer = Renderer(console, **kw)
    for event in events:
        renderer.feed(event)
    return console.export_text(), renderer


def test_finished_blocks_are_printed_once_each():
    out, renderer = render(EVENTS)
    assert out.count("● run echo hi") == 1 and out.count("● edit_file /a.py") == 1 and out.count("● run false") == 1
    lines = out.splitlines()
    assert "✔" in next(l for l in lines if "● run echo hi" in l) and "✘" in next(l for l in lines if "● run false" in l)
    assert "- x = 1" in out and "+ x = 2" in out
    assert out.count("Result") == 1 and "The answer is 4." in out and "**" not in out and "point two" in out
    assert "2 requirements" in out and "1 of 2 not met" in out and "no imports" in out
    assert "look at the file" not in out and out.count("thought") == 1
    assert renderer.status.context_used == 12345 and renderer.status.tok_per_s == 112.4


def test_thinking_text_is_shown_when_switched_on():
    out, _ = render(EVENTS, show_thinking=True)
    assert "first I will look at the file" in out


def test_error_and_cancel_are_reported_plainly():
    out, _ = render([{"type": "error", "text": "model server is not reachable at http://127.0.0.1:8091/v1; check that it is running"},
                     {"type": "done", "reason": "error"}])
    assert "✘ model server is not reachable" in out
    out, _ = render([{"type": "text_delta", "text": "half an ans"}, {"type": "done", "reason": "cancelled"}])
    assert "half an ans" in out and "cancelled" in out


def test_broken_tool_call_is_shown_as_failed():
    out, _ = render([{"type": "tool_call", "id": "b1", "name": "write_file", "args": '{"file_path": "/a', "error": "truncated by max_tokens"},
                     {"type": "tool_result", "id": "b1", "name": "write_file", "text": "This tool call was not executed", "ok": False},
                     {"type": "done", "reason": "answer"}])
    assert out.count("● write_file") == 1 and "✘" in out and "truncated by max_tokens" in out


HOSTILE = "\x1b[2J\x1b[5;35mBLINK\x1b]0;pwned title\x07\x1b]52;c;ZXZpbA==\x07\x07[bold red]markup[/bold red]"


def hostile_events():
    return [
        {"type": "thinking_delta", "text": HOSTILE},
        {"type": "tool_call", "id": "c1", "name": "run", "args": {"command": "cat log " + HOSTILE}},
        {"type": "tool_result", "id": "c1", "name": "run", "text": HOSTILE + "\n[exit code 0]", "ok": True},
        {"type": "tool_call", "id": "c2", "name": "edit_file", "args": {"file_path": "/a" + HOSTILE, "old_string": HOSTILE, "new_string": "y"}},
        {"type": "tool_result", "id": "c2", "name": "edit_file", "text": "ok", "ok": True},
        {"type": "requirements", "items": [HOSTILE]}, {"type": "check", "kind": "requirements", "total": 1, "unmet": [HOSTILE]},
        {"type": "text_delta", "text": "answer " + HOSTILE}, {"type": "error", "text": HOSTILE},
        {"type": "done", "reason": "error"},
    ]


def test_control_sequences_from_the_model_or_from_tools_never_reach_the_terminal():
    stream = io.StringIO()
    console = Console(file=stream, force_terminal=True, color_system="truecolor", width=100)
    renderer = Renderer(console, show_thinking=True)
    for event in hostile_events():
        renderer.feed(event)
    raw = stream.getvalue()
    for forbidden in ("\x1b[2J", "\x1b[5;35m", "\x1b]0;", "\x1b]52;", "\x07"):
        assert forbidden not in raw
    # a payload shows only where the diff of an edit writes its sequence out as text, so that the change shown is the change made
    assert raw.count("pwned title") == raw.count("\\x1b]0;pwned title") == 1
    assert raw.count("ZXZpbA") == raw.count("\\x1b]52;c;ZXZpbA") == 1
    assert "[bold red]markup[/bold red]" in raw                     # shown as text, not interpreted as styling


def screen_of(raw, columns=100, rows=60):
    screen = pyte.Screen(columns, rows)
    pyte.Stream(screen).feed(raw.replace("\n", "\r\n"))
    return "\n".join(line.rstrip() for line in screen.display).strip()


def test_on_a_real_terminal_the_screen_ends_with_each_block_once():
    stream = io.StringIO()
    console = Console(file=stream, force_terminal=True, color_system="standard", width=100, height=40)
    renderer = Renderer(console, refresh_s=0)
    long_answer = [{"type": "text_delta", "text": f"Paragraph {i} of the answer.\n\n"} for i in range(1, 21)]
    for event in EVENTS[:9] + long_answer + EVENTS[-2:]:
        renderer.feed(event)
    shown = screen_of(stream.getvalue())
    assert shown.count("● run echo hi") == 1 and shown.count("● edit_file /a.py") == 1
    for i in range(1, 21):
        assert shown.count(f"Paragraph {i} of the answer.") == 1
    assert shown.index("Paragraph 1 of") < shown.index("Paragraph 20 of") and shown.count("thought") == 1


def test_streamed_answer_has_no_blank_lines_added_between_its_pieces():
    stream = io.StringIO()
    console = Console(file=stream, force_terminal=True, color_system="standard", width=100, height=40)
    renderer = Renderer(console, refresh_s=0)
    for i in range(1, 31):
        renderer.feed({"type": "text_delta", "text": f"- item {i}\n"})
    renderer.feed({"type": "done", "reason": "answer"})
    shown = [line.strip() for line in screen_of(stream.getvalue()).splitlines()]
    first = shown.index("• item 1")
    assert shown[first:first + 30] == [f"• item {i}" for i in range(1, 31)]


def test_a_long_command_is_shortened_so_the_mark_stays_on_the_same_line():
    long = "python3 merge.py " + " ".join(f"10.0.{i}.0/24" for i in range(40))
    out, _ = render([{"type": "tool_call", "id": "c1", "name": "run", "args": {"command": long}},
                     {"type": "tool_result", "id": "c1", "name": "run", "text": "ok\n[exit code 0]", "ok": True},
                     {"type": "done", "reason": "answer"}])
    line = next(l for l in out.splitlines() if l.startswith("● run python3 merge.py"))
    assert "…" in line and "✔" in line and len(line) <= 100


def test_a_notice_is_shown_as_a_stop_not_as_part_of_the_answer():
    out, _ = render([{"type": "text_delta", "text": "The first half of"},
                     {"type": "notice", "text": "The reply was cut off: it reached the max_tokens limit."},
                     {"type": "done", "reason": "stopped"}])
    assert "The first half of" in out and "■ The reply was cut off" in out


def test_a_declined_command_is_one_short_line_not_the_text_meant_for_the_model():
    from vigil.ui.approval import REJECTED
    out, _ = render([{"type": "tool_call", "id": "1", "name": "run_host", "args": {"command": "ssh host reboot"}},
                {"type": "tool_result", "id": "1", "name": "run_host", "ok": False,
                 "text": f"User rejected the tool call for `run_host` with reason: {REJECTED}"},
                {"type": "tool_call", "id": "2", "name": "run_host", "args": {"command": "ssh host uptime"}},
                {"type": "tool_result", "id": "2", "name": "run_host", "ok": False,
                   "text": "User rejected the tool call for `run_host` with reason: use the staging host"}])
    assert "│ not approved\n" in out and "Do not try it again" not in out
    assert "│ not approved: use the staging host" in out


def test_a_repeat_of_a_refused_command_is_shown_as_not_approved_and_not_as_a_failed_command():
    from vigil.agent import REFUSED_AGAIN
    out, _ = render([{"type": "tool_call", "id": "1", "name": "run_host", "args": {"command": "ssh host reboot"}},
                     {"type": "tool_result", "id": "1", "name": "run_host", "ok": False, "text": REFUSED_AGAIN}])
    assert "│ not approved: refused earlier in this request\n" in out and "Go on without it" not in out


def test_an_empty_line_separates_the_steps_from_the_answer_that_follows_them():
    out, _ = render([{"type": "tool_call", "id": "1", "name": "run", "args": {"command": "true"}},
                     {"type": "tool_result", "id": "1", "name": "run", "text": "(no output)\n[exit code 0]", "ok": True},
                     {"type": "text_delta", "text": "All good.\n"}, {"type": "done", "reason": "answer"}])
    lines = [line.rstrip() for line in out.splitlines()]
    assert lines[lines.index("All good.") - 1] == "" and lines[0].startswith("● run true")
    out, _ = render([{"type": "text_delta", "text": "Just an answer.\n"}, {"type": "done", "reason": "answer"}])
    assert out.splitlines()[0].startswith("Just an answer.")


def test_a_compaction_is_one_line_and_the_status_shows_the_smaller_context():
    out, renderer = render([{"type": "usage", "prompt_tokens": 98_000, "completion_tokens": 500},
                            {"type": "compaction", "before": 98_500, "after": 9_200, "file": "/.vigil/history/s-1.md", "replaced": 40}])
    assert "context compacted: 98K → 9K tokens" in out and "/.vigil/history/s-1.md" in out
    assert renderer.status.context_used == 9_200
    out, _ = render([{"type": "compaction", "error": "the summary request failed: boom"}])
    assert "could not be compacted" in out and "boom" in out


def test_a_compaction_without_a_summary_says_so_and_a_failed_one_does_not_print_the_reply():
    out, renderer = render([{"type": "compaction", "before": 98_500, "after": 9_200, "file": "/.vigil/history/s-1.md", "replaced": 40,
                             "summary": "none"}])
    assert "context compacted without a summary: 98K → 9K tokens" in out and "/.vigil/history/s-1.md" in out
    assert renderer.status.context_used == 9_200
    out, _ = render([{"type": "compaction", "before": 98_500, "after": 9_200, "file": "/.vigil/history/s-1.md", "replaced": 40,
                      "summary": "cut"}])
    assert "context compacted with a summary that was cut off: 98K → 9K tokens" in out
    out, _ = render([{"type": "compaction", "error": "the model gave no usable summary", "reply": "Next I will read baseline.md."}])
    assert "could not be compacted" in out and "baseline.md" not in out


@pytest.mark.parametrize("hidden", ["​", "‎", "‏", " ", " ", "⁠", "﻿", "؜"])
def test_invisible_and_line_separator_characters_are_removed(hidden):
    assert sanitize(f"rm{hidden} -rf") == "rm -rf"


def test_the_final_answer_is_not_printed_twice_but_shown_when_a_check_changed_it():
    shown = [{"type": "text_delta", "text": "The answer is 4.\n"}, {"type": "usage", "prompt_tokens": 10, "completion_tokens": 5}]
    out, _ = render([*shown, {"type": "answer", "text": "The answer is 4.\n"}, {"type": "done", "reason": "answer"}])
    assert out.count("The answer is 4.") == 1
    out, _ = render([*shown, {"type": "answer", "text": '{"answer": 4}'}, {"type": "done", "reason": "answer"}])
    assert "final answer" in out and out.index('{"answer": 4}') > out.index("The answer is 4.")


def test_a_thinking_trim_is_one_line_and_the_status_shows_the_smaller_context():
    out, renderer = render([{"type": "thinking_trim", "before": 98_500, "after": 60_200, "replies": 12}])
    assert "thinking of 12 earlier steps dropped: 98K → 60K tokens" in out and renderer.status.context_used == 60_200


def test_a_result_trim_is_one_line_with_the_file_and_the_status_shows_the_smaller_context():
    event = {"type": "result_trim", "before": 98_500, "after": 60_200, "results": 23, "replies": 0, "file": "/.vigil/history/s-2.md"}
    out, renderer = render([event])
    line = " ".join(out.split())                                       # a narrow terminal wraps it
    assert "23 older tool results cut to their start and end (whole text in /.vigil/history/s-2.md): 98K → 60K tokens" in line
    assert renderer.status.context_used == 60_200 and "thinking" not in out
    out, _ = render([{**event, "results": 1, "replies": 4}])
    assert "1 older tool result cut to its start and end, thinking of 4 earlier steps dropped (whole text in" in " ".join(out.split())


def test_a_format_cut_is_shown_with_the_text_that_was_removed_from_the_answer():
    shown = [{"type": "text_delta", "text": '{"a": 1}\nVerified twice.\n'}, {"type": "usage", "prompt_tokens": 10, "completion_tokens": 5}]
    out, _ = render([*shown, {"type": "check", "kind": "format", "demand": "json",
                              "removed": ["Verified twice.\nline 2\nline 3\nline 4\x1b[31m"]},
                     {"type": "answer", "text": '{"a": 1}'}, {"type": "done", "reason": "answer"}])
    assert "check: the request asks for only one JSON object; the text around it was removed from the answer" in out
    assert "· Verified twice." in out and "line 3" in out and "line 4" not in out and "…" in out
    assert "final answer" in out
    out, _ = render([{"type": "check", "kind": "format", "demand": "block", "removed": ["Run it."]}])
    assert "only one code block" in out


def test_problems_with_the_deliverable_files_are_listed():
    out, _ = render([{"type": "check", "kind": "deliverables",
                      "unmet": ["`report.json` does not exist", "/a.yaml does not parse as YAML (line 2)"]}])
    assert "check: 2 problems with the requested or written files — sent back to the model" in out
    assert "· `report.json` does not exist" in out and "· /a.yaml does not parse" in out


def test_a_reply_with_no_answer_that_was_asked_again_is_one_line():
    out, _ = render([{"type": "check", "kind": "empty_reply"}])
    assert "the reply had no answer and no tool call — the model was asked again" in out


def test_pinned_and_hinted_skills_are_one_line_each():
    out, _ = render([{"type": "skills", "pinned": ["verify-code"], "hinted": ["config-audit", "rule-evaluation"]}])
    assert "◇ skill attached: verify-code" in out and "◇ skills named to the model: config-audit, rule-evaluation" in out
    out, _ = render([{"type": "skills", "pinned": [], "hinted": []}])
    assert out.strip() == ""


@pytest.mark.parametrize("line, expected", [("/skill verify-code", ("skill", "verify-code")), ("/skills", ("skills", ""))])
def test_the_skill_commands_parse(line, expected):
    assert parse(line) == expected


def test_problems_that_could_not_be_sent_back_are_shown_as_left():
    out, _ = render([{"type": "check", "kind": "deliverables", "left": True,
                      "unmet": ["`report.json` does not exist in the workspace"]}])
    assert "check: 1 problem with the requested or written files is left — the answer stands" in out
    assert "· `report.json` does not exist in the workspace" in out and "sent back" not in out

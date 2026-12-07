"""Second hunt: skills, instruction files and trust. Each test shows one defect that was found and fixed."""
import json
import shutil

import pytest

import vigil.skills
from tests.test_session import collect, config
from tests.test_skills import write_skill
from vigil.sandbox import sandbox_available
from vigil.session import Session
from vigil.skills import own_dir

needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
BODY = "1. Copy the examples.\n2. Stop when they pass."


@pytest.fixture(autouse=True)
def builtin(tmp_path, monkeypatch):
    root = tmp_path / "builtin"
    root.mkdir()
    monkeypatch.setattr(vigil.skills, "builtin_dir", lambda: root)
    return root


@needs_sandbox
async def test_retry_in_a_resumed_session_whose_pinned_skill_is_gone_keeps_the_last_request(mock_server, tmp_path):
    """The engineer pinned a skill yesterday; today it is renamed (or skills = builtin). /retry in the resumed session
    must not delete the last request and its answer and then fail with an internal error."""
    write_skill(own_dir(), "verify-code", body=BODY)
    srv = await mock_server([{"content": "first answer"}, {"content": "second answer"}])
    cfg = config(tmp_path, srv.url)
    async with Session.open(cfg) as s:
        await collect(s.send("write a slug function", skills=["verify-code"]))
        sid, before = s.id, [m.content for m in await s.messages()]
    shutil.rmtree(own_dir() / "verify-code")
    async with Session.open(cfg, sid) as s:
        events = await collect(s.retry())
        after = [m.content for m in await s.messages()]
    assert after == before                                    # nothing removed
    assert [e["type"] for e in events] == ["error", "done"] and "verify-code" in events[0]["text"]


def test_a_hostile_skill_full_of_continuation_lines_does_not_stall_the_start(tmp_path):
    """Every workspace skill is parsed at the start of each session, trusted or not. Continuation lines in the front
    matter were joined by copying the whole value each time: a 1 MB SKILL.md took seconds, a repository of them
    minutes before the prompt appeared."""
    import time
    from vigil.instructions import MAX_BYTES
    from vigil.skills import _front_matter
    text = "---\nname: big\ndescription: a\n" + " x\n" * ((MAX_BYTES - 40) // 3) + "---\nbody"
    started = time.monotonic()
    values, body = _front_matter(text)
    assert time.monotonic() - started < 1.0                   # about 3.4 s before the fix, 0.1 s after
    assert values["description"].startswith("a x x") and body == "body"

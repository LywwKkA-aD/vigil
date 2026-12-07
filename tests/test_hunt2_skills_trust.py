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

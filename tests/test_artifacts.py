import stat

import pytest

from tests.test_compact import SUMMARY
from tests.test_session import call, collect, config
from vigil.artifacts import session_dir
from vigil.sandbox import sandbox_available
from vigil.session import Session

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def set_aside_path(text):
    return text[text.index("/.vigil/large_tool_results/"):].split()[0].rstrip(".,;:)'\"`")


async def test_long_output_of_one_session_cannot_be_seen_from_another(mock_server, tmp_path):
    srv = await mock_server([call("run", command="seq 1 9000"), {"content": "noted"}])
    cfg = config(tmp_path, srv.url, check_ran_code=False)
    async with Session.open(cfg) as first:
        await collect(first.send("go"))
        first_id = first.id
    path = set_aside_path(srv.requests[1]["messages"][-1]["content"])
    assert (session_dir(cfg, first_id) / path.removeprefix("/.vigil/")).is_file()
    srv.script += [call("ls", path="/.vigil/"), call("glob", pattern="**", path="/.vigil/"),
                   call("read_file", file_path=path), {"content": "nothing there"}]
    async with Session.open(cfg) as second:
        await collect(second.send("what is in /.vigil?"))
    seen = [m["content"] for m in srv.requests[-1]["messages"] if m["role"] == "tool"]
    assert len(seen) == 3 and not any("large_tool_results" in text for text in seen[:2])
    assert "not found" in seen[2] and not any("8999" in text for text in seen)


async def test_a_resumed_session_finds_its_own_set_aside_output_again(mock_server, tmp_path):
    srv = await mock_server([call("run", command="seq 1 9000"), {"content": "noted"}])
    cfg = config(tmp_path, srv.url, check_ran_code=False)
    async with Session.open(cfg) as s:
        await collect(s.send("go"))
        sid = s.id
    path = set_aside_path(srv.requests[1]["messages"][-1]["content"])
    srv.script += [call("grep", pattern="8999", path=path, output_mode="content"), {"content": "found"}]
    async with Session.open(cfg, sid) as s:
        await collect(s.send("look it up"))
    assert "8999" in srv.requests[-1]["messages"][-1]["content"]


async def test_compaction_saves_the_replaced_history_in_the_session_folder_where_read_file_finds_it(mock_server, tmp_path):
    srv = await mock_server([{"content": "first answer " + "a" * 4000}, {"content": "second answer " + "b" * 4000},
                             {"content": "third answer"}, {"content": SUMMARY}])
    cfg = config(tmp_path, srv.url, context_tokens=4000, max_tokens=400)
    async with Session.open(cfg) as s:
        for text in ("first request", "second request", "third request"):
            await collect(s.send(text))
        done = await s.compact()
        saved = session_dir(cfg, s.id) / done["file"].removeprefix("/.vigil/")
        assert "a" * 4000 in saved.read_text() and stat.S_IMODE(saved.stat().st_mode) == 0o600
        srv.script += [call("read_file", file_path=done["file"], limit=5), {"content": "read it"}]
        await collect(s.send("what did I ask first?"))
    assert "first request" in srv.requests[-1]["messages"][-1]["content"]


def test_the_session_folder_is_private_and_a_strange_id_stays_inside_the_artifacts_folder(tmp_path):
    from vigil.config import Config
    cfg = Config.load(None, workspace=tmp_path, state_dir=tmp_path / "state")
    folder = session_dir(cfg, "../../x")
    assert folder.parent == cfg.state_dir / "artifacts" and folder.is_dir()
    assert {stat.S_IMODE(p.stat().st_mode) for p in (cfg.state_dir, folder.parent, folder)} == {0o700}

import json

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from vigil.agent import build_agent
from vigil.config import Config
from vigil.frame import Frame, make_frame
from vigil.headless import run_task
from vigil.index.store import Index
from vigil.prompts import system_prompt
from vigil.sandbox import sandbox_available
from vigil.session import Session

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def test_the_default_frame_names_every_tool(tmp_path):
    text = system_prompt(tmp_path, Frame())
    assert "- run_host:" in text and "- lookup:" in text and text == system_prompt(tmp_path)


def test_a_frame_without_lookup_and_run_host_does_not_mention_them():
    text = system_prompt("/w", Frame(lookup=False, run_host=False))
    assert "lookup" not in text and "run_host" not in text
    assert "- run:" in text and "\nRules\n" in text and "from memory" in text


def test_sections_follow_the_rules_in_the_given_order(tmp_path):
    text = system_prompt(tmp_path, Frame(sections=("Environment\n- a", "Skills\n- b")))
    assert text.endswith("\n\nEnvironment\n- a\n\nSkills\n- b\n")
    assert text.index("\nRules\n") < text.index("Environment") < text.index("Skills")


def test_a_run_without_a_terminal_has_no_run_host(tmp_path):
    cfg = Config.load(None, workspace=tmp_path)
    assert make_frame(cfg).run_host is True and make_frame(cfg, interactive=False).run_host is False


def test_lookup_is_in_the_frame_only_when_the_index_has_documents(tmp_path):
    from tests.test_lookup import PSS, build_index
    cfg = Config.load(None, workspace=tmp_path, data_dir=tmp_path / "data")
    assert make_frame(cfg).lookup is False and not cfg.data_dir.exists()
    Index(cfg.data_dir / "index.db").close()
    assert make_frame(cfg).lookup is False
    build_index(cfg, {"pss.md": PSS})
    assert make_frame(cfg).lookup is True


async def test_without_documents_the_model_gets_no_lookup_tool_and_no_mention_of_it(mock_server, tmp_path):
    srv = await mock_server([{"content": "done"}])
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url, data_dir=tmp_path / "data")
    await build_agent(cfg, InMemorySaver()).ainvoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})
    assert "lookup" not in [t["function"]["name"] for t in srv.requests[0]["tools"]]
    assert "lookup" not in srv.requests[0]["messages"][0]["content"]


async def test_the_agent_gets_only_the_tools_of_its_frame(mock_server, tmp_path):
    srv = await mock_server([{"content": "done"}])
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url)
    agent = build_agent(cfg, InMemorySaver(), frame=Frame(lookup=False, run_host=False))
    await agent.ainvoke({"messages": [HumanMessage("go")]}, {"configurable": {"thread_id": "t"}})
    names = sorted(t["function"]["name"] for t in srv.requests[0]["tools"])
    assert names == ["edit_file", "glob", "grep", "ls", "read_file", "run", "write_file"]
    assert "run_host" not in srv.requests[0]["messages"][0]["content"]


async def test_a_session_keeps_its_frame_when_settings_change(mock_server, tmp_path):
    srv = await mock_server([{"content": "one"}, {"content": "two"}])
    cfg = Config.load(None, workspace=tmp_path, base_url=srv.url)
    async with Session.open(cfg) as s:
        frame = s.frame
        [e async for e in s.send("first")]
        s.reconfigure(reasoning_effort="off")
        assert s.frame is frame
        [e async for e in s.send("second")]
    assert srv.requests[0]["messages"][0] == srv.requests[1]["messages"][0]
    assert srv.requests[0]["tools"] == srv.requests[1]["tools"]


async def test_a_headless_run_offers_no_run_host(mock_server, tmp_path):
    srv = await mock_server([{"content": "4"}])
    await run_task(Config.load(None, workspace=tmp_path, base_url=srv.url), "2+2?")
    assert "run_host" not in [t["function"]["name"] for t in srv.requests[0]["tools"]]
    assert "run_host" not in srv.requests[0]["messages"][0]["content"]


def test_the_run_line_points_to_the_environment_section_only_when_there_is_one(tmp_path):
    from vigil.envsheet import HEADING
    run_line = "- run: run a bash command in a sandbox"
    plain = system_prompt(tmp_path, Frame(lookup=False, run_host=False))
    assert run_line + ". It has no network" in plain and "Environment" not in plain
    probed = system_prompt(tmp_path, Frame(lookup=False, run_host=False, sections=(f"{HEADING}\n- bash 5.3.",)))
    assert run_line + " (what it has is listed under Environment below). It has no network" in probed
    assert probed.count("Environment") == 2 and "lookup" not in probed and "run_host" not in probed

import hashlib

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from vigil.agent import build_agent
from vigil.config import Config
from vigil.envsheet import HEADING
from vigil.frame import Frame, make_frame
from vigil.prompts import system_prompt

V1 = dict(lookup=True, run_host=True, prompt="v1")
# sha256 of the v1 prompt as it was before v2 existed (commit 20f4f9d), workspace "/w"
V1_DIGESTS = {
    "full": ({}, "01a0a39c74b45c756c3906b8e0c9e1b9269929f980d14eb5511e5b78a755646b"),
    "bare": ({"lookup": False, "run_host": False}, "f74d73a9db308cf683c405483bc559129e4e1ddc9e4ebb400248d7057c087f82"),
    "nohost": ({"run_host": False}, "bd893c24786efa92a8c1c7bf6c44f981aacdfbace94b57d8ea9551b4021c6c77"),
    "nolookup": ({"lookup": False}, "b4abeeaedc02080344bc3e9481e748374f20e1c2a1d3c47f97923488e0828ef9"),
    "env": ({"lookup": False, "sections": (f"{HEADING}\n- bash 5.3.", "Skills\n- b")},
            "d146eb8838378791018cf71a7d208af854ad457be1d39383cb5cefd5cf281735"),
}


@pytest.mark.parametrize("name", V1_DIGESTS)
def test_v1_text_is_unchanged_byte_for_byte(name):
    changes, digest = V1_DIGESTS[name]
    for thinking in (True, False):
        text = system_prompt("/w", Frame(**{**V1, **changes}, thinking=thinking))
        assert hashlib.sha256(text.encode()).hexdigest() == digest


def test_the_frame_takes_the_prompt_version_and_the_thinking_mode_from_the_settings(tmp_path):
    frame = make_frame(Config.load(None, workspace=tmp_path))
    assert frame.prompt == "v2" and frame.thinking is True
    frame = make_frame(Config.load(None, workspace=tmp_path, prompt="v1", send_thinking="off"))
    assert frame.prompt == "v1" and frame.thinking is False


async def test_the_prompt_setting_chooses_the_text_the_model_gets(mock_server, tmp_path):
    srv = await mock_server([{"content": "a"}, {"content": "b"}])
    for version in ("v1", "v2"):
        cfg = Config.load(None, workspace=tmp_path, base_url=srv.url, prompt=version)
        await build_agent(cfg, InMemorySaver()).ainvoke({"messages": [HumanMessage("go")]},
                                                        {"configurable": {"thread_id": "t"}})
    v1, v2 = (r["messages"][0]["content"] for r in srv.requests)
    assert v1 == system_prompt(tmp_path, Frame(lookup=False, prompt="v1"))
    assert v2 == system_prompt(tmp_path, Frame(lookup=False, prompt="v2")) != v1


FRAMES = [Frame(lookup=lookup, run_host=host, thinking=thinking, sections=sections)
          for lookup in (True, False) for host in (True, False) for thinking in (True, False)
          for sections in ((), (f"{HEADING}\n- bash 5.3.",))]


@pytest.mark.parametrize("frame", FRAMES)
def test_v2_names_exactly_the_tools_of_its_frame_and_no_plan_tool(frame):
    text = system_prompt("/w", frame)
    assert ("lookup" in text) == frame.lookup and ("run_host" in text) == frame.run_host
    assert "plan" not in text.lower() and text == system_prompt("/w", frame)


def test_v2_core_stays_within_sixty_lines():
    text = system_prompt("/w", Frame())
    assert len(text.splitlines()) <= 60 and len(text) <= 4500


def test_v2_says_where_commands_and_file_tools_put_the_workspace():
    text = system_prompt("/home/u/ws", Frame())
    assert "start in the workspace, /home/u/ws: it is their current directory" in text and "./src/app.py" in text
    assert 'In a command, "/" is the root of the machine' in text and 'Only the file tools call the workspace "/"' in text


def test_v2_carries_the_testing_format_and_rule_set_lines_and_does_not_hurry():
    text = system_prompt("/w", Frame())
    assert "exits non-zero when any check fails" in text and "stop changing that part and go on with the other" in text
    assert "the final answer is exactly that and nothing else" in text
    assert "prints the result for every case. Answer from its output." in text
    assert "A run has a limited" in system_prompt("/w", Frame(prompt="v1")) and "limited" not in text
    assert "steps" not in text.replace("recent steps", "")


def test_v2_thinking_line_follows_whether_thinking_is_sent_back():
    sent, not_sent = (system_prompt("/w", Frame(thinking=flag)) for flag in (True, False))
    assert "earlier thinking stays visible for recent steps; older thinking may be dropped" in sent
    assert "not shown to you again" in not_sent and "stays visible" not in not_sent
    assert all("notes file under /tmp" in text for text in (sent, not_sent))


def test_v2_long_task_routine_lists_deliverables_first_and_checks_them_last():
    text = system_prompt("/w", Frame())
    routine = text[text.index("\nLong tasks"):]
    assert "deliverables and constraints" in routine and "every deliverable exists and every constraint holds" in routine

"""The sources of a web answer: what the answer cites is checked against what the session really read, and the
engineer gets the list from vigil, not from the model."""
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from tests.test_agent import call
from tests.test_web_tool import GUARD, SEARX, Searx, Sites
from vigil.agent import build_agent
from vigil.config import Config
from vigil.events import stream_events
from vigil.frame import make_frame
from vigil.sandbox import sandbox_available
from vigil.web.cited import cited, lines
from vigil.web.tool import Web

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
SEARCH = call("web_search", query="trafilatura 2.4 changelog")
PAGE = "https://example.org/trafilatura-2.4-changelog"


async def run(mock_server, tmp_path, script, request="go", **cfg):
    srv = await mock_server(script)
    searx, sites = Searx(), Sites()
    config = Config.load(None, workspace=tmp_path, base_url=srv.url, check_ran_code=False, web=True, searxng_url=SEARX,
                         web_confirm="session", **cfg)
    web = Web(config, tmp_path / "web-session", client=searx.client, guard=GUARD, fetch_client=sites.client, resolver=sites.resolver)
    agent = build_agent(config, InMemorySaver(), frame=make_frame(config, interactive=False), web=web)
    stream = stream_events(agent, {"messages": [HumanMessage(request)]}, {"configurable": {"thread_id": "t"}})
    return [e async for e in stream], srv, web


def of(events, kind):
    return [e for e in events if e["type"] == kind]


def notes(srv) -> list[str]:
    """What vigil wrote to the model in the last request, after the engineer's own message."""
    return [m["content"] for m in srv.requests[-1]["messages"][2:] if m["role"] == "user"]


def test_the_ids_an_answer_cites_are_found_once_each_in_the_order_they_appear():
    assert cited("It is 2.4.1 [S3], see also [C1, S2] and [s3]; not [x1], [S] or S4.") == ["S3", "C1", "S2"]
    assert cited("") == [] and cited("an array a[0] and a list [1, 2]") == []


async def test_an_accepted_answer_comes_with_the_pages_that_were_read_for_it(mock_server, tmp_path):
    script = [SEARCH, call("web_fetch", source="S1"), {"content": "It is 2.4.1 [S1]."}]
    events, srv, web = await run(mock_server, tmp_path, script)
    assert len(srv.requests) == 3 and not of(events, "check")
    assert of(events, "sources") == [{"type": "sources", "unknown": [], "read": [
        {"id": "S1", "title": "About trafilatura 2.4 changelog", "url": PAGE, "cited": True}], "unread": []}]
    assert events[-2]["type"] == "answer" and events.index(of(events, "sources")[0]) < len(events) - 2


async def test_a_page_that_was_read_and_not_cited_is_listed_as_such(mock_server, tmp_path):
    script = [SEARCH, call("web_search", query="another matter"), call("web_fetch", source="S2"), call("web_fetch", source="S1"),
              {"content": "It is 2.4.1 [S1]."}]
    events, srv, web = await run(mock_server, tmp_path, script)
    assert [(s["id"], s["cited"]) for s in of(events, "sources")[0]["read"]] == [("S2", False), ("S1", True)]


async def test_a_quick_answer_from_a_search_result_stands_and_the_result_is_named_as_not_read(mock_server, tmp_path):
    events, srv, web = await run(mock_server, tmp_path, [SEARCH, {"content": "It is 2.4.1 [S1]."}])
    assert len(srv.requests) == 2 and not of(events, "check")
    assert of(events, "sources") == [{"type": "sources", "read": [], "unknown": [], "unread": [
        {"id": "S1", "title": "About trafilatura 2.4 changelog", "url": PAGE, "cited": True}]}]


async def test_an_answer_that_only_a_program_reads_is_not_sent_back_for_ids(mock_server, tmp_path):
    script = [SEARCH, call("web_fetch", source="S1"), {"content": '{"version": "2.4.1"}'}]
    events, srv, web = await run(mock_server, tmp_path, script, request="Answer with one JSON object only.")
    assert len(srv.requests) == 3 and not of(events, "check")
    assert [(s["id"], s["cited"]) for s in of(events, "sources")[0]["read"]] == [("S1", False)]


async def test_an_id_that_is_no_source_of_the_session_goes_back_and_is_named_to_the_engineer(mock_server, tmp_path):
    script = [SEARCH, call("web_fetch", source="S1"), {"content": "It is 2.4.1 [S1], confirmed by [S9]."},
              {"content": "It is 2.4.1 [S1], confirmed by [S9]."}]
    events, srv, web = await run(mock_server, tmp_path, script)
    assert len(srv.requests) == 4
    assert "[S9] is not a source of this session" in notes(srv)[-1]
    # the real model cited a record as [S1] when its ID was [C1], and on "not a source" took the citation out
    assert "Read for this request: [S1] " in notes(srv)[-1]
    assert of(events, "sources")[0]["unknown"] == ["S9"]


async def test_an_answer_that_names_no_source_after_a_page_was_read_goes_back_once(mock_server, tmp_path):
    script = [SEARCH, call("web_fetch", source="S1"), {"content": "It is 2.4.1."}, {"content": "It is 2.4.1 [S1]."}]
    events, srv, web = await run(mock_server, tmp_path, script)
    assert len(srv.requests) == 4
    assert "names no source" in notes(srv)[-1] and "[S1]" in notes(srv)[-1]
    assert [(s["id"], s["cited"]) for s in of(events, "sources")[0]["read"]] == [("S1", True)]


async def test_a_second_answer_is_not_sent_back_again(mock_server, tmp_path):
    script = [SEARCH, call("web_fetch", source="S1"), {"content": "It is 2.4.1."}, {"content": "It is 2.4.1, as I said."}]
    events, srv, web = await run(mock_server, tmp_path, script)
    assert len(srv.requests) == 4 and events[-2] == {"type": "answer", "text": "It is 2.4.1, as I said."}
    assert [(s["id"], s["cited"]) for s in of(events, "sources")[0]["read"]] == [("S1", False)]


async def test_a_request_that_used_no_web_gets_no_sources(mock_server, tmp_path):
    events, srv, web = await run(mock_server, tmp_path, [{"content": "An array index looks like a[0] or [S1]."}])
    assert len(srv.requests) == 1 and not of(events, "sources") and not of(events, "check")


async def test_a_question_to_the_engineer_is_not_checked(mock_server, tmp_path):
    events, srv, web = await run(mock_server, tmp_path, [SEARCH, {"content": "Do you mean version 2.4 [S1] or 2.5?"}])
    assert len(srv.requests) == 2


async def test_only_the_pages_of_this_request_are_listed(mock_server, tmp_path):
    script = [SEARCH, call("web_fetch", source="S1"), {"content": "It is 2.4.1 [S1]."},
              {"content": "As before, 2.4.1 [S1]."}]
    srv = await mock_server(script)
    searx, sites = Searx(), Sites()
    config = Config.load(None, workspace=tmp_path, base_url=srv.url, check_ran_code=False, web=True, searxng_url=SEARX, web_confirm="session")
    web = Web(config, tmp_path / "web-session", client=searx.client, guard=GUARD, fetch_client=sites.client, resolver=sites.resolver)
    agent = build_agent(config, InMemorySaver(), frame=make_frame(config, interactive=False), web=web)
    thread = {"configurable": {"thread_id": "t"}}
    [e async for e in stream_events(agent, {"messages": [HumanMessage("go")]}, thread)]
    events = [e async for e in stream_events(agent, {"messages": [HumanMessage("and again?")]}, thread)]
    # read in an earlier request of the session: the citation stands, and the page is listed because it is cited
    assert len(srv.requests) == 4 and not of(events, "check")
    assert [(s["id"], s["cited"]) for s in of(events, "sources")[0]["read"]] == [("S1", True)]


def test_the_block_for_the_engineer_says_what_was_read_and_what_was_not():
    event = {"type": "sources", "unknown": ["S9"],
             "read": [{"id": "C1", "title": "CVE-2024-3094", "url": "https://nvd.nist.gov/vuln/detail/CVE-2024-3094", "cited": False},
                      {"id": "S2", "title": "Release notes", "url": "https://example.org/notes", "cited": True}],
             "unread": [{"id": "S7", "title": "XZ 5.6.2 released", "url": "https://example.org/xz", "cited": True}]}
    assert lines(event) == [
        "Sources (read for this answer)",
        "  [C1] CVE-2024-3094 — https://nvd.nist.gov/vuln/detail/CVE-2024-3094 (not cited in the answer)",
        "  [S2] Release notes — https://example.org/notes",
        "Cited and not read (only the title and two lines of the search result were seen)",
        "  [S7] XZ 5.6.2 released — https://example.org/xz",
        "Cited and not a source of this session: [S9]",
    ]
    assert lines({"type": "sources", "read": [], "unread": [], "unknown": []}) == []


def test_the_terminal_prints_the_block_under_the_answer_that_stands():
    from tests.test_ui import render
    event = {"type": "sources", "unknown": [], "unread": [],
             "read": [{"id": "S2", "title": "Release \x1b[31mnotes", "url": "https://example.org/notes", "cited": True}]}
    out, _ = render([{"type": "text_delta", "text": "It is 2.4.1 [S2]."}, event, {"type": "answer", "text": "It is 2.4.1 [S2]."},
                     {"type": "done", "reason": "answer"}])
    assert out.index("It is 2.4.1 [S2].") < out.index("Sources (read for this answer)") < out.index("[S2] Release")
    assert "https://example.org/notes" in out and "\x1b[31mnotes" not in out
    out, _ = render([{"type": "text_delta", "text": "Done."}, {"type": "answer", "text": "Done."}, {"type": "done", "reason": "answer"}])
    assert "Sources" not in out


def test_a_check_of_the_sources_is_one_line_in_the_terminal():
    from tests.test_ui import render
    out, _ = render([{"type": "check", "kind": "sources", "unmet": ["[S1] is cited and was not read", "the answer names no source"]}])
    assert "◇ check: the sources of the answer do not hold — sent back to the model" in out
    assert "  · [S1] is cited and was not read" in out and "  · the answer names no source" in out and "not met" not in out


async def test_the_headless_result_holds_the_sources_and_the_command_prints_them_after_the_answer(mock_server, tmp_path, capsys, monkeypatch):
    import asyncio

    from vigil.cli import main
    event = {"type": "sources", "unknown": ["S9"], "unread": [],
             "read": [{"id": "S2", "title": "Release notes", "url": "https://example.org/notes", "cited": True}]}
    answer = ["It is 2.4.1 [S2]."]

    async def events(self, text, skills=()):
        for e in ({"type": "text_delta", "text": answer[0]}, event, {"type": "answer", "text": answer[0]}, {"type": "done", "reason": "answer"}):
            yield e

    srv = await mock_server([])
    monkeypatch.setattr("vigil.session.Session.send", events)
    out = tmp_path / "result.json"
    (tmp_path / "task.txt").write_text("go")
    argv = ["--workspace", str(tmp_path), "--set", f"base_url={srv.url}", "run", "--json", str(out), "--task", str(tmp_path / "task.txt")]
    code = await asyncio.to_thread(main, argv)
    shown = capsys.readouterr()
    assert code == 0 and shown.out == ("It is 2.4.1 [S2].\n\nSources (read for this answer)\n  [S2] Release notes — https://example.org/notes\n"
                                       "Cited and not a source of this session: [S9]\n")
    import json
    assert json.loads(out.read_text())["sources"] == {k: v for k, v in event.items() if k != "type"}
    # an answer that cites nothing may be one a program reads (only JSON, say): the list goes beside it, not into it
    answer[0] = '{"version": "2.4.1"}'
    code = await asyncio.to_thread(main, argv)
    shown = capsys.readouterr()
    assert shown.out == '{"version": "2.4.1"}\n' and "vigil: note: Sources (read for this answer)" in shown.err
    assert "[S2] Release notes — https://example.org/notes" in shown.err


async def test_the_model_is_told_that_vigil_lists_the_sources_and_that_only_read_pages_count(mock_server, tmp_path):
    events, srv, web = await run(mock_server, tmp_path, [{"content": "done"}])
    system = srv.requests[0]["messages"][0]["content"]
    assert "vigil lists the pages behind the IDs" in system and "write no list of sources" in system
    assert "Cite a page only when you read it" in system
    assert "the ID that the result or the page carries" in " ".join(system.split()) and "[C1]" in system


def test_a_run_that_ends_without_an_answer_does_not_carry_its_sources_into_the_next():
    from tests.test_ui import render
    event = {"type": "sources", "unknown": [], "unread": [],
             "read": [{"id": "S2", "title": "Release notes", "url": "https://example.org/notes", "cited": True}]}
    out, _ = render([event, {"type": "done", "reason": "cancelled"},
                     {"type": "text_delta", "text": "Done."}, {"type": "answer", "text": "Done."}, {"type": "done", "reason": "answer"}])
    assert "Sources" not in out


def test_a_record_that_came_from_another_site_than_asked_is_listed_as_what_was_read(tmp_path):
    """On the real model NVD did not answer, the record of cve.org was read in its place, and the block for the
    engineer still named NVD's page."""
    from langchain_core.messages import ToolMessage
    from vigil.web import records
    from vigil.web.cited import account
    config = Config.load(None, workspace=tmp_path, web=True, searxng_url=SEARX)
    web = Web(config, tmp_path / "web-session", guard=GUARD)
    name = web.sources.add("https://nvd.nist.gov/vuln/detail/CVE-2024-3094", "CVE-2024-3094", record=True)
    web.pages[name] = ("https://cveawg.mitre.org/api/cve/CVE-2024-3094", "CVE-2024-3094 (cve.org record)", [])
    web._shown = [name]
    found = account("It is 10.0 [C1].", [ToolMessage("…", name="web_fetch", tool_call_id="1")], web)
    assert found["read"] == [{"id": "C1", "title": "CVE-2024-3094 (cve.org record)",
                              "url": "https://www.cve.org/CVERecord?id=CVE-2024-3094", "cited": True}]
    assert records.page_of("https://services.nvd.nist.gov/rest/json/cves/2.0?cveId=CVE-2024-3094") == "https://nvd.nist.gov/vuln/detail/CVE-2024-3094"
    assert records.page_of("https://example.org/api/cve/CVE-2024-3094") is None

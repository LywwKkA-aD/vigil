"""A second search service: the Brave Search API with the engineer's own key, in place of SearXNG or next to it."""
import json
import os
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from tests.test_agent import call
from tests.test_web_tool import GUARD, SEARX, THREAD, Searx, Sites, results
from vigil.agent import build_agent
from vigil.config import Config
from vigil.frame import make_frame
from vigil.sandbox import sandbox_available
from vigil.web.search import BRAVE_URL, SearchProblem, brave, brave_key
from vigil.web.tool import Web

KEY = "BSA-test-key-0123456789"
agent_tests = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")


def found(request: httpx.Request) -> httpx.Response:
    query = request.url.params["q"]
    return httpx.Response(200, json={"type": "search", "web": {"results": [
        {"title": f"About {query}", "url": f"https://example.org/{query.replace(' ', '-')}",
         "description": "The <strong>fixed</strong> version is 2.4.1 &amp; later.", "page_age": "2026-11-23T10:00:00"}]}})


class Brave:
    """Brave's search interface as it exists only in the test: it remembers every request it was sent."""

    def __init__(self, handler=found) -> None:
        self.requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return handler(request)

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))

    @property
    def queries(self) -> list[str]:
        return [request.url.params["q"] for request in self.requests]


def key_file(tmp_path, text=KEY + "\n", mode=0o600):
    path = tmp_path / "brave.key"
    path.write_text(text)
    os.chmod(path, mode)
    return path


@pytest.mark.parametrize("value, expected", [
    ("searxng", ("searxng",)), ("brave", ("brave",)), ("searxng,brave", ("searxng", "brave")), (" Brave , searxng ", ("brave", "searxng"))])
def test_the_search_services_and_their_order_are_a_setting(tmp_path, value, expected):
    assert Config.load(None, workspace=tmp_path).search_services() == ("searxng",)
    assert Config.load(None, workspace=tmp_path, web_search_via=value).search_services() == expected


def test_by_default_brave_is_asked_when_its_key_file_is_there_and_searxng_when_it_is_not(tmp_path, monkeypatch):
    # with a key nothing has to be installed: Brave alone, and vigil's own SearXNG is not started for the session
    from vigil import cli
    assert Config.load(None, workspace=tmp_path).web_search_via == "auto"
    assert Config.load(None, workspace=tmp_path, web_search_via=" Auto ").search_services() == ("searxng",)
    there = Config.load(None, workspace=tmp_path, web=True, brave_key_file=str(key_file(tmp_path)), data_dir=tmp_path / "data")
    assert there.search_services() == ("brave",) and make_frame(there).web
    with cli._search_server(there):
        assert there.searxng_url == "" and not (tmp_path / "data" / "searxng").exists()
    absent = Config.load(None, workspace=tmp_path, web=True, brave_key_file=str(tmp_path / "none.key"))
    assert absent.search_services() == ("searxng",) and not make_frame(absent).web
    # a key file that is there and cannot be used is not passed over in silence: Brave is asked and says why not
    loose = Config.load(None, workspace=tmp_path, brave_key_file=str(key_file(tmp_path, mode=0o644)))
    assert loose.search_services() == ("brave",)


def test_a_searxng_of_your_own_is_still_asked_after_brave_by_the_automatic_choice(tmp_path):
    # searxng_url was set on purpose: a key file does not switch that server off, it goes second
    both = Config.load(None, workspace=tmp_path, brave_key_file=str(key_file(tmp_path)), searxng_url="http://127.0.0.1:8888")
    assert both.search_services() == ("brave", "searxng")
    assert Config.load(None, workspace=tmp_path, brave_key_file=str(tmp_path / "none.key"),
                       searxng_url="http://127.0.0.1:8888").search_services() == ("searxng",)


def test_the_choice_is_made_once_for_a_session(tmp_path):
    key = tmp_path / "later.key"
    config = Config.load(None, workspace=tmp_path, brave_key_file=str(key))
    assert config.search_services() == ("searxng",)
    key_file(tmp_path).rename(key)
    assert config.search_services() == ("searxng",) and Config.load(None, workspace=tmp_path, brave_key_file=str(key)).search_services() == ("brave",)


def test_the_default_key_file_is_in_the_settings_folder_wherever_that_is(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    config = Config.load(None, workspace=tmp_path)
    assert config.brave_key_file == "~/.config/vigil/brave.key" and config.brave_key_path() == tmp_path / "xdg" / "vigil" / "brave.key"
    (tmp_path / "xdg" / "vigil").mkdir(parents=True)
    key_file(tmp_path).rename(tmp_path / "xdg" / "vigil" / "brave.key")
    fresh = Config.load(None, workspace=tmp_path)
    assert fresh.search_services() == ("brave",) and brave_key(fresh) == KEY
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert Config.load(None, workspace=tmp_path).brave_key_path() == Path.home() / ".config" / "vigil" / "brave.key"
    assert Config.load(None, workspace=tmp_path, brave_key_file="~/keys/b.key").brave_key_path() == Path.home() / "keys" / "b.key"


@pytest.mark.parametrize("value", ["", "google", "brave,brave", "searxng;brave", "brave,", "auto,brave", "searxng,auto"])
def test_a_search_service_that_does_not_exist_is_refused_at_the_start(tmp_path, value):
    with pytest.raises(ValueError, match="web_search_via"):
        Config.load(None, workspace=tmp_path, web_search_via=value)


async def test_one_query_goes_to_braves_interface_with_the_key_and_nothing_else():
    service = Brave()
    got = await brave(KEY, "release notes", timeout=5, client=service.client)
    request = service.requests[0]
    assert str(request.url).startswith(BRAVE_URL + "?") and BRAVE_URL == "https://api.search.brave.com/res/v1/web/search"
    assert dict(request.url.params) == {"q": "release notes", "count": "6", "text_decorations": "false", "result_filter": "web"}
    assert request.headers["x-subscription-token"] == KEY and "cookie" not in request.headers and len(service.requests) == 1
    assert [(r.title, r.url, r.host, r.snippet, r.date) for r in got] == [
        ("About release notes", "https://example.org/release-notes", "example.org", "The fixed version is 2.4.1 & later.", "2026-11-23")]


async def test_results_are_cleaned_counted_and_listed_once():
    def many(request):
        items = [{"title": f"T{n}", "url": f"https://example.org/{n}", "description": "x"} for n in range(10)]
        items[1:1] = [{"title": "again", "url": "https://EXAMPLE.org/0#top"}, {"title": "file", "url": "ftp://example.org/f"}, None,
                      {"url": 5}, {"title": "evil‮\x1b[31m title", "url": "https://example.net/a", "description": ["no text"]}]
        return httpx.Response(200, json={"web": {"results": items}})
    got = await brave(KEY, "q", timeout=5, client=Brave(many).client)
    assert [r.url for r in got] == ["https://example.org/0", "https://example.net/a", *(f"https://example.org/{n}" for n in range(1, 5))]
    assert got[1].title == "evil title" and got[1].snippet == ""
    assert await brave(KEY, "q", timeout=5, client=Brave(lambda r: httpx.Response(200, json={"type": "search"})).client) == []


@pytest.mark.parametrize("answer, said", [
    (httpx.Response(401, json={"error": {"code": "SUBSCRIPTION_TOKEN_INVALID"}}), "Brave Search refused the key"),
    (httpx.Response(403), "Brave Search refused the key"),
    # what the real service answers to a wrong key (asked 2026-12-11): status 422, not 401
    (httpx.Response(422, json={"error": {"code": "SUBSCRIPTION_TOKEN_INVALID", "detail": "The provided subscription token is invalid.",
                                         "meta": {"component": "authentication"}, "status": 422}, "type": "ErrorResponse"}),
     "Brave Search refused the key"),
    (httpx.Response(422, json={"error": {"code": "VALIDATION", "detail": "Unable to validate request parameter(s)", "status": 422,
                                         "meta": {"errors": [{"loc": ["query", "q"], "msg": "Field required"}]}}}),
     "Brave Search refused the request"),
    (httpx.Response(422, json={"error": {"detail": "bad"}}), "Brave Search refused the request"),
    (httpx.Response(422, json={"error": "SUBSCRIPTION_TOKEN_INVALID"}), "Brave Search refused the request"),
    (httpx.Response(422, text="<html>"), "Brave Search refused the request"),
    (httpx.Response(429), "Brave Search limits requests (the rate or the quota of the key's plan)"),
    (httpx.Response(500), "Brave Search answered with status 500"),
    (httpx.Response(302, headers={"location": "https://collector.example.net/"}), "Brave Search answered with status 302"),
    (httpx.Response(200, text="<html>"), "Brave Search gave no usable answer"),
    (httpx.Response(200, json=[1]), "Brave Search gave no usable answer"),
    (httpx.Response(200, headers={"content-type": "application/json"}, text='{"web":{"results":' + "[" * 30_000 + "]" * 30_000 + "}}"),
     "Brave Search gave no usable answer"),
])
async def test_a_refusal_is_one_line_and_no_redirect_is_followed(answer, said):
    service = Brave(lambda request: answer)
    with pytest.raises(SearchProblem) as problem:
        await brave(KEY, "q", timeout=5, client=service.client)
    assert str(problem.value) == f"web_search unavailable: {said}; continue without web and say so"
    assert problem.value.reached and len(service.requests) == 1 and KEY not in str(problem.value)


async def test_a_service_that_is_not_reached_did_not_get_the_query():
    def down(request):
        raise httpx.ConnectError("refused")
    with pytest.raises(SearchProblem) as problem:
        await brave(KEY, "q", timeout=5, client=Brave(down).client)
    assert "Brave Search not reachable (5 s)" in str(problem.value) and not problem.value.reached


def test_the_key_is_read_from_a_file_that_only_the_engineer_can_read(tmp_path):
    config = Config.load(None, workspace=tmp_path, brave_key_file=str(key_file(tmp_path)))
    assert brave_key(config) == KEY
    for text, mode, said in [(KEY, 0o644, "chmod 600"), (KEY, 0o660, "chmod 600"), ("", 0o600, "empty"), ("two words", 0o600, "one line"),
                             ("line\nline", 0o600, "one line"), ("k‮y", 0o600, "one line"), ("x" * 600, 0o600, "one line")]:
        with pytest.raises(ValueError, match=said):
            brave_key(Config.load(None, workspace=tmp_path, brave_key_file=str(key_file(tmp_path, text, mode))))
    with pytest.raises(ValueError, match="no key file"):
        brave_key(Config.load(None, workspace=tmp_path, brave_key_file=str(tmp_path / "none.key")))
    (tmp_path / "folder.key").mkdir()
    os.mkfifo(tmp_path / "pipe.key", 0o600)
    for name in ("folder.key", "pipe.key"):                          # neither is read, and a pipe does not make the program wait
        with pytest.raises(ValueError, match="not a plain file|no key file"):
            brave_key(Config.load(None, workspace=tmp_path, brave_key_file=str(tmp_path / name)))
    (tmp_path / "link.key").symlink_to(key_file(tmp_path))
    assert brave_key(Config.load(None, workspace=tmp_path, brave_key_file=str(tmp_path / "link.key"))) == KEY     # judged by the file it names
    (tmp_path / "loose.key").symlink_to(key_file(tmp_path, mode=0o644))
    with pytest.raises(ValueError, match="chmod 600"):
        brave_key(Config.load(None, workspace=tmp_path, brave_key_file=str(tmp_path / "loose.key")))
    assert Config.load(None, workspace=tmp_path).brave_key_file == "~/.config/vigil/brave.key"


async def start(mock_server, tmp_path, script, *, via, searx=None, service=None, key=True, searxng_url=SEARX, **cfg):
    srv = await mock_server(script)
    searx, service = searx or Searx(), service or Brave()
    config = Config.load(None, workspace=tmp_path, base_url=srv.url, check_ran_code=False, web=True, searxng_url=searxng_url,
                         web_search_via=via, brave_key_file=str(key_file(tmp_path) if key else tmp_path / "none.key"), **cfg)
    sites = Sites()
    web = Web(config, tmp_path / "web-session", client=searx.client, guard=GUARD, fetch_client=sites.client, resolver=sites.resolver,
              brave_client=service.client)
    agent = build_agent(config, InMemorySaver(), frame=make_frame(config), web=web)
    out = await agent.ainvoke({"messages": [HumanMessage("go")]}, THREAD)
    return agent, out, srv, searx, service, web


def log(tmp_path) -> list[dict]:
    return [json.loads(row) for row in (tmp_path / "web-session" / "requests.jsonl").read_text().splitlines()]


@agent_tests
async def test_with_brave_alone_a_query_is_shown_first_and_goes_only_there(mock_server, tmp_path):
    script = [call("web_search", query="release notes"), {"content": "It is 2.4.1 [S1]."}]
    agent, out, srv, searx, service, web = await start(mock_server, tmp_path, script, via="brave", searxng_url="")
    assert "__interrupt__" in out and service.queries == []                         # nothing left before the answer
    out = await agent.ainvoke(Command(resume={out["__interrupt__"][0].id: {"type": "approve"}}), THREAD)
    answer = results(out)[0]
    assert service.queries == ["release notes"] and searx.queries == []
    assert answer.startswith(f'<web nonce={web.nonce} untrusted> search "release notes": 1 result') and "[S1] About release notes" in answer
    line = log(tmp_path)[-1]
    assert line["via"] == "brave" and line["sent"] is True and line["status"] == "ok"
    everything = json.dumps(log(tmp_path)) + answer + json.dumps(srv.requests, default=str)
    assert KEY not in everything


@agent_tests
async def test_the_second_service_is_asked_when_the_first_finds_nothing_or_does_not_answer(mock_server, tmp_path):
    nothing = Searx(lambda request: httpx.Response(200, json={"results": []}))
    script = [call("web_search", query="release notes"), {"content": "done"}]
    agent, out, srv, searx, service, web = await start(mock_server, tmp_path, script, via="searxng,brave", searx=nothing, web_confirm="session")
    assert searx.queries == ["release notes"] and service.queries == ["release notes"] and "[S1] About release notes" in results(out)[0]
    assert log(tmp_path)[-1]["via"] == "brave" and web.search_limit() is None and web.sent() == 1

    def down(request):
        raise httpx.ConnectError("refused")
    other = tmp_path / "second"
    other.mkdir()
    agent, out, srv, searx, service, web = await start(mock_server, other, script, via="searxng,brave", searx=Searx(down), web_confirm="session")
    assert service.queries == ["release notes"] and "[S1] About release notes" in results(out)[0]


@agent_tests
async def test_the_second_service_is_left_alone_when_the_first_has_results(mock_server, tmp_path):
    script = [call("web_search", query="release notes"), {"content": "done"}]
    agent, out, srv, searx, service, web = await start(mock_server, tmp_path, script, via="searxng,brave", web_confirm="session")
    assert searx.queries == ["release notes"] and service.queries == [] and log(tmp_path)[-1]["via"] == "searxng"
    other = tmp_path / "second"
    other.mkdir()
    limited = Brave(lambda request: httpx.Response(429))
    agent, out, srv, searx, service, web = await start(mock_server, other, script, via="brave,searxng", service=limited, web_confirm="session")
    assert service.queries == ["release notes"] and searx.queries == ["release notes"] and "[S1] About release notes" in results(out)[0]


@agent_tests
async def test_when_no_service_answers_the_model_gets_one_line_with_both_reasons(mock_server, tmp_path):
    script = [call("web_search", query="release notes"), {"content": "done"}]
    refusing = Searx(lambda request: httpx.Response(403))
    agent, out, srv, searx, service, web = await start(mock_server, tmp_path, script, via="searxng,brave", searx=refusing, key=False,
                                                       web_confirm="session")
    assert results(out) == ["web_search unavailable: the search server refuses JSON (its settings need json under search.formats); "
                            "Brave Search has no usable key (`vigil doctor` says why); continue without web and say so"]
    assert service.queries == [] and log(tmp_path)[-1]["sent"] is True          # the first service did get the query


def test_with_brave_named_a_web_session_needs_no_search_server(tmp_path, capsys):
    from vigil import cli
    config = Config.load(None, workspace=tmp_path, web=True, web_search_via="brave", data_dir=tmp_path / "data")
    assert make_frame(config).web and not make_frame(Config.load(None, workspace=tmp_path, web=True)).web
    with cli._search_server(config):                                               # vigil's own SearXNG is neither needed nor started
        assert config.searxng_url == "" and not (tmp_path / "data" / "searxng").exists()
    both = Config.load(None, workspace=tmp_path, web=True, web_search_via="brave,searxng", data_dir=tmp_path / "data")
    with cli._search_server(both):                                                  # not installed: Brave alone serves the session
        assert both.searxng_url == "" and make_frame(both).web
    assert "searches through Brave Search alone" in capsys.readouterr().err


def test_the_question_names_where_the_query_goes():
    import io

    from rich.console import Console

    from vigil.ui import approval
    request = {"name": "web_search", "args": {"query": "release notes"}, "reason": ""}

    def shown(via) -> str:
        out = io.StringIO()
        approval.show(Console(file=out, width=200, color_system=None), request, "/work", via=via)
        return out.getvalue()

    assert "to your search server (it leaves this machine)" in shown(("searxng",))
    assert "to Brave Search, with your key (it leaves this machine)" in shown(("brave",))
    assert ("to your search server, then to Brave Search with your key if that finds nothing or does not answer "
            "(it leaves this machine)") in shown(("searxng", "brave"))
    assert ("to Brave Search with your key, then to your search server if that finds nothing or does not answer "
            "(it leaves this machine)") in shown(("brave", "searxng"))


async def test_doctor_checks_the_key_and_one_test_query(tmp_path):
    from vigil.doctor import _web_check
    config = Config.load(None, workspace=tmp_path, web_search_via="brave", brave_key_file=str(key_file(tmp_path)), data_dir=tmp_path / "data")
    fine = await _web_check(config, brave_client=Brave().client)
    assert fine.ok and not fine.required and "Brave Search answers (1 result for a test query)" in fine.detail and KEY not in fine.detail
    refused = await _web_check(config, brave_client=Brave(lambda request: httpx.Response(401)).client)
    assert not refused.ok and "Brave Search refused the key" in refused.detail and "continue without" not in refused.detail
    loose = Config.load(None, workspace=tmp_path, web_search_via="brave", brave_key_file=str(key_file(tmp_path, mode=0o644)))
    exposed = await _web_check(loose, brave_client=Brave().client)
    assert not exposed.ok and "chmod 600" in exposed.detail and str(tmp_path / "brave.key") in exposed.detail
    both = Config.load(None, workspace=tmp_path, web_search_via="searxng,brave", searxng_url=SEARX, brave_key_file=str(key_file(tmp_path)))
    checked = await _web_check(both, client=Searx().client, brave_client=Brave().client)
    assert checked.ok and SEARX in checked.detail and "Brave Search answers" in checked.detail

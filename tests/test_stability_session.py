"""Stability of sessions over a working day: /undo and /retry after a compaction or a stop, results that finished
before a cancel, the step budget across an approval, compaction that keeps failing, the remote tunnel and a damaged
checkpoint database. Each test was first seen failing; it stays as a guard."""
import asyncio
import json
import os
import sys

import pytest

from tests.ptyterm import PtyTerminal
from tests.test_app import input_line
from tests.test_session import call, collect, config
from vigil.compact import SUMMARY as SUMMARY_KEY
from vigil.sandbox import sandbox_available
from vigil.session import Session

pytestmark = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
LONG = "Please audit the following configuration carefully. " * 120        # about 2,000 tokens
LOUD = "python3 -c \"print('x' * 4000)\""
OVER = {"prompt_tokens": 3100, "completion_tokens": 50}                    # above 75 % of a 4000-token context
SUMMARY = "REQUEST:\nthe earlier question was answered; then two steps.\nDONE:\nboth steps ran.\nOPEN:\nnone"


def small(tmp_path, url, **kw):
    return config(tmp_path, url, context_tokens=4000, max_tokens=400, check_ran_code=False, **kw)


async def compacted_run(mock_server, tmp_path, *more):
    """An earlier exchange, then a run long enough that its own request is replaced by the summary."""
    srv = await mock_server([{"content": "earlier answer"}, call("run", command=LOUD), {**call("run", command=LOUD), "usage": OVER},
                             {"content": SUMMARY}, {"content": "all done"}, *more])
    return srv, small(tmp_path, srv.url)


# ---- /undo and /retry after a compaction


async def test_undo_after_a_compaction_does_not_throw_away_the_summary(mock_server, tmp_path):
    srv = await mock_server([call("run", command="echo checked"), {"content": "All checked."},
                             {"content": "REQUEST:\naudit\nDONE:\nnone\nFILES:\nnone\nFACTS:\nnone\nFAILED:\nnone\nOPEN:\nnone"}])
    cfg = config(tmp_path, srv.url, context_tokens=8000, max_tokens=1000)
    async with Session.open(cfg) as s:
        await collect(s.send(LONG))
        assert (await s.compact()) is not None
        before = await s.messages()
        assert before[0].additional_kwargs.get("vigil_summary")
        await s.undo()
        after = await s.messages()
    assert any(m.additional_kwargs.get("vigil_summary") for m in after), [m.type for m in after]


async def test_undo_after_a_compacted_run_does_not_wipe_the_earlier_requests(mock_server, tmp_path):
    srv, cfg = await compacted_run(mock_server, tmp_path)
    async with Session.open(cfg) as s:
        await collect(s.send("earlier question"))
        await collect(s.send("please do the two steps"))
        done = await s.undo()
        left = await s.messages()
    # either undo says it cannot separate the last request from the summary, or what the summary held of the
    # earlier work survives
    assert not done or any(m.additional_kwargs.get(SUMMARY_KEY) for m in left), [str(m.content)[:40] for m in left]


async def test_retry_after_a_compaction_does_not_send_the_summary_as_the_engineers_request(mock_server, tmp_path):
    summary = "REQUEST:\naudit\nDONE:\nnone\nFILES:\nnone\nFACTS:\nnone\nFAILED:\nnone\nOPEN:\nnone"
    srv = await mock_server([call("run", command="echo checked"), {"content": "All checked."}, {"content": summary},
                             {"content": "Checked again."}])
    cfg = config(tmp_path, srv.url, context_tokens=8000, max_tokens=1000)
    async with Session.open(cfg) as s:
        await collect(s.send(LONG))
        assert (await s.compact()) is not None
        await collect(s.retry())
    sent = [m for m in srv.requests[-1]["messages"] if m["role"] == "user"]
    assert not any("was replaced by the summary below" in str(m["content"]) for m in sent[-1:]), sent[-1]["content"][:200]


def test_a_second_summary_keeps_the_request_that_the_first_one_kept():
    from langchain_core.messages import AIMessage, HumanMessage

    from vigil.compact import REQUEST, latest_request
    first = HumanMessage("summary one", additional_kwargs={SUMMARY_KEY: True, REQUEST: "please do the two steps"})
    assert latest_request([HumanMessage("older"), first, AIMessage("step")]) == "please do the two steps"
    assert latest_request([first, HumanMessage("newer"), AIMessage("step")]) == "newer"
    assert latest_request([HumanMessage("summary", additional_kwargs={SUMMARY_KEY: True}), AIMessage("x")]) is None


async def test_retry_after_a_run_whose_request_was_compacted_asks_the_engineers_request_again(mock_server, tmp_path):
    srv, cfg = await compacted_run(mock_server, tmp_path, {"content": "again"})
    async with Session.open(cfg) as s:
        await collect(s.send("earlier question"))
        events = await collect(s.send("please do the two steps"))
        assert [e for e in events if e["type"] == "compaction" and "file" in e]
        await collect(s.retry())
    asked = srv.requests[-1]["messages"][-1]["content"]
    assert asked == "please do the two steps", asked[:120]


# ---- /retry after a run that stopped at its step limit


async def test_retry_after_the_step_limit_continues_the_work_instead_of_starting_over(mock_server, tmp_path):
    srv = await mock_server([call("run", command="echo step 1"), call("run", command="echo step 2"), call("run", command="echo step 3"),
                             {"content": "continuing from step 3"}])
    cfg = config(tmp_path, srv.url, run_limit=2, check_ran_code=False)
    async with Session.open(cfg) as s:
        events = await collect(s.send("a long task"))
        assert events[-1] == {"type": "done", "reason": "stopped"}
        await collect(s.retry())                          # /help: "continue a stopped answer"
    sent = [m.get("content") or "" for m in srv.requests[-1]["messages"]]
    assert any("step 1" in str(c) for c in sent), "the work done before the stop was thrown away"


async def test_retry_after_the_step_limit_continues_the_run_and_keeps_its_steps(mock_server, tmp_path):
    srv = await mock_server([call("run", command="echo found > a.txt"), call("run", command="echo 2"),
                             call("run", command="echo 3"), call("run", command="echo 4"), {"content": "answer"}])
    async with Session.open(config(tmp_path, srv.url, run_limit=3, check_ran_code=False)) as s:
        events = await collect(s.send("investigate"))
        assert events[-1] == {"type": "done", "reason": "stopped"}
        await collect(s.retry())
        kinds = [m.type for m in await s.messages()]
    assert kinds.count("tool") >= 2, kinds                      # the steps of the stopped run are still there


# ---- a new request after a stop


async def test_a_tool_call_that_finished_before_a_stop_is_not_reported_to_the_model_as_unfinished(mock_server, tmp_path):
    both = {"tool_calls": [{"id": "a", "name": "write_file", "arguments": json.dumps({"file_path": "/a.txt", "content": "A"})},
                           {"id": "b", "name": "run", "arguments": json.dumps({"command": "touch started; sleep 3"})}]}
    srv = await mock_server([both, {"content": "noted"}])
    cfg = config(tmp_path, srv.url, check_ran_code=False)
    async with Session.open(cfg) as s:

        async def stop_when_running():
            while not (cfg.workspace / "started").exists():
                await asyncio.sleep(0.02)
            s.cancel()                                  # Esc, or vigil killed and continued with -c

        stopper = asyncio.create_task(stop_when_running())
        events = await collect(s.send("write a.txt and run the check"))
        await asyncio.wait_for(stopper, 30)        # bounded: a stop that never comes fails the test
        assert "Updated file /a.txt" in [e.get("text") for e in events if e["type"] == "tool_result"]
        await collect(s.send("what is the state of a.txt?"))
    assert (cfg.workspace / "a.txt").read_text() == "A"
    results = [m["content"] for m in srv.requests[-1]["messages"] if m["role"] == "tool"]
    assert any(r.startswith("Updated file /a.txt") for r in results), results
    assert len(results) == 2 and "did not complete" in results[1], results     # only the stopped call is patched


async def test_results_after_a_stop_follow_the_order_of_the_calls(mock_server, tmp_path):
    both = {"tool_calls": [{"id": "b", "name": "run", "arguments": json.dumps({"command": "touch started; sleep 3"})},
                           {"id": "a", "name": "write_file", "arguments": json.dumps({"file_path": "/a.txt", "content": "A"})}]}
    srv = await mock_server([both, {"content": "noted"}])
    cfg = config(tmp_path, srv.url, check_ran_code=False)
    async with Session.open(cfg) as s:

        async def stop_when_written():
            while not (cfg.workspace / "started").exists() or not (cfg.workspace / "a.txt").exists():
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.2)
            s.cancel()

        stopper = asyncio.create_task(stop_when_written())
        await collect(s.send("run the check and write a.txt"))
        await asyncio.wait_for(stopper, 30)        # bounded: a stop that never comes fails the test
        await collect(s.send("what happened?"))
    sent = srv.requests[-1]["messages"]
    calls = [c["id"] for c in next(m for m in sent if m.get("tool_calls"))["tool_calls"]]
    results = [m for m in sent if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == calls
    assert "did not complete" in results[0]["content"] and results[1]["content"].startswith("Updated file /a.txt"), results


# ---- automatic compaction that fails


async def test_a_failed_automatic_compaction_is_not_tried_again_before_every_step(mock_server, tmp_path):
    steps = [{**call("run", command=f"echo {i}"), "usage": OVER} for i in range(6)]
    script = [steps[0]]
    for step in steps[1:]:
        script += [{"status": 500, "error": "summary failed"}, step]
    script += [{"status": 500, "error": "summary failed"}, {"content": "done"}]
    srv = await mock_server(script)
    async with Session.open(small(tmp_path, srv.url)) as s:
        events = await collect(s.send("go " + "q" * 3000))
    failed = [e for e in events if e["type"] == "compaction" and e.get("error")]
    summaries = [r for r in srv.requests if "tools" not in r]
    assert len(summaries) <= 2 and len(failed) <= 2, (len(summaries), len(failed))


# ---- the step budget across an approval


async def test_an_approval_in_the_middle_of_a_run_does_not_restart_its_step_budget(mock_server, tmp_path):
    script = [call("run", command="echo 1"), call("run", command="echo 2"), call("run_host", command="echo host")]
    srv = await mock_server(script + [call("run", command=f"echo {i}") for i in range(10)] + [{"content": "end"}])
    async with Session.open(config(tmp_path, srv.url, run_limit=5, check_ran_code=False)) as s:
        events = await collect(s.send("go"))
        waiting = next(e for e in events if e["type"] == "approval_request")
        await collect(s.resume({waiting["id"]: {"type": "approve"}}))
    # five model calls, the last one possibly asked twice (once more without tools)
    assert len(srv.requests) <= 6, len(srv.requests)


# ---- the requirement check


async def test_the_requirement_check_does_not_send_a_pasted_text_that_was_set_aside_for_being_too_large(tmp_path):
    from tests.mockserver import MockServer

    class Small(MockServer):                    # a server whose context holds about 150,000 characters
        async def _chat(self, reader, writer, req):
            if len(json.dumps(req)) > 150_000:
                self.requests.append(req)
                return await self._json(writer, 400, {"error": {"message": "request exceeds the context window"}})
            return await super()._chat(reader, writer, req)

    srv = Small([{"content": '["count the failed logins"]'}, {"content": "3000 failed logins"},
                 {"content": '[{"item": 1, "met": true}]'}])
    await srv.start()
    try:
        log = "Dec  7 10:00:00 host sshd[123]: Failed password for root from 10.0.0.1 port 22\n" * 3000
        async with Session.open(config(tmp_path, srv.url, check_requirements=True)) as s:
            events = await collect(s.send("count the failed logins:\n" + log))
    finally:
        await srv.stop()
    assert events[-1] == {"type": "done", "reason": "answer"}, [e for e in events if e["type"] in ("error", "done")]


@pytest.mark.parametrize("failing", ["extract", "grade"])
async def test_a_failed_side_request_of_the_requirement_check_does_not_fail_the_run(mock_server, tmp_path, failing):
    broken = {"status": 500, "error": "side request failed"}
    script = ([broken, {"content": "the answer"}] if failing == "extract"
              else [{"content": '["use json"]'}, {"content": "the answer"}, broken])
    srv = await mock_server(script)
    async with Session.open(config(tmp_path, srv.url, check_requirements=True)) as s:
        events = await collect(s.send("tell me"))
    assert events[-1] == {"type": "done", "reason": "answer"}, [e for e in events if e["type"] in ("error", "done")]
    assert {"type": "answer", "text": "the answer"} in events


async def test_retry_after_a_cancel_during_the_requirement_check_still_gives_the_answer(mock_server, tmp_path):
    srv = await mock_server([{"content": '["use json"]'}, {"content": "answer one"},
                             {"content": '[{"item": 1, "met": true}]', "delay": 20}, {"content": '[{"item": 1, "met": true}]'}])
    async with Session.open(config(tmp_path, srv.url, check_requirements=True)) as s:

        async def stop_while_grading():
            while len(srv.requests) < 3:
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.2)
            s.cancel()

        stopper = asyncio.create_task(stop_while_grading())
        assert (await collect(s.send("first")))[-1] == {"type": "done", "reason": "cancelled"}
        await asyncio.wait_for(stopper, 30)
        events = await collect(s.retry())
    assert events[-1] == {"type": "done", "reason": "answer"}
    assert {"type": "answer", "text": "answer one"} in events, events


# ---- a session resumed with other settings


async def test_a_session_resumed_with_thinking_sent_back_is_not_sent_over_the_context_size(mock_server, tmp_path):
    thought = "Let me weigh the options for this setting. " * 700                  # about 10,000 tokens
    small_usage = {"prompt_tokens": 500, "completion_tokens": 20}
    srv = await mock_server([{"content": f"answer {i}", "reasoning": thought, "usage": dict(small_usage)} for i in range(4)]
                            + [{"content": "REQUEST:\nquestions\nDONE:\nnone\nOPEN:\nnone"}, {"content": "next answer"}])
    old = config(tmp_path, srv.url, context_tokens=30000, max_tokens=2000, send_thinking="off")
    async with Session.open(old) as s:                  # made before thinking was sent back, or with send_thinking = off
        for i in range(4):
            await collect(s.send(f"question {i}"))
        sid = s.id
    new = config(tmp_path, srv.url, context_tokens=30000, max_tokens=2000)
    async with Session.open(new, session_id=sid) as s:
        await collect(s.send("one more question"))
    sent = srv.requests[-1]["messages"]
    size = sum(len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or "")) for m in sent) // 3
    assert size < 30000, f"the request carried about {size} tokens into a 30000-token context"


# ---- the remote tunnel and the checkpoint database, in a real terminal


@pytest.fixture
def launch(tmp_path):
    terminals = []
    (tmp_path / "ws").mkdir(exist_ok=True)

    def start(url, *extra, env_extra=None):
        env = {**os.environ, "VIGIL_STATE_DIR": str(tmp_path / "state"), "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
               "TERM": "xterm-256color", **(env_extra or {})}
        env.pop("NO_COLOR", None)
        term = PtyTerminal([sys.executable, "-m", "vigil", "--workspace", str(tmp_path / "ws"), "--set", f"base_url={url}", *extra],
                           env, str(tmp_path))
        terminals.append(term)
        return term

    yield start
    for term in terminals:
        term.close()


FAKE_SSH = '''#!/usr/bin/env python3
import asyncio, os, sys

async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except Exception:
        pass
    finally:
        w.close()

async def main():
    with open(os.environ["FAKE_SSH_PIDS"], "a") as f:
        f.write(f"{os.getpid()}\\n")
    for spec in [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "-L"]:
        _, here, _, there = spec.split(":")
        async def handle(r, w, there=int(there)):
            r2, w2 = await asyncio.open_connection("127.0.0.1", there)
            await asyncio.gather(pipe(r, w2), pipe(r2, w))
        await asyncio.start_server(handle, "127.0.0.1", int(here))
    await asyncio.Event().wait()

asyncio.run(main())
'''


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                       # a zombie that is not reaped yet counts as gone
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.fixture
def remote(tmp_path, mock_server):
    """A fake `ssh` on PATH that forwards the ports locally; returns (base_url, extra args, env, file of the ssh pids).
    Every fake ssh this test started and that still runs at the end is stopped."""
    pids = tmp_path / "ssh-pids"

    async def make(script):
        srv = await mock_server(script)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        (bin_dir / "ssh").write_text(FAKE_SSH.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
        (bin_dir / "ssh").chmod(0o755)
        args = ["--set", "remote=fakehost", "--set", f"remote_chat_port={srv.url.rsplit(':', 1)[1].split('/')[0]}",
                "--set", f"embed_url=http://127.0.0.1:{free_port()}/v1", "--set", f"remote_embed_port={free_port()}"]
        env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_SSH_PIDS": str(pids)}
        return f"http://127.0.0.1:{free_port()}/v1", args, env, pids

    yield make
    for pid in map(int, pids.read_text().split() if pids.exists() else []):
        if alive(pid):
            os.kill(pid, 9)


async def wait_until(condition, timeout=20.0):
    for _ in range(int(timeout / 0.05)):
        if condition():
            return True
        await asyncio.sleep(0.05)
    return condition()


async def test_compact_reconnects_to_the_model_machine_like_a_request_does(remote, launch):
    url, args, env, pids = await remote([{"content": "All checked."}, {"content": "REQUEST:\naudit\nDONE:\nnone\nOPEN:\nnone"}])
    term = launch(url, *args, "--set", "context_tokens=8000", "--set", "max_tokens=1000", env_extra=env)
    await term.wait_for("0K/8K")
    term.send(LONG.strip() + "\r")
    await term.wait_for("All checked.")
    first = int(pids.read_text().split()[0])
    os.kill(first, 9)                                   # the connection dropped (laptop asleep, network change)
    assert await wait_until(lambda: not alive(first))
    term.send("/compact\r")
    await term.wait_for("summarising")
    assert await wait_until(lambda: "not compacted" in term.text() or "context compacted" in term.text())
    assert "context compacted" in term.text(), term.text()[-400:]


DAMAGED = b"\0" * 100 + b"half of a copied database" * 200


async def test_a_damaged_checkpoint_database_is_named_so_the_engineer_can_move_it_away(mock_server, launch, tmp_path):
    srv = await mock_server([])
    (tmp_path / "state").mkdir(mode=0o700)
    (tmp_path / "state" / "checkpoints.sqlite").write_bytes(DAMAGED)
    term = launch(srv.url)                              # not even a new session starts
    assert await term.wait_exit() != 0
    assert await wait_until(lambda: "checkpoints.sqlite" in term.text()), term.text()[-300:]
    assert "Traceback" not in term.text()


async def test_a_session_that_failed_to_open_can_be_opened_again_in_the_same_program(mock_server, tmp_path):
    srv = await mock_server([{"content": "fine"}])
    cfg = config(tmp_path, srv.url)
    db = tmp_path / "state" / "checkpoints.sqlite"
    db.parent.mkdir(mode=0o700)
    db.write_bytes(DAMAGED)
    with pytest.raises(ValueError, match="checkpoints.sqlite"):
        async with Session.open(cfg, "work"):
            pass
    db.rename(db.with_suffix(".damaged"))               # what the message asks the engineer to do
    async with Session.open(cfg, "work") as s:          # e.g. /resume work in the same vigil
        assert [e["type"] for e in await collect(s.send("hello"))][-1] == "done"


async def test_a_session_that_fails_to_open_stops_its_tunnel_and_lets_go_of_the_lock(mock_server, tmp_path, monkeypatch):
    import vigil.session as session_module
    stopped = []

    class Tunnel:                                       # stands for the ssh port forward that Session.open starts
        def __init__(self, cfg):
            pass

        async def start(self):
            pass

        async def ensure(self):
            pass

        async def stop(self):
            stopped.append(True)

    monkeypatch.setattr(session_module, "Tunnel", Tunnel)
    srv = await mock_server([{"content": "fine"}])
    cfg = config(tmp_path, srv.url)
    (tmp_path / "state").mkdir(mode=0o700, exist_ok=True)
    (tmp_path / "state" / "sessions").write_text("not a folder")   # the step after the tunnel fails with an OSError
    with pytest.raises(OSError):
        async with Session.open(cfg, "work"):
            pass
    assert stopped == [True]
    (tmp_path / "state" / "sessions").unlink()
    db = tmp_path / "state" / "checkpoints.sqlite"
    db.write_bytes(DAMAGED)                             # now the lock is taken and the database fails
    with pytest.raises(ValueError):
        async with Session.open(cfg, "work"):
            pass
    assert stopped == [True, True]
    db.unlink()
    async with Session.open(cfg, "work") as s:          # the lock was let go: the same program opens it again
        assert [e["type"] for e in await collect(s.send("hello"))][-1] == "done"


async def test_a_damaged_checkpoint_database_is_named_in_a_headless_run(mock_server, tmp_path):
    from vigil.headless import run_task
    srv = await mock_server([])
    cfg = config(tmp_path, srv.url)
    (tmp_path / "state").mkdir(mode=0o700, exist_ok=True)
    (tmp_path / "state" / "checkpoints.sqlite").write_bytes(DAMAGED)
    result = await run_task(cfg, "hello")
    assert result["answer"] == "" and "checkpoints.sqlite" in result["error"] and not result["unreachable"], result


async def test_the_tunnel_of_a_killed_vigil_does_not_outlive_the_next_one(remote, launch):
    url, args, env, pids = await remote([{"content": "first answer"}, {"content": "second answer"}])
    term = launch(url, *args, env_extra=env)
    await term.wait_for("0K/131K")
    term.process.kill()                                 # vigil crashed or was killed
    term.process.wait()
    term = launch(url, *args, "-c", env_extra=env)
    await term.wait_for("0K/131K")
    term.send("hello\r")
    await term.wait_for("first answer")
    await input_line(term)              # keys typed while the answer still ends are dropped
    term.send("/quit\r")
    await term.wait_exit()
    assert await wait_until(lambda: not [pid for pid in map(int, pids.read_text().split()) if alive(pid)]), \
        "an ssh tunnel is still running"

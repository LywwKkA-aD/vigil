import time

import pytest

from vigil.index.embed import QUERY_TASK, EmbedError, Embedder
from tests.conftest import DOWN


def test_documents_go_without_a_prefix_in_batches_and_come_back_in_order(embed_server):
    texts = [f"document number {i}" for i in range(7)]
    vectors = Embedder(embed_server.url, "m", batch=3).embed_documents(texts)
    assert [len(r["input"]) for r in embed_server.requests] == [3, 3, 1]
    assert embed_server.inputs == texts and embed_server.requests[0]["model"] == "m"
    from tests.fakeembed import vector
    assert vectors == [vector(t) for t in texts]


def test_a_query_gets_the_instruction_of_the_embedding_model(embed_server):
    Embedder(embed_server.url, "m").embed_query("what does --unshare-all do")
    assert embed_server.inputs == [f"Instruct: {QUERY_TASK}\nQuery:what does --unshare-all do"]
    assert QUERY_TASK.isascii()          # the model wants the instruction in English, whatever the query language


def test_an_input_too_long_for_the_server_is_shortened_and_the_rest_of_its_batch_is_kept(embed_server):
    embed_server.max_chars = 1000
    texts = ["short one", "x " * 1500, "short two"]
    vectors = Embedder(embed_server.url, "m", batch=8).embed_documents(texts)
    assert len(vectors) == 3 and all(len(v) == 64 for v in vectors)
    assert embed_server.inputs[-2:] == [("x " * 1500)[:750], "short two"]         # halved until it fitted


def test_an_unreachable_server_is_one_plain_error_and_quick():
    started = time.monotonic()
    with pytest.raises(EmbedError, match="embedding server is not reachable at http://127.0.0.1:9/v1"):
        Embedder(DOWN, "m").embed_query("x")
    assert time.monotonic() - started < 5


def test_a_server_error_names_the_status(embed_server):
    embed_server.status = 500
    with pytest.raises(EmbedError, match="HTTP 500.*server trouble"):
        Embedder(embed_server.url, "m").embed_documents(["a"])


def test_no_proxy_is_taken_from_the_environment(embed_server, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    assert len(Embedder(embed_server.url, "m").embed_query("x")) == 64

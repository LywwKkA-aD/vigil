import sqlite3

import pytest

from tests.conftest import DOWN
from vigil.index.embed import Embedder
from vigil.index.store import Index, IndexProblem, has_documents, search

ATTACK = """# OS Credential Dumping: LSASS Memory

ID: T1003.001. Adversaries may access the memory of the Local Security Authority Subsystem Service to dump credentials.

## Mitigations

M1040 Behavior Prevention on Endpoint: enable Credential Guard and attack surface reduction rules.
"""
PSS = """---
title: Pod Security Standards
---

## Baseline

The Baseline policy forbids hostPath volumes and privileged containers. It prevents known privilege escalations.

## Restricted

Restricted requires runAsNonRoot and allowPrivilegeEscalation set to false for every container in the pod.
"""
BWRAP = """# bwrap(1)

## OPTIONS

--unshare-all  Unshare every namespace that bubblewrap supports, the user namespace too if possible.

--die-with-parent  Ensure the child process dies when bwrap's parent dies.
"""
VAULT = """# Secret storage

Keep secrets such as a password in a vault, never in the repository; rotate the password storage keys yearly.
"""


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    (root / "attack").mkdir(parents=True)
    (root / "attack" / "T1003.001.md").write_text(ATTACK)
    (root / "pss.md").write_text(PSS)
    (root / "bwrap.1.md").write_text(BWRAP)
    (root / "vault.md").write_text(VAULT)
    (root / ".git").mkdir()
    (root / ".git" / "HEAD.md").write_text("# not a document\n")
    (root / "image.png").write_bytes(b"\x89PNG")
    return root


@pytest.fixture
def index(tmp_path):
    idx = Index(tmp_path / "data" / "index.db")
    yield idx
    idx.close()


def counts(idx):
    db = idx.db
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
    return {t: db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] if t in tables else 0
            for t in ("documents", "chunks", "idents", "vec_chunks")}


def test_a_directory_is_indexed_with_private_files(index, corpus, embed_server, tmp_path):
    index.add_source("sec", corpus)
    report = index.sync("sec")
    assert (report.added, report.changed, report.removed) == (4, 0, 0)
    with Embedder(embed_server.url, "fake") as embedder:
        assert index.embed_pending(embedder) == counts(index)["chunks"]
    (source,) = index.sources()
    assert (source.name, source.documents, source.pending) == ("sec", 4, 0) and source.root == str(corpus)
    assert (tmp_path / "data").stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "data" / "index.db").stat().st_mode & 0o777 == 0o600
    paths = {r[0] for r in index.db.execute("SELECT path FROM documents")}
    assert paths == {"attack/T1003.001.md", "pss.md", "bwrap.1.md", "vault.md"}


def test_documents_go_to_the_embedder_with_their_header_and_without_a_query_prefix(index, corpus, embed_server):
    index.add_source("sec", corpus)
    index.sync("sec")
    with Embedder(embed_server.url, "fake") as embedder:
        index.embed_pending(embedder)
    assert any(t.startswith("Pod Security Standards > Restricted\n\nRestricted requires") for t in embed_server.inputs)
    assert not any(t.startswith("Instruct:") for t in embed_server.inputs)


def test_reindexing_is_incremental_by_file_hash(index, corpus, embed_server):
    index.add_source("sec", corpus)
    index.sync("sec")
    with Embedder(embed_server.url, "fake") as embedder:
        index.embed_pending(embedder)
        assert index.sync("sec").unchanged == 4
        (corpus / "bwrap.1.md").touch()                               # same content, new time: not re-read as changed
        assert index.sync("sec").unchanged == 4
        before = len(embed_server.inputs)
        (corpus / "vault.md").write_text(VAULT + "\nAlso use hardware keys.\n")
        (corpus / "pss.md").unlink()
        report = index.sync("sec")
        assert (report.changed, report.removed, report.unchanged) == (1, 1, 2)
        index.embed_pending(embedder)
    assert len(embed_server.inputs) - before == 1                      # only the changed chunk was embedded again
    c = counts(index)
    assert c["documents"] == 3 and c["chunks"] == c["vec_chunks"]
    assert index.db.execute("SELECT count(*) FROM idents WHERE token = 'runasnonroot'").fetchone()[0] == 0
    assert all(h.path != "pss.md" for h in search(index, "privileged containers hostPath", 5, None).hits)


def test_an_unchanged_chunk_in_a_changed_file_keeps_its_vector(index, corpus, embed_server):
    index.add_source("sec", corpus)
    index.sync("sec")
    with Embedder(embed_server.url, "fake") as embedder:
        index.embed_pending(embedder)
        before = len(embed_server.inputs)
        (corpus / "pss.md").write_text(PSS.replace("for every container in the pod", "for all containers"))
        index.sync("sec")
        index.embed_pending(embedder)
    assert len(embed_server.inputs) - before == 1                      # Baseline is the same text; only Restricted changed


def test_removing_a_source_removes_everything_of_it(index, corpus, embed_server):
    index.add_source("sec", corpus)
    index.sync("sec")
    with Embedder(embed_server.url, "fake") as embedder:
        index.embed_pending(embedder)
    assert index.remove_source("sec") == 4
    assert counts(index) == {"documents": 0, "chunks": 0, "idents": 0, "vec_chunks": 0} and index.sources() == []
    assert index.db.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'hostpath'").fetchone()[0] == 0
    with pytest.raises(IndexProblem, match="no document set named 'sec'"):
        index.remove_source("sec")


def test_one_name_cannot_mean_two_directories(index, corpus, tmp_path):
    index.add_source("sec", corpus)
    index.add_source("sec", corpus)                                    # the same again is fine
    with pytest.raises(IndexProblem, match="'sec' is already .* use another --name"):
        index.add_source("sec", tmp_path)


def test_a_broken_file_is_skipped_with_a_reason_and_the_rest_is_indexed(index, corpus, monkeypatch):
    (corpus / "broken.pdf").write_bytes(b"%PDF-1.4 not really")
    index.add_source("sec", corpus)
    report = index.sync("sec")
    assert report.added == 4 and [p for p, _ in report.skipped] == ["broken.pdf"]


@pytest.fixture
def ready(index, corpus, embed_server):
    index.add_source("sec", corpus)
    index.sync("sec")
    embedder = Embedder(embed_server.url, "fake")
    index.embed_pending(embedder)
    yield index, embedder
    embedder.close()


def test_identifier_search_finds_the_exact_technique_first(ready):
    index, embedder = ready
    result = search(index, "T1003.001", 5, embedder)
    assert result.hits[0].path == "attack/T1003.001.md" and "ident" in result.hits[0].channels
    assert search(index, "what does --unshare-all do", 5, embedder).hits[0].path == "bwrap.1.md"
    assert search(index, "hostpath", 3, None, mode="ident").hits[0].path == "pss.md"      # lower case still matches


def test_keyword_search_finds_words(ready):
    index, _ = ready
    hits = search(index, "Which policy forbids privileged containers?", 5, None, mode="keyword").hits
    assert hits[0].path == "pss.md" and hits[0].section == "Baseline"
    assert hits[0].header == "Pod Security Standards > Baseline" and hits[0].start_line == 7


def test_vector_search_answers_a_russian_question(ready):
    index, embedder = ready
    hits = search(index, "хранение пароля и секретов", 3, embedder, mode="vector").hits
    assert hits[0].path == "vault.md"
    assert search(index, "хранение пароля и секретов", 3, embedder).hits[0].path == "vault.md"


def test_hybrid_fuses_the_channels_and_respects_k(ready):
    index, embedder = ready
    result = search(index, "T1003.001 credential dumping", 2, embedder)
    assert len(result.hits) == 2 and result.notes == []
    assert set(result.hits[0].channels) == {"vector", "keyword", "ident"}


def test_without_the_embedding_server_search_falls_back_and_says_so(ready):
    index, _ = ready
    with Embedder(DOWN, "fake") as down:
        result = search(index, "T1003.001", 5, down)
    assert result.hits[0].path == "attack/T1003.001.md"
    assert result.notes == [f"the embedding server is not reachable at {DOWN}; check that it is running. "
                            "These passages come from keyword and identifier search only."]


def test_chunks_indexed_while_the_embedding_server_is_down_wait_for_vectors(index, corpus, embed_server):
    index.add_source("sec", corpus)
    index.sync("sec")
    from vigil.index.embed import EmbedError
    with Embedder(DOWN, "fake") as down, pytest.raises(EmbedError):
        index.embed_pending(down)
    assert index.sources()[0].pending == counts(index)["chunks"] > 0
    assert search(index, "hostPath", 3, None).hits                     # keyword and identifier search work meanwhile
    with Embedder(embed_server.url, "fake") as embedder:
        index.embed_pending(embedder)
    assert index.sources()[0].pending == 0


def test_vectors_of_another_model_are_not_mixed(ready, embed_server):
    index, embedder = ready
    with Embedder(embed_server.url, "other-model") as other:
        result = search(index, "credential dumping", 3, other)
        assert any("vigil docs reindex" in n for n in result.notes)
        assert all("vector" not in h.channels for h in result.hits)
        before = len(embed_server.inputs)
        index.embed_pending(other)                                     # what `vigil docs reindex` does
    assert len(embed_server.inputs) - before == counts(index)["chunks"]
    assert index.model == "other-model"


def test_a_missing_index_is_empty_and_is_not_created(tmp_path):
    path = tmp_path / "none" / "index.db"
    result = search(Index.open_existing(path), "anything", 5, None)
    assert result.hits == [] and result.empty and not path.exists()


def test_has_documents_is_false_for_a_missing_an_empty_or_a_damaged_index_and_creates_nothing(tmp_path):
    missing = tmp_path / "none" / "index.db"
    assert has_documents(missing) is False and not missing.parent.exists()
    Index(tmp_path / "empty" / "index.db").close()
    assert has_documents(tmp_path / "empty" / "index.db") is False
    (tmp_path / "damaged.db").write_bytes(b"this is not a database" * 100)
    assert has_documents(tmp_path / "damaged.db") is False
    assert sorted(p.name for p in (tmp_path / "empty").iterdir()) == ["index.db"]


def test_has_documents_is_true_once_a_document_is_indexed_and_leaves_no_files_behind(index, corpus):
    index.add_source("c", corpus)
    index.sync("c")
    index.close()
    before = sorted(p.name for p in index.path.parent.iterdir())
    assert has_documents(index.path) is True
    assert sorted(p.name for p in index.path.parent.iterdir()) == before


def test_has_documents_sees_what_an_open_writer_has_committed(index, corpus):
    index.add_source("c", corpus)
    index.sync("c")                                   # still open: the chunks may sit in the write-ahead log only
    assert has_documents(index.path) is True


def test_a_damaged_index_file_is_a_plain_problem(tmp_path):
    path = tmp_path / "index.db"
    path.write_bytes(b"this is not a database" * 100)
    with pytest.raises(IndexProblem, match="cannot be read"):
        Index(path)


def test_a_new_chunker_or_identifier_version_reprocesses_files_and_keeps_vectors(index, corpus, embed_server, monkeypatch):
    import vigil.index.store as store
    index.add_source("sec", corpus)
    index.sync("sec")
    with Embedder(embed_server.url, "fake") as embedder:
        index.embed_pending(embedder)
        before = len(embed_server.inputs)
        monkeypatch.setattr(store, "CONTENT_VERSION", store.CONTENT_VERSION + 1)
        assert index.sync("sec").changed == 4
        index.embed_pending(embedder)
    assert len(embed_server.inputs) == before                          # same chunk texts: vectors reused


def test_space_of_removed_documents_is_given_back(index, corpus, embed_server):
    (corpus / "big.md").write_text("# Big\n\n" + "\n\n".join(f"paragraph {i} " + "x" * 2000 for i in range(300)))
    index.add_source("sec", corpus)
    index.sync("sec")
    with Embedder(embed_server.url, "fake") as embedder:
        index.embed_pending(embedder)
    index.remove_source("sec")
    assert index.db.execute("PRAGMA freelist_count").fetchone()[0] < 10


def test_identifier_ties_are_broken_by_the_other_words_of_the_query(index, tmp_path):
    root = tmp_path / "ties"
    root.mkdir()
    for i in range(5):
        (root / f"other{i}.md").write_text(f"# Other {i}\n\nSet runAsNonRoot here for unrelated reason number {i}.\n")
    (root / "target.md").write_text("# Target\n\nThe restricted profile requires runAsNonRoot for every container.\n")
    index.add_source("ties", root)
    index.sync("ties")
    assert index.hits(index.identifiers("runAsNonRoot restricted profile")[:1])
    first = index.hits(index.identifiers("runAsNonRoot restricted profile")[:1])
    assert [h.path for h in first.values()] == ["target.md"]


def test_identifiers_found_almost_everywhere_are_left_to_keyword_search(index, corpus, monkeypatch):
    import vigil.index.store as store
    index.add_source("sec", corpus)
    index.sync("sec")
    assert index.identifiers("hostPath")
    monkeypatch.setattr(store, "MAX_IDENT_CHUNKS", 0)
    assert index.identifiers("hostPath") == []


def test_keyword_weight_follows_the_share_of_latin_words():
    from vigil.index.store import fuse, latin_share
    assert latin_share("How to encrypt secrets in etcd") == 1.0
    assert latin_share("Как зашифровать секреты Kubernetes в etcd?") == pytest.approx(2 / 6)
    assert latin_share("Что делает --unshare-all") == pytest.approx(2 / 4)
    fused = fuse({"vector": [1, 2], "keyword": [2, 1]}, weights={"keyword": 0.2})
    assert [chunk_id for chunk_id, _, _ in fused] == [1, 2]

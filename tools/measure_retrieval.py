"""Measure retrieval on a set of question -> passage pairs.

    uv run python tools/measure_retrieval.py --questions tools/retrieval_questions.json [--json OUT] [--set key=value]

Reads the index and the embedding server from vigil's settings (VIGIL_DATA_DIR, embed_url, embed_model). Each question
has one or more gold passages written as "source/path" or "source/path#text in the section header". For every search
mode (vector only, keyword only, identifiers only, keyword + identifiers, hybrid) it runs the question with k = 10 and
reports recall@5 (a gold passage among the first five), hit@1, MRR@10, and identifier hit@1 (hit@1 over the questions
of kind "ident"). Nothing but the embedding server is contacted.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from vigil.config import Config, default_config_path, parse_overrides
from vigil.index.embed import Embedder
from vigil.index.lookup import index_path
from vigil.index.store import Index, Hit, search

MODES = ["vector", "keyword", "ident", "lexical", "hybrid"]
LABELS = {"vector": "vector only", "keyword": "keyword only (BM25)", "ident": "identifiers only",
          "lexical": "keyword + identifiers (fallback)", "hybrid": "hybrid (RRF k=60)"}


def matches(hit: Hit, gold: str) -> bool:
    doc, _, section = gold.partition("#")
    return f"{hit.source}/{hit.path}" == doc and (not section or section.lower() in hit.header.lower())


def first_rank(hits: list[Hit], golds: list[str]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if any(matches(hit, g) for g in golds):
            return rank
    return None


def summarise(rows: list[dict], mode: str) -> dict:
    ranks = [r["ranks"][mode] for r in rows]
    n = len(ranks) or 1
    return {"n": len(ranks), "recall@5": sum(1 for x in ranks if x and x <= 5) / n,
            "hit@1": sum(1 for x in ranks if x == 1) / n, "mrr@10": sum(1 / x for x in ranks if x) / n}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--json", type=Path, help="write every question's ranks here")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = Config.load(default_config_path(), **parse_overrides(args.overrides))
    questions = json.loads(args.questions.read_text())
    index = Index.open_existing(index_path(cfg))
    if index is None:
        print(f"no index at {index_path(cfg)}", file=sys.stderr)
        return 1
    known = {f"{s}/{p}" for s, p in index.db.execute("SELECT source, path FROM documents")}
    missing = [(q["id"], g) for q in questions for g in q["gold"] if g.partition("#")[0] not in known]
    for qid, gold in missing:
        print(f"warning: question {qid}: gold document {gold} is not in the index", file=sys.stderr)
    rows = []
    timing = {m: 0.0 for m in MODES}
    with Embedder(cfg.embed_url, cfg.embed_model, timeout=30) as embedder:
        for q in questions:
            row = {"id": q["id"], "q": q["q"], "lang": q["lang"], "kind": q["kind"], "ranks": {}, "top": {}}
            for mode in MODES:
                started = time.monotonic()
                result = search(index, q["q"], 10, embedder, mode=mode)
                timing[mode] += time.monotonic() - started
                if result.notes:
                    print(f"note ({mode}, question {q['id']}): {result.notes[0]}", file=sys.stderr)
                row["ranks"][mode] = first_rank(result.hits, q["gold"])
                row["top"][mode] = [f"{h.source}/{h.path}#{h.section}" for h in result.hits[:3]]
            rows.append(row)
    index.close()
    groups = {"all": rows,
              "English, identifiers": [r for r in rows if r["lang"] == "en" and r["kind"] == "ident"],
              "English, concepts": [r for r in rows if r["lang"] == "en" and r["kind"] == "concept"],
              "Russian, identifiers": [r for r in rows if r["lang"] == "ru" and r["kind"] == "ident"],
              "Russian, concepts": [r for r in rows if r["lang"] == "ru" and r["kind"] == "concept"]}
    ident_rows = [r for r in rows if r["kind"] == "ident"]
    print(f"{len(rows)} questions ({len(ident_rows)} with identifiers, {sum(r['lang'] == 'ru' for r in rows)} in Russian)\n")
    print("| Mode | recall@5 | hit@1 | MRR@10 | identifier hit@1 | ms per query |")
    print("|---|---:|---:|---:|---:|---:|")
    for mode in MODES:
        s, i = summarise(rows, mode), summarise(ident_rows, mode)
        print(f"| {LABELS[mode]} | {s['recall@5']:.2f} | {s['hit@1']:.2f} | {s['mrr@10']:.2f} | {i['hit@1']:.2f} | "
              f"{1000 * timing[mode] / max(len(rows), 1):.0f} |")
    print("\nrecall@5 by group:\n")
    print("| Group | n | " + " | ".join(LABELS[m] for m in MODES) + " |")
    print("|---|---:|" + "---:|" * len(MODES))
    for name, members in groups.items():
        if members:
            print(f"| {name} | {len(members)} | " + " | ".join(f"{summarise(members, m)['recall@5']:.2f}" for m in MODES) + " |")
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

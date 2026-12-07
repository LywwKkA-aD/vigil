# Retrieval measurement

Date: 2026-12-07. Design section 5.8 requires the index to be measured before it is trusted: about 100 question to
passage pairs, recall@5 and identifier hit@1 for vector-only, keyword-only and hybrid search.

**Result.** Hybrid search finds a correct passage among the first five for **0.91** of 120 questions (vectors alone
0.83, keywords alone 0.77). Its identifier hit@1 is **0.86**. Neither figure is poor, so no reranker was added. The
weak spot is Russian questions without identifiers: hybrid gets 0.78 there, against 0.83 for vectors alone.

The ranking rules were changed once after a first run on this same question set (see "Two runs" below). The final
figures are therefore somewhat optimistic. A fresh set would give an unbiased number.

## Setup

- **Corpus:** `tools/fetch_corpus.py`, 122.6 MB of Markdown in 11,945 files. Sources and licences are in the corpus
  manifest.

  | Source | Files | Size | Chunks |
  |---|---:|---:|---:|
  | Kubernetes security docs (`kubernetes/website`) | 688 | 2.6 MB | 2,498 |
  | MITRE ATT&CK Enterprise 20.1 (STIX to one file per technique and mitigation, with detection strategies) | 750 | 3.9 MB | 3,797 |
  | OWASP Cheat Sheet Series | 143 | 2.7 MB | 3,121 |
  | CWE 5.0 (XML to one file per weakness) | 956 | 2.4 MB | 4,678 |
  | Man pages installed on the PC, sections 1, 5, 8 | 3,765 | 44.2 MB | 80,758 |
  | AWS security guides (IAM, Identity Center, Organizations, CloudTrail, GuardDuty, Security Hub, Detective, KMS, VPC, Network Firewall, Well-Architected security pillar, SRA, EKS security) | 3,130 | 29.4 MB | 20,365 |
  | Azure and Entra security docs (Defender for Cloud, Sentinel, AKS security, Key Vault, Managed HSM, MCSB and baselines, WAF security, RBAC, Policy, Firewall, DDoS, Private Link, WAF, Bastion, flow logs, security fundamentals, Entra Conditional Access, authentication, roles, PIM, managed identities, ID Protection, monitoring) | 2,513 | 37.3 MB | 34,453 |

- **Index:** 149,670 chunks and 479,755 identifier entries in one SQLite file of 916 MB. Most of the file is the
  vectors: 1,024 float32 values each.
- **Embeddings:** Qwen3-Embedding-0.6B Q8_0 on llama-server (`-c 2048 -np 1`), 127.0.0.1:8092. Chunks went in at
  about 95 per second (62,884 chunks in 11 minutes).
- **Search settings:** 50 candidates per channel. Chunks are at most 2,800 characters, about 800 tokens; a code block
  may reach 5,600. Queries use the instruction `Instruct: Given a question about security, Linux, Kubernetes,
  networking or cloud operations, retrieve documentation passages that answer it\nQuery:`. Documents get no prefix.

## Method

- **Questions:** `tools/retrieval_questions.json` holds 120 questions:
  - 96 in English and 24 in Russian;
  - 56 contain or ask about an exact identifier (`T1003.001`, `CWE-79`, `--unshare-all`, `hostPath`, `iam:PassRole`,
    `SEC01-BP01`, `DP-3` and so on); 64 are conceptual.
  - By source: ATT&CK 26, Kubernetes 22, man pages 18, AWS 17, OWASP 14, Azure 14, CWE 9.
- **Gold passages:** I wrote the questions and their gold passages from the corpus file list and the documents'
  headings, before any search was run.
  - A gold passage is a document (`source/path`), or a document plus a section (`source/path#heading text`); 15
    questions use the section form.
  - A question can have several gold passages when several documents answer it equally well.
  - Gold passages were not changed after seeing results, with one exception: `T1070.002` was replaced by `T1070.006`
    before the first run, because ATT&CK 20 no longer has `T1070.002`.
- **Runs:** `uv run python tools/measure_retrieval.py --questions tools/retrieval_questions.json`. Each question is
  searched in five modes with k = 10:
  - vector only;
  - keyword only (FTS5 BM25, header weighted 2);
  - identifiers only;
  - keyword + identifiers, which is what `lookup` falls back to when the embedding server is down;
  - hybrid, which fuses all three by reciprocal rank with k = 60.
- **Metrics:**
  - recall@5: a gold passage is among the first five;
  - hit@1: a gold passage is first;
  - MRR@10;
  - identifier hit@1: hit@1 over the 56 identifier questions.

## Two runs

**First run: plain RRF, every channel weighted 1.** The corpus already had three fixes, made after an earlier run
showed them:
- AWS's one-page copies of whole guides (`full.md`) are left out;
- each man-page option is its own section;
- cloud control identifiers (`SEC01-BP01`, `DP-3`, `IAM.6`, GuardDuty finding types) are recognised.

| Mode | recall@5 | hit@1 | MRR@10 | identifier hit@1 |
|---|---:|---:|---:|---:|
| vector only | 0.83 | 0.62 | 0.71 | 0.59 |
| keyword only | 0.77 | 0.62 | 0.68 | 0.82 |
| identifiers only | 0.34 | 0.31 | 0.33 | 0.64 |
| keyword + identifiers | 0.77 | 0.55 | 0.64 | 0.71 |
| hybrid | 0.87 | 0.70 | 0.77 | 0.79 |

Two defects showed up in that run:
- **Ties in the identifier channel.** Chunks that contain the same identifier got the same score and came back in
  storage order, which is arbitrary. Adding this channel to keywords lowered identifier hit@1 from 0.82 to 0.71.
- **Russian questions.** Keyword search can only match their few Latin words, but it still had full weight in the
  fusion. Hybrid fell below vectors alone (0.72 against 0.83 on Russian concepts).

**Second run, the current code:**
- within the identifier channel, ties are broken by the BM25 rank of the whole query;
- identifiers found in more than 500 chunks (for example `CloudTrail`) are left to keyword search;
- the keyword channel's weight in the fusion is the share of ASCII words in the query (1 for English).

| Mode | recall@5 | hit@1 | MRR@10 | identifier hit@1 | ms per query |
|---|---:|---:|---:|---:|---:|
| vector only | 0.83 | 0.62 | 0.71 | 0.59 | 170 |
| keyword only (BM25) | 0.77 | 0.62 | 0.68 | 0.82 | 10 |
| identifiers only | 0.41 | 0.38 | 0.39 | 0.79 | 8 |
| keyword + identifiers (fallback) | 0.78 | 0.62 | 0.68 | 0.84 | 18 |
| **hybrid (RRF k=60)** | **0.91** | **0.74** | **0.81** | **0.86** | 188 |

recall@5 by group, second run:

| Group | n | vector | keyword | identifiers | keyword + identifiers | hybrid |
|---|---:|---:|---:|---:|---:|---:|
| English, identifiers | 50 | 0.74 | 0.94 | 0.86 | 0.96 | 0.94 |
| English, concepts | 46 | 0.96 | 0.83 | 0.02 | 0.83 | 0.93 |
| Russian, identifiers | 6 | 0.67 | 0.83 | 0.83 | 0.83 | 0.83 |
| Russian, concepts | 18 | 0.83 | 0.11 | 0.00 | 0.11 | 0.78 |

Query times are on the PC, with the embedding server local. The vector search is a full scan over 149,670 vectors.

## Reading

- **Each channel covers a different gap.** Vectors are best on paraphrased and Russian questions (0.96 and 0.83) and
  weak on bare identifiers (0.74). Keywords and identifiers are best on identifiers (0.94 to 0.96) and useless on
  Russian (0.11). Hybrid is within a few points of the best channel in every group and better than any single channel
  overall.
- **The fallback works for what it is for.** Without the embedding server, `lookup` still answers identifier
  questions about as well as hybrid (0.96 recall@5, 0.84 identifier hit@1). For conceptual questions it drops to 0.83
  in English and 0.11 in Russian, and the tool result says so.
- **Reranker: not needed by the design's rule.** Hybrid recall@5 is 0.91, so the design's condition for a reranker
  ("only if hybrid recall@5 is poor") is not met. Hit@1 is 0.74: a reranker would mainly move the right passage from
  rank 2-5 to rank 1. With `lookup` returning five passages, that matters less.
- **Russian concept questions are the weakest group** (0.78 hybrid against 0.83 for vectors alone). In real use the
  chat model writes the `lookup` query itself, and the tool description asks for English queries, so raw Russian
  queries should be rare. That is an assumption; it has not been measured with the live chat model.

## Remaining misses (hybrid, not in the first five)

| # | Question | What came first | Why |
|---|---|---|---|
| 32 | `find -perm -4000 setuid files` | ATT&CK T1548.001 | Keywords find `find(1)` at rank 2, but vectors prefer the ATT&CK setuid technique, and single-dash flags are not identifiers |
| 40 | `runAsNonRoot` | Kubernetes application security checklist | A bare identifier found in dozens of Kubernetes chunks; the gold passage is at rank 6 |
| 77 | Как зашифровать секреты Kubernetes в etcd? | Secrets good practices, "Configure encryption at rest" | The passage that came first also answers the question; the gold passage is narrower |
| 80 | Перебор одного распространённого пароля … | ATT&CK T1201 Password Policy Discovery | Cross-language paraphrase; the gold passage is at rank 7 |
| 93 | Example SCPs that deny actions in member accounts | Identity Center "Limiting access" | The SCP examples page is mostly links |
| 98 | IAM roles for service accounts on EKS | EKS "Create and associate IAM Role" | The page that came first is also about IRSA; the gold overview is at rank 9 |
| 100 | Suricata-compatible stateful rule groups | Network Firewall "stateful rule group options" | Neighbouring page; the gold passage is at rank 6 |
| 113 | MCSB DP-3 … | MCSB v2 control mapping, "DP-3: Encrypt sensitive data in transit" | The first passage defines DP-3 too; `DP-3` appears in more than 500 chunks, so the identifier channel ignores it |
| 117 | Как заблокировать устаревшую аутентификацию в Entra ID? | Entra "security planning" | Missed by every channel in Russian |
| 118 | Как работает разрешение iam:PassRole? | EKS "not authorized to perform iam:PassRole" | Keywords and identifiers find the gold passage at rank 1, but the vector channel outvotes them; every AWS guide repeats this troubleshooting text |
| 120 | Как выдать роль … через PIM? | Entra "PIM for app roles" | A neighbouring PIM page; the gold passage is at rank 8 |

Three of these (77, 98, 113) put a passage first that answers the question as well as the gold passage. Counting
those as hits gives a hybrid recall@5 of 0.93.

## Limits of this measurement

- **One author.** I wrote both the question set and the ranking rules, and the rules were adjusted after seeing the
  misses of the first run. A set written by someone else, or questions taken from real sessions, would be a fairer
  test.
- **Lenient gold passages.** Most gold passages are whole documents, so a hit on any chunk of the right document
  counts. That flatters long documents such as man pages and cheat sheets.
- **Small Russian sample.** There are 24 Russian questions, 6 of them with identifiers. Their group figures move by
  0.04 to 0.17 per question.
- **No embedding size comparison.** 512 dimensions and int8 vectors were not compared with 1,024 float32. They would
  cut the index from 916 MB to about 450-600 MB (the vectors take about 610 MB of it) and shorten the vector scan;
  whether recall suffers is unmeasured.

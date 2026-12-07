"""Download the first document corpus for vigil's index and write a manifest.

    uv run python tools/fetch_corpus.py --dest DIR [--only k8s attack ...] [--delay 0.25]

Sources (see SOURCES): Kubernetes security documentation, MITRE ATT&CK Enterprise (STIX turned into one Markdown file per
technique and mitigation), the OWASP Cheat Sheet Series, the CWE list (XML turned into one Markdown file per weakness),
the man pages installed on this machine (sections 1, 5, 8), and security documentation of AWS and Microsoft Azure.

Git repositories are fetched as shallow, sparse, blob-less clones. AWS and Microsoft Learn keep their current security
guides only on their sites: the pages come from each guide's own index (`llms.txt` for AWS, `toc.json` for Learn) as
Markdown, one request at a time with a pause between them; existing files are kept, so a second run resumes. Large
files are parsed as streams. Every source writes DEST/<name>/ and its entry in DEST/manifest.json (URL, licence, date,
size, what was left out). Work files go to DEST/.work/ and are removed afterwards. Requests carry a generic user agent
and nothing else about the machine or its user.
"""
import argparse
import concurrent.futures
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

USER_AGENT = "Mozilla/5.0 (compatible; doc-corpus-fetch/1.0)"
GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_NOSYSTEM": "1"}


# ---------------------------------------------------------------- helpers


def today() -> str:
    return datetime.date.today().isoformat()


def tree_size(path: Path) -> tuple[int, int]:
    files = size = 0
    for p in path.rglob("*"):
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(path).parts):
            files += 1
            size += p.stat().st_size
    return files, size


def write(path: Path, text: str) -> None:
    """Write through a temporary name, so a stopped run never leaves a half file that a resumed run would keep."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    os.replace(part, path)


class Http:
    def __init__(self, delay: float, workers: int = 1):
        self.delay = delay
        self.workers = workers
        self.client = httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True)
        self._next = 0.0
        self._lock = threading.Lock()

    def _pace(self) -> None:
        """Requests start at least `delay` seconds apart, however many workers there are."""
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.delay
        if start > now:
            time.sleep(start - now)

    def map(self, fn, items):
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(fn, items))

    def get(self, url: str, accept: str | None = None) -> httpx.Response | None:
        """GET with a pause between requests and a few retries; None when the page does not exist."""
        for attempt in range(4):
            self._pace()
            try:
                reply = self.client.get(url, headers={"Accept": accept} if accept else None)
            except httpx.TransportError:
                time.sleep(2 ** attempt)
                continue
            if reply.status_code == 200:
                return reply
            if reply.status_code in (404, 410):
                return None
            if reply.status_code in (429, 500, 502, 503, 504):
                time.sleep(float(reply.headers.get("Retry-After", 0) or 0) or 2 ** (attempt + 1))
                continue
            return None
        return None

    def download(self, url: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.client.stream("GET", url) as reply:
            reply.raise_for_status()
            with open(target, "wb") as out:
                for block in reply.iter_bytes(1 << 20):
                    out.write(block)


def sparse_clone(url: str, work: Path, paths: list[str]) -> tuple[Path, str]:
    """Shallow, blob-less, sparse clone of the given directories; returns the checkout and its commit."""
    if work.exists():
        shutil.rmtree(work)
    env = {**os.environ, **GIT_ENV}
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--filter=blob:none", "--sparse", url, str(work)],
                   check=True, env=env)
    subprocess.run(["git", "-C", str(work), "sparse-checkout", "set", *paths], check=True, env=env)
    commit = subprocess.run(["git", "-C", str(work), "rev-parse", "HEAD"], check=True, env=env, capture_output=True,
                            text=True).stdout.strip()
    return work, commit


# ---------------------------------------------------------------- Kubernetes

K8S_REPO = "https://github.com/kubernetes/website"
K8S_PATHS = ["concepts/security", "concepts/policy", "concepts/configuration", "concepts/services-networking",
             "reference/access-authn-authz", "tasks/configure-pod-container", "tasks/administer-cluster",
             "tutorials/security", "setup/best-practices", "tasks/debug/debug-cluster",
             "reference/command-line-tools-reference"]


def fetch_k8s(dest: Path, work: Path, http: Http) -> dict:
    checkout, commit = sparse_clone(K8S_REPO, work / "k8s", [f"content/en/docs/{p}" for p in K8S_PATHS])
    docs = checkout / "content/en/docs"
    for sub in K8S_PATHS:
        for md in sorted((docs / sub).rglob("*.md")):
            target = dest / md.relative_to(docs)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(md, target)
    return {"source": K8S_REPO, "revision": commit, "licence": "CC BY 4.0",
            "paths": [f"content/en/docs/{p}" for p in K8S_PATHS],
            "left_out": "the rest of the English documentation (workloads, storage, the generated API reference, "
                        "tutorials other than security) and all translations"}


# ---------------------------------------------------------------- MITRE ATT&CK

ATTACK_URL = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"
_CITATION = re.compile(r"\s*\(Citation:[^)]*\)")


def stream_stix_objects(stream, chunk_size: int = 1 << 20):
    """Yield the objects of a STIX bundle one by one without loading the whole file."""
    decoder = json.JSONDecoder()
    buf = ""
    started = False
    while True:
        block = stream.read(chunk_size)
        buf += block.decode("utf-8") if isinstance(block, bytes) else block
        if not started:
            m = re.search(r'"objects"\s*:\s*\[', buf)
            if m:
                buf, started = buf[m.end():], True
        if started:
            while True:
                stripped = buf.lstrip(" \t\r\n,")
                if stripped.startswith("]"):
                    return
                try:
                    obj, end = decoder.raw_decode(stripped)
                except json.JSONDecodeError:
                    buf = stripped
                    break
                yield obj
                buf = stripped[end:]
        if not block:
            return


def _external_id(obj: dict) -> tuple[str | None, str | None]:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack":
            return ref.get("external_id"), ref.get("url")
    return None, None


def _clean_stix(text: str | None) -> str:
    return _CITATION.sub("", text or "").strip()


def convert_attack(stream, dest: Path) -> dict:
    techniques: dict[str, dict] = {}
    mitigations: dict[str, dict] = {}
    names: dict[str, str] = {}
    mitigates: list[tuple[str, str, str]] = []
    uses: list[tuple[str, str, str]] = []
    strategies: dict[str, dict] = {}
    analytics: dict[str, str] = {}
    detects: list[tuple[str, str]] = []
    for obj in stream_stix_objects(stream):
        kind = obj.get("type")
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        if kind == "attack-pattern":
            ext, url = _external_id(obj)
            if ext:
                techniques[obj["id"]] = {"ext": ext, "url": url, "name": obj.get("name", ""),
                                         "description": _clean_stix(obj.get("description")),
                                         "detection": _clean_stix(obj.get("x_mitre_detection")),
                                         "tactics": [p.get("phase_name") for p in obj.get("kill_chain_phases", [])],
                                         "platforms": obj.get("x_mitre_platforms", []),
                                         "sub": bool(obj.get("x_mitre_is_subtechnique"))}
        elif kind == "course-of-action":
            ext, url = _external_id(obj)
            mitigations[obj["id"]] = {"ext": ext or "", "url": url, "name": obj.get("name", ""),
                                      "description": _clean_stix(obj.get("description"))}
        elif kind in ("intrusion-set", "malware", "tool", "campaign"):
            names[obj["id"]] = obj.get("name", "")
        elif kind == "x-mitre-detection-strategy":
            ext, _ = _external_id(obj)
            strategies[obj["id"]] = {"ext": ext or "", "name": obj.get("name", ""),
                                     "analytics": obj.get("x_mitre_analytic_refs", [])}
        elif kind == "x-mitre-analytic":
            ext, _ = _external_id(obj)
            sources = "; ".join(f"{r.get('name', '')} ({r.get('channel', '')})" if r.get("channel") else r.get("name", "")
                                for r in obj.get("x_mitre_log_source_references", []))
            analytics[obj["id"]] = (f"- {ext or obj.get('name', '')} ({', '.join(obj.get('x_mitre_platforms', [])) or 'any'}): "
                                    f"{_clean_stix(obj.get('description'))}" + (f" Log sources: {sources}." if sources else ""))
        elif kind == "relationship":
            rel = obj.get("relationship_type")
            if rel == "mitigates":
                mitigates.append((obj["source_ref"], obj["target_ref"], _clean_stix(obj.get("description"))))
            elif rel == "detects":
                detects.append((obj["source_ref"], obj["target_ref"]))
            elif rel == "uses" and str(obj.get("target_ref", "")).startswith("attack-pattern--"):
                uses.append((obj["source_ref"], obj["target_ref"], _clean_stix(obj.get("description"))))
    by_ext = {t["ext"]: t for t in techniques.values()}

    def full_name(t: dict) -> str:
        parent = by_ext.get(t["ext"].split(".")[0]) if t["sub"] else None
        return f"{parent['name']}: {t['name']}" if parent else t["name"]

    mit_of: dict[str, list[str]] = {}
    tech_of: dict[str, list[str]] = {}
    for source, target, text in mitigates:
        if source in mitigations and target in techniques:
            m, t = mitigations[source], techniques[target]
            mit_of.setdefault(target, []).append(f"- {m['ext']} {m['name']}: {text or m['description']}")
            tech_of.setdefault(source, []).append(f"- {t['ext']} {full_name(t)}: {text}" if text else f"- {t['ext']} {full_name(t)}")
    detection_of: dict[str, list[str]] = {}
    for source, target in detects:
        strategy = strategies.get(source)
        if strategy and target in techniques:
            block = [f"### {strategy['ext']} {strategy['name']}", ""]
            block += [analytics[a] for a in strategy["analytics"] if a in analytics]
            detection_of.setdefault(target, []).append("\n".join(block))
    examples: dict[str, list[str]] = {}
    for source, target, text in uses:
        if target in techniques and source in names and text:
            examples.setdefault(target, []).append(f"- {names[source]}: {text}")
    for key, t in techniques.items():
        lines = [f"# {t['ext']} {full_name(t)}", "",
                 f"ID: {t['ext']}. Tactics: {', '.join(t['tactics']) or 'none'}. Platforms: {', '.join(t['platforms']) or 'none'}."]
        if t["sub"]:
            parent = by_ext.get(t["ext"].split(".")[0])
            if parent:
                lines.append(f"Sub-technique of {parent['ext']} {parent['name']}.")
        if t["url"]:
            lines.append(f"Source: {t['url']}")
        lines += ["", "## Description", "", t["description"] or "(none)"]
        if t["detection"] or key in detection_of:
            lines += ["", "## Detection"]
            if t["detection"]:
                lines += ["", t["detection"]]
            for block in detection_of.get(key, []):
                lines += ["", block]
        if key in mit_of:
            lines += ["", "## Mitigations", "", *sorted(mit_of[key])]
        if key in examples:
            shown = sorted(examples[key])[:25]
            lines += ["", "## Procedure examples", "", *shown]
            if len(examples[key]) > len(shown):
                lines.append(f"- … and {len(examples[key]) - len(shown)} more in ATT&CK")
        write(dest / "techniques" / f"{t['ext']}.md", "\n".join(lines) + "\n")
    for key, m in mitigations.items():
        if not m["ext"]:
            continue
        lines = [f"# {m['ext']} {m['name']}", "", f"ATT&CK Enterprise mitigation {m['ext']}.",
                 *( [f"Source: {m['url']}"] if m["url"] else []), "", "## Description", "", m["description"] or "(none)"]
        if key in tech_of:
            lines += ["", "## Techniques addressed", "", *sorted(tech_of[key])]
        write(dest / "mitigations" / f"{m['ext']}.md", "\n".join(lines) + "\n")
    return {"techniques": len(techniques), "mitigations": sum(1 for m in mitigations.values() if m["ext"])}


def fetch_attack(dest: Path, work: Path, http: Http) -> dict:
    raw = work / "enterprise-attack.json"
    http.download(ATTACK_URL, raw)
    with open(raw, "rb") as stream:
        counts = convert_attack(stream, dest)
    version = ""
    with open(raw, "rb") as stream:
        for obj in stream_stix_objects(stream):
            if obj.get("type") == "x-mitre-collection":
                version = obj.get("x_mitre_version", "")
                break
    return {"source": ATTACK_URL, "revision": f"ATT&CK {version}".strip(), "licence":
            "ATT&CK Terms of Use (royalty-free, with attribution to The MITRE Corporation)", "converted": counts,
            "left_out": "groups, software, campaigns and data sources as separate documents (up to 25 procedure "
                        "examples are kept in each technique); revoked and deprecated objects"}


# ---------------------------------------------------------------- OWASP

OWASP_REPO = "https://github.com/OWASP/CheatSheetSeries"


def fetch_owasp(dest: Path, work: Path, http: Http) -> dict:
    checkout, commit = sparse_clone(OWASP_REPO, work / "owasp", ["cheatsheets"])
    for md in sorted((checkout / "cheatsheets").glob("*.md")):
        shutil.copyfile(md, dest / md.name)
    return {"source": OWASP_REPO, "revision": commit, "licence": "CC BY-SA 4.0", "paths": ["cheatsheets"],
            "left_out": "drafts, assets and the site generator"}


# ---------------------------------------------------------------- CWE

CWE_URL = "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"


def _text(elem) -> str:
    if elem is None:
        return ""
    parts = []
    for node in elem.iter():
        tag = node.tag.rsplit("}", 1)[-1]
        if tag in ("p", "li", "div", "br") and parts:
            parts.append("\n\n" if tag != "li" else "\n- ")
        if node.text:
            parts.append(node.text)
        if node is not elem and node.tail:
            parts.append(node.tail)
    text = "".join(parts)
    return "\n".join(" ".join(line.split()) for line in text.split("\n")).strip()


def convert_cwe(archive, dest: Path) -> int:
    count = 0
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith(".xml"))
        with z.open(name) as stream:
            for _, elem in ET.iterparse(stream, events=("end",)):
                if elem.tag.rsplit("}", 1)[-1] != "Weakness":
                    continue
                if elem.get("Status") != "Deprecated":
                    write_cwe(elem, dest)
                    count += 1
                elem.clear()
    return count


def _child(elem, name):
    for node in elem:
        if node.tag.rsplit("}", 1)[-1] == name:
            return node
    return None


def _children(elem, name):
    return [] if elem is None else [n for n in elem if n.tag.rsplit("}", 1)[-1] == name]


def write_cwe(elem, dest: Path) -> None:
    cwe = f"CWE-{elem.get('ID')}"
    lines = [f"# {cwe}: {elem.get('Name')}", "",
             f"{cwe} is a weakness of abstraction {elem.get('Abstraction')}, status {elem.get('Status')}.",
             f"Source: https://cwe.mitre.org/data/definitions/{elem.get('ID')}.html", "",
             "## Description", "", _text(_child(elem, "Description"))]
    extended = _text(_child(elem, "Extended_Description"))
    if extended:
        lines += ["", extended]
    related = [f"{r.get('Nature')} CWE-{r.get('CWE_ID')}" for r in _children(_child(elem, "Related_Weaknesses"), "Related_Weakness")]
    if related:
        lines += ["", "## Related weaknesses", "", ", ".join(dict.fromkeys(related))]
    consequences = []
    for c in _children(_child(elem, "Common_Consequences"), "Consequence"):
        scope = ", ".join(_text(s) for s in _children(c, "Scope"))
        impact = ", ".join(_text(s) for s in _children(c, "Impact"))
        note = _text(_child(c, "Note"))
        consequences.append(f"- {scope}: {impact}" + (f". {note}" if note else ""))
    if consequences:
        lines += ["", "## Common consequences", "", *consequences]
    mitigations = []
    for m in _children(_child(elem, "Potential_Mitigations"), "Mitigation"):
        phase = ", ".join(_text(p) for p in _children(m, "Phase")) or "Any phase"
        mitigations.append(f"- {phase}: {_text(_child(m, 'Description'))}")
    if mitigations:
        lines += ["", "## Potential mitigations", "", *mitigations]
    detection = [f"- {_text(_child(d, 'Method'))}: {_text(_child(d, 'Description'))}"
                 for d in _children(_child(elem, "Detection_Methods"), "Detection_Method")]
    if detection:
        lines += ["", "## Detection methods", "", *detection]
    observed = [f"- {_text(_child(o, 'Reference'))}: {_text(_child(o, 'Description'))}"
                for o in _children(_child(elem, "Observed_Examples"), "Observed_Example")]
    if observed:
        lines += ["", "## Observed examples", "", *observed]
    write(dest / f"{cwe}.md", "\n".join(lines) + "\n")


def fetch_cwe(dest: Path, work: Path, http: Http) -> dict:
    archive = work / "cwec_latest.xml.zip"
    http.download(CWE_URL, archive)
    with zipfile.ZipFile(archive) as z:
        version = next(n for n in z.namelist() if n.endswith(".xml"))
    count = convert_cwe(archive, dest)
    return {"source": CWE_URL, "revision": version, "licence": "CWE Terms of Use (free use with MITRE copyright notice)",
            "converted": {"weaknesses": count},
            "left_out": "categories, views, deprecated entries, demonstrative code examples, taxonomy mappings"}


# ---------------------------------------------------------------- man pages

_MAN_SECTION = re.compile(r"^[A-Z][A-Z0-9 ,/&()'_-]*$")


def man_to_markdown(text: str, name: str, section: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r", "").split("\n")]
    content = [i for i, line in enumerate(lines) if line.strip()]
    if not content:
        return ""
    first, last = content[0], content[-1]
    if re.search(r"\(\w+\)\s*$", lines[first]):
        lines[first] = ""
    if last != first and re.search(r"\(\w+\)\s*$", lines[last]):
        lines[last] = ""
    summary = ""
    out = []
    current = ""
    subsection = False

    def indent(text: str) -> int:
        return len(text) - len(text.lstrip(" "))

    for i, line in enumerate(lines):
        following = lines[i + 1] if i + 1 < len(lines) else ""
        previous = lines[i - 1] if i else ""
        if line and not line[0].isspace() and _MAN_SECTION.match(line.strip()):
            current, subsection = line.strip(), False
            out += ["", f"## {line.strip()}", ""]
        elif re.match(r"^ {2,4}\S", line) and len(line.strip()) < 80 and current:
            subsection = True
            out += ["", f"### {line.strip()}", ""]
        elif (current not in ("NAME", "SYNOPSIS") and indent(line) == 7 and len(line.strip()) <= 80
              and (not previous.strip() or re.match(r"^ {0,4}\S", previous)) and following.strip() and indent(following) > 7):
            # an option or keyword entry: its tag at the body indent, its description indented further
            out += ["", f"{'####' if subsection else '###'} {line.strip()}", ""]
        else:
            if current == "NAME" and not summary and line.strip():
                parts = re.split(r"\s[-\u2014\u2013]\s", line.strip(), maxsplit=1)
                summary = parts[1] if len(parts) == 2 else ""
            out.append(line)
    title = f"# {name}({section})" + (f": {summary}" if summary else "")
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n")
    return f"{title}\n\n{body}\n"


def _render_man(path: Path) -> str:
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "MANWIDTH": "100", "MANPAGER": "cat",
           "PAGER": "cat"}
    try:
        done = subprocess.run(["man", "--no-hyphenation", "--no-justification", "-l", "-P", "cat", str(path)], env=env,
                              capture_output=True, timeout=30)
    except subprocess.TimeoutExpired:
        return ""
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else ""


def fetch_man(dest: Path, work: Path, http: Http, man_dirs: list[str], sections=("1", "5", "8")) -> dict:
    pages = []
    seen: set[str] = set()
    for root in man_dirs:
        for section in sections:
            folder = Path(root) / f"man{section}"
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                real = os.path.realpath(path)
                if real in seen or not path.is_file():
                    continue
                seen.add(real)
                stem = re.sub(r"\.(gz|bz2|xz|zst)$", "", path.name)
                name, _, sec = stem.rpartition(".")
                if name and sec.startswith(section):
                    pages.append((path, name, sec))
    hashes: set[str] = set()
    written = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for (path, name, sec), text in zip(pages, pool.map(lambda p: _render_man(p[0]), pages)):
            md = man_to_markdown(text, name, sec)
            if not md:
                continue
            digest = hashlib.sha256(md.split("\n", 1)[-1].encode()).hexdigest()
            if digest in hashes:
                continue
            hashes.add(digest)
            write(dest / f"man{sec[0]}" / f"{name}.{sec}.md", md)
            written += 1
    return {"source": "man pages installed on this machine (" + ", ".join(man_dirs) + ")",
            "licence": "per package; see /usr/share/doc/<package>/copyright", "converted": {"pages": written},
            "left_out": "sections 2, 3, 4, 6, 7; translated pages; pages that do not render"}


# ---------------------------------------------------------------- AWS

_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+\.md)\)")

AWS_GUIDES = [
    # (name, guide path, title for documents, filter on page file name or None)
    ("iam", "IAM/latest/UserGuide", "AWS IAM User Guide", None),
    ("identity-center", "singlesignon/latest/userguide", "AWS IAM Identity Center User Guide", None),
    ("organizations", "organizations/latest/userguide", "AWS Organizations User Guide", None),
    ("cloudtrail", "awscloudtrail/latest/userguide", "AWS CloudTrail User Guide", None),
    ("guardduty", "guardduty/latest/ug", "Amazon GuardDuty User Guide", None),
    ("securityhub", "securityhub/latest/userguide", "AWS Security Hub User Guide", None),
    ("detective", "detective/latest/userguide", "Amazon Detective User Guide", None),
    ("kms", "kms/latest/developerguide", "AWS KMS Developer Guide", None),
    ("vpc", "vpc/latest/userguide", "Amazon VPC User Guide", None),
    ("network-firewall", "network-firewall/latest/developerguide", "AWS Network Firewall Developer Guide", None),
    ("well-architected-security", "wellarchitected/latest/framework", "AWS Well-Architected Framework, Security pillar",
     r"^sec"),
    ("security-reference-architecture", "prescriptive-guidance/latest/security-reference-architecture",
     "AWS Security Reference Architecture", None),
    ("eks-best-practices-security", "eks/latest/best-practices", "Amazon EKS Best Practices Guide",
     r"secur|pod-security|runtime|image|identity|iam|cluster-access|sgpp|protecting|auditing|incident|detective|"
     r"compliance|data-encryption|multi-tenan|windows-images|network-security"),
    ("eks-security", "eks/latest/userguide", "Amazon EKS User Guide",
     r"secur|iam|pod-id|access-entr|access-polic|rbac|auth|network-polic|pod-security|encrypt|kms|audit|control-plane-log|"
     r"guardduty|complian|vulnerab|grant-k8s|private-cluster|security-group|cluster-endpoint|service-account|irsa"),
]


def llms_links(text: str, base: str) -> list[tuple[str, str]]:
    out: dict[str, str] = {}
    for title, url in _LINK.findall(text):
        if url.startswith(base) and url not in out and not url.endswith("/full.md"):     # full.md: the whole guide again
            out[url] = title
    return [(title, url) for url, title in out.items()]


def local_name(url: str, base: str) -> str:
    rel = url[len(base):] if url.startswith(base) else urlsplit(url).path.rsplit("/", 1)[-1]
    rel = re.sub(r"[^A-Za-z0-9._/-]", "_", rel.strip("/")) or "index"
    return rel if rel.endswith(".md") else rel + ".md"


def _with_front_matter(text: str, title: str, url: str) -> str:
    safe = title.replace('"', "'")
    return f'---\ntitle: "{safe}"\nsource: {url}\n---\n\n{text.lstrip()}'


def fetch_aws(dest: Path, work: Path, http: Http) -> dict:
    guides, failed = {}, 0
    for name, guide, label, pattern in AWS_GUIDES:
        base = f"https://docs.aws.amazon.com/{guide}/"
        index = http.get(base + "llms.txt")
        if index is None:
            guides[name] = {"guide": base, "pages": 0, "error": "no llms.txt"}
            continue
        links = llms_links(index.text, base)
        if pattern:
            links = [(t, u) for t, u in links if re.search(pattern, u[len(base):], re.IGNORECASE)]
        def one(link, name=name, base=base, label=label) -> bool:
            title, url = link
            target = dest / name / local_name(url, base)
            if target.exists() and target.stat().st_size:
                return True
            reply = http.get(url)
            if reply is None or not reply.text.strip():
                return False
            h1 = re.search(r"^#\s+(.+)$", reply.text, re.MULTILINE)
            write(target, _with_front_matter(reply.text, f"{label}: {h1.group(1).strip() if h1 else title}", url))
            return True

        results = http.map(one, links)
        fetched = sum(results)
        failed += len(results) - fetched
        guides[name] = {"guide": base, "pages": fetched, "listed": len(links)}
        print(f"  aws {name}: {fetched} of {len(links)} pages", flush=True)
    return {"source": "https://docs.aws.amazon.com/ (each guide's llms.txt, pages as .md)", "licence":
            "AWS Site Terms (documentation for private use; not an open licence, do not redistribute)",
            "guides": guides, "failed_pages": failed,
            "left_out": "every other AWS guide; the one-page copy of each guide (full.md), which repeats its pages; "
                        "in the Well-Architected Framework all but the security pillar (sec*); "
                        "in the EKS guides all but security pages; the archived awsdocs GitHub repositories (2023); "
                        "PDF versions (mostly images)"}


# ---------------------------------------------------------------- Microsoft Learn

LEARN = "https://learn.microsoft.com/en-us/"
AZURE_DOCSETS = [
    # (name, docset, allowed URL prefixes below LEARN (default: the docset), include filter, exclude filter)
    ("defender-for-cloud", "azure/defender-for-cloud", None, None, None),
    ("sentinel", "azure/sentinel", None, None, r"/data-connectors/|connector-reference"),
    ("aks-security", "azure/aks", None,
     r"secur|identity|entra|rbac|azure-ad|workload-identity|network-polic|polic|image|secret|key-vault|kms|private|"
     r"egress|firewall|best-practice|audit|defender|cis-|baseline|trusted-access|api-server|access-control|certificate|"
     r"confidential|managed-identit|pod-sandbox|node-access|authn|authz|encrypt|compliance|threat|vulnerab", None),
    ("key-vault", "azure/key-vault/general", ["azure/key-vault/"], None,
     r"quick-|tutorial|/developers-guide|/key-vault/(keys|secrets|certificates|managed-hsm)/"),
    ("key-vault-keys", "azure/key-vault/keys", None, None, r"quick-|tutorial"),
    ("key-vault-secrets", "azure/key-vault/secrets", None, None, r"quick-|tutorial"),
    ("key-vault-certificates", "azure/key-vault/certificates", None, None, r"quick-|tutorial"),
    ("managed-hsm", "azure/key-vault/managed-hsm", None, None, r"quick-|tutorial"),
    ("security-benchmark", "security/benchmark/azure", None, None, None),
    ("well-architected-security", "azure/well-architected", None, r"/well-architected/security/", None),
    ("rbac", "azure/role-based-access-control", None, None, r"/permissions/|built-in-roles/"),
    ("policy", "azure/governance/policy", None, None, r"/samples/"),
    ("azure-security-fundamentals", "azure/security/fundamentals", None, None, None),
    ("firewall", "azure/firewall", None, None, None),
    ("ddos-protection", "azure/ddos-protection", None, None, None),
    ("private-link", "azure/private-link", None, None, None),
    ("web-application-firewall", "azure/web-application-firewall", None, None, None),
    ("virtual-network-security", "azure/virtual-network", None,
     r"secur|network-security-group|nsg|service-endpoint|private|flow|ddos|encrypt|isolation|tags", None),
    ("network-watcher-flow-logs", "azure/network-watcher", None, r"flow-log|nsg|security|traffic-analytics", None),
    ("bastion", "azure/bastion", None, None, None),
    ("entra-conditional-access", "entra/identity/conditional-access", None, None, None),
    ("entra-authentication", "entra/identity/authentication", None, None, None),
    ("entra-roles", "entra/identity/role-based-access-control", None, None, None),
    ("entra-managed-identities", "entra/identity/managed-identities-azure-resources", None, None, None),
    ("entra-monitoring", "entra/identity/monitoring-health", None, None, None),
    ("entra-id-protection", "entra/id-protection", None, None, None),
    ("entra-id-governance", "entra/id-governance", None, r"privileged-identity-management|access-review|/pim", None),
    ("entra-pim", "entra/id-governance/privileged-identity-management", None, None, None),
    ("entra-fundamentals", "entra/fundamentals", None, None, None),
    ("entra-workload-id", "entra/workload-id", None, None, None),
]


def toc_links(toc: dict, base: str, allow: list[str]) -> list[tuple[str, str]]:
    out: dict[str, str] = {}

    def walk(items):
        for item in items:
            href = item.get("href")
            if href and not href.startswith(("http://", "https://")) or (href or "").startswith(LEARN):
                url = urljoin(base, href).split("#", 1)[0].split("?", 1)[0]
                if (url.rstrip("/") + "/") != base and any(url.startswith(prefix) for prefix in allow) \
                        and not url.endswith((".yml", ".json", "/")) and url not in out:
                    out[url] = item.get("toc_title", "")
            walk(item.get("children", []))

    walk(toc.get("items", []))
    return [(title, url) for url, title in out.items()]


def clean_learn_markdown(text: str) -> str:
    return re.sub(r"^(title:.*?)\s*\|\s*Microsoft Learn\s*$", r"\1", text, count=1, flags=re.MULTILINE)


def fetch_azure(dest: Path, work: Path, http: Http) -> dict:
    sets, failed = {}, 0
    for name, docset, allow, include, exclude in AZURE_DOCSETS:
        base = LEARN + docset + "/"
        toc = http.get(base + "toc.json")
        if toc is None:
            sets[name] = {"docset": base, "pages": 0, "error": "no toc.json"}
            continue
        try:
            links = toc_links(toc.json(), base, [LEARN + a for a in allow] if allow else [base])
        except ValueError:
            sets[name] = {"docset": base, "pages": 0, "error": "toc.json is not JSON"}
            continue
        if include:
            links = [(t, u) for t, u in links if re.search(include, u, re.IGNORECASE)]
        if exclude:
            links = [(t, u) for t, u in links if not re.search(exclude, u, re.IGNORECASE)]
        root = LEARN + (allow[0] if allow else docset + "/")

        def one(link, name=name, root=root) -> bool:
            title, url = link
            target = dest / name / local_name(url, root)
            if target.exists() and target.stat().st_size:
                return True
            reply = http.get(url, accept="text/markdown")
            if reply is None or "markdown" not in reply.headers.get("content-type", "") or not reply.text.strip():
                return False
            write(target, clean_learn_markdown(reply.text))
            return True

        results = http.map(one, links)
        fetched = sum(results)
        failed += len(results) - fetched
        sets[name] = {"docset": base, "pages": fetched, "listed": len(links)}
        print(f"  azure {name}: {fetched} of {len(links)} pages", flush=True)
    return {"source": "https://learn.microsoft.com/en-us/ (each docset's toc.json, pages requested as text/markdown)",
            "licence": "Microsoft Learn terms of use; the public azure-docs repository is CC BY 4.0 and entra-docs MIT, "
                       "the other source repositories are private",
            "docsets": sets, "failed_pages": failed,
            "left_out": "all other Azure services; quickstarts and tutorials of Key Vault; Sentinel data connector "
                        "reference; Azure RBAC built-in role and permission lists; Policy samples; AKS pages not about "
                        "security; Entra developer, external-ID and SaaS-app tutorials"}


# ---------------------------------------------------------------- main

SOURCES = {"k8s": fetch_k8s, "attack": fetch_attack, "owasp": fetch_owasp, "cwe": fetch_cwe, "man": fetch_man,
           "aws": fetch_aws, "azure": fetch_azure}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", required=True, type=Path, help="corpus directory (created if missing)")
    parser.add_argument("--only", nargs="*", choices=sorted(SOURCES), help="fetch only these sources")
    parser.add_argument("--delay", type=float, default=0.25, help="seconds between page requests (default 0.25)")
    parser.add_argument("--workers", type=int, default=4, help="pages in flight at once (default 4)")
    parser.add_argument("--man-dir", action="append", help="man page root (default: /usr/share/man)")
    parser.add_argument("--keep-work", action="store_true", help="keep downloads and clones in DEST/.work")
    args = parser.parse_args(argv)
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "manifest.json"

    def save(name: str | None = None, entry: dict | None = None) -> dict:
        """Re-read the manifest before each write: runs for different sources may go at the same time."""
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"sources": {}}
        if name:
            manifest["sources"][name] = entry
        manifest["total_bytes"] = sum(s.get("bytes", 0) for s in manifest["sources"].values())
        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        return manifest

    http = Http(args.delay, args.workers)
    status = 0
    for name in args.only or list(SOURCES):
        work = dest / ".work" / name
        work.mkdir(parents=True, exist_ok=True)
        target = dest / name
        if name not in ("aws", "azure") and target.exists():
            shutil.rmtree(target)                      # a fresh copy; page sources resume instead
        target.mkdir(parents=True, exist_ok=True)
        print(f"{name}: fetching", flush=True)
        started = time.monotonic()
        try:
            if name == "man":
                entry = fetch_man(target, work, http, args.man_dir or ["/usr/share/man"])
            else:
                entry = SOURCES[name](target, work, http)
        except (OSError, subprocess.CalledProcessError, httpx.HTTPError, zipfile.BadZipFile, ET.ParseError) as problem:
            print(f"{name}: failed: {problem}", file=sys.stderr)
            status = 1
            continue
        finally:
            if not args.keep_work:
                shutil.rmtree(work, ignore_errors=True)
        files, size = tree_size(target)
        entry.update({"fetched": today(), "files": files, "bytes": size, "seconds": round(time.monotonic() - started)})
        save(name, entry)
        print(f"{name}: {files} files, {size / 1e6:.1f} MB", flush=True)
    total = save()["total_bytes"]
    print(f"corpus: {total / 1e6:.1f} MB in {dest}")
    return status


if __name__ == "__main__":
    sys.exit(main())

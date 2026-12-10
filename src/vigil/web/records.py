"""Vulnerability records read through the JSON interfaces of the sites that publish them. The pages of NVD, cve.org and
MSRC build themselves with JavaScript, so there is no text in them to read; each of these sites gives the same record
as JSON to programs. A page address of one of them, or a bare CVE ID, is turned into the address of that record: built
here from the site's fixed address and the ID alone, so nothing else that stood in the address is sent. The answer is
written out as plain text, every value cleaned and cut to a sane length before anything else is done with it: it is
untrusted text like any page. Text of several lines (a description) is set as a quotation, line by line, so that
nothing in it can pass for a heading or a part of the record itself."""
import asyncio
import html
import json
import re
from dataclasses import dataclass
from datetime import date
from urllib.parse import parse_qs, urlsplit

from vigil.web.clean import sanitise
from vigil.web.net import FetchProblem

_ID = re.compile(r"CVE-(\d{4})-(\d{4,7})", re.IGNORECASE | re.ASCII)
PAGES = {"nvd": "https://nvd.nist.gov/vuln/detail/{id}", "cve": "https://www.cve.org/CVERecord?id={id}",
         "msrc": "https://msrc.microsoft.com/update-guide/vulnerability/{id}"}
APIS = {"nvd": "https://services.nvd.nist.gov/rest/json/cves/2.0?cveId={id}", "cve": "https://cveawg.mitre.org/api/cve/{id}",
        "msrc": "https://api.msrc.microsoft.com/sug/v2.0/en-US/vulnerability/{id}"}
MSRC_PRODUCTS = "https://api.msrc.microsoft.com/sug/v2.0/en-US/affectedProduct?%24filter=cveNumber%20eq%20%27{id}%27&%24top=100"
NAMES = {"nvd": "NVD", "cve": "cve.org", "msrc": "MSRC"}
ORDER = {"nvd": ("nvd", "cve"), "cve": ("cve", "nvd"), "msrc": ("msrc", "nvd", "cve")}     # who is asked when the first has nothing
_MSRC_PAGE = re.compile(r"/update-guide(?:/[a-z]{2}-[a-z]{2})?/(?:vulnerability|advisory)/([^/]+)", re.IGNORECASE)
_NVD_PAGE = re.compile(r"/vuln/detail/([^/]+)", re.IGNORECASE)


def page_of(address: str) -> str | None:
    """The page a person opens for the record that was read at this address of a site's JSON interface, or None."""
    for site, template in APIS.items():
        before, _, after = template.partition("{id}")
        cve = address[len(before):len(address) - len(after) if after else None]
        if address.startswith(before) and address.endswith(after) and _ID.fullmatch(cve):
            return PAGES[site].format(id=cve.upper())
    return None


LINE = 300                 # characters of a one-line value
TEXT = 6000                # characters of a description
MOST = 40                  # lines of one list (references, products, configurations)
ITEMS = 2000               # entries of one list in the answer that are looked at
_KINDS = frozenset({"faq", "mitigation", "workaround", "acknowledgement", "acknowledgements", "executive summary", "description"})


@dataclass(frozen=True)
class Record:
    site: str              # nvd, cve or msrc
    cve: str               # CVE-2024-3094

    @property
    def page(self) -> str:
        """The address of the record's page, as a person would open it."""
        return PAGES[self.site].format(id=self.cve)


def api(record: Record) -> str:
    return APIS[record.site].format(id=record.cve)


def named(text) -> str | None:
    """The CVE ID that `text` is, in its usual spelling, or None when it is anything else."""
    if not isinstance(text, str):
        return None
    found = _ID.fullmatch(text.strip().strip("[]()").strip())
    if found is None or not 1999 <= int(found.group(1)) <= date.today().year + 1:
        return None
    return f"CVE-{found.group(1)}-{found.group(2)}"


def record_of(address) -> Record | None:
    """The record a page address of NVD, cve.org or MSRC stands for, or None for any other address."""
    if not isinstance(address, str):
        return None
    try:
        parts = urlsplit(address.strip())
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or port not in (None, 80, 443):
        return None
    path, asked = parts.path.rstrip("/"), parse_qs(parts.query)
    site = found = None
    if host == "nvd.nist.gov" and (match := _NVD_PAGE.fullmatch(path)):
        site, found = "nvd", match.group(1)
    elif host in ("www.cve.org", "cve.org") and path.lower() == "/cverecord":
        site, found = "cve", "".join(asked.get("id", [])[:1])
    elif host == "cve.mitre.org" and path.lower() == "/cgi-bin/cvename.cgi":
        site, found = "cve", "".join(asked.get("name", [])[:1])
    elif host == "msrc.microsoft.com" and (match := _MSRC_PAGE.fullmatch(path)):
        site, found = "msrc", match.group(1)
    cve = named(found) if found and _ID.fullmatch(found) else None      # the ID as the site spells it, nothing around it
    return Record(site, cve) if site and cve else None


def _line(value, most: int = LINE) -> str:
    """A value as one line of cleaned text; "" for what is no text or number."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    text = " ".join(sanitise(str(value)).split())
    return text if len(text) <= most else text[:most - 1] + "…"


def _text(value, most: int = TEXT) -> str:
    """A value as cleaned text of several lines, set as a quotation: every line starts with "> ", so no line of it
    reads as a heading, a rule or the start of a code block of the record. Cut to length first: what follows looks
    at every line."""
    if not isinstance(value, str):
        return ""
    cut = len(value) > most
    lines, blank = [], True
    for line in sanitise(value[:most]).strip().splitlines():
        line = line.rstrip()
        if line or not blank:                            # one empty line between paragraphs at most
            lines.append("> " + line if line else ">")
        blank = not line
    while lines and lines[-1] == ">":
        lines.pop()
    return "\n".join(lines) + ("…" if cut and lines else "")


def _plain(value, most: int = TEXT) -> str:
    """The text of a small piece of HTML, as a quotation."""
    if not isinstance(value, str):
        return ""
    text = re.sub(r"(?i)<\s{0,5}(?:br|/p|/li|/div|/h[1-6]|/tr)\b[^>]{0,200}>", "\n", value[:most * 4])
    return _text(html.unescape(re.sub(r"<[^>]{0,200}>", "", text)), most)


def _list(value) -> list:
    """A list of the answer, its first entries: nothing here looks at more of them."""
    return value[:ITEMS] if isinstance(value, list) else []


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _day(value) -> str:
    return _line(value)[:10]


def _rows(lines: list[str], most: int = MOST) -> list[str]:
    """At most `most` lines of a list, and how many more there are."""
    return lines if len(lines) <= most else [*lines[:most], f"… {len(lines) - most} more"]


def _section(title: str, lines: list[str]) -> list[str]:
    lines = [line for line in lines if line]
    return ["", f"## {title}", *lines] if lines else []


def _sentence(*pieces: str) -> str:
    return " ".join(piece.rstrip(".") + "." for piece in pieces if piece)


def _english(entries) -> str:
    """The English text among descriptions in several languages, else the first there is."""
    texts = [(_line(_dict(e).get("lang")).lower(), _text(_dict(e).get("value"))) for e in _list(entries)]
    texts = [(lang, text) for lang, text in texts if text]
    return next((text for lang, text in texts if lang.startswith("en")), texts[0][1] if texts else "")


def _references(entries) -> list[str]:
    """One line for each address, with what the record says it is; an address named twice is listed once."""
    found: dict[str, dict[str, None]] = {}
    for entry in _list(entries):
        entry = _dict(entry)
        if url := _line(entry.get("url")):
            tags = found.setdefault(url, {})
            for tag in _list(entry.get("tags"))[:20]:
                if (tag := _line(tag, 40)) and not tag.startswith("x_"):
                    tags[tag] = None
    return _rows([f"- {url}" + (f" ({_line(', '.join(tags), 120)})" if tags else "") for url, tags in found.items()])


def _nvd(data, cve: str) -> str | None:
    found = (_dict(_dict(entry).get("cve")) for entry in _list(_dict(data).get("vulnerabilities")))
    record = next((entry for entry in found if _line(entry.get("id")).upper() == cve), None)
    if record is None:
        return None
    status, published, modified = _line(record.get("vulnStatus"), 80), _day(record.get("published")), _day(record.get("lastModified"))
    out = [f"# {cve}: NVD record", "Read through the JSON interface of NVD (services.nvd.nist.gov), not from its web page.",
           _sentence(f"Status: {status}" if status else "", f"Published {published}" if published else "",
                     f"Last modified {modified}" if modified else "")]
    out += _section("Description", [_english(record.get("descriptions"))])
    scores = []
    for key, label in (("cvssMetricV40", "4.0"), ("cvssMetricV31", "3.1"), ("cvssMetricV30", "3.0"), ("cvssMetricV2", "2.0")):
        for metric in _list(_dict(record.get("metrics")).get(key)):
            metric = _dict(metric)
            score = _dict(metric.get("cvssData"))
            rated = " ".join(p for p in (_line(score.get("baseScore"), 10), _line(score.get("baseSeverity") or metric.get("baseSeverity"), 20)) if p)
            by = ", ".join(p for p in (_line(metric.get("source"), 80), _line(metric.get("type"), 20)) if p)
            if rated or _line(score.get("vectorString")):
                scores.append(f"- CVSS {label}: " + ", ".join(p for p in (rated, _line(score.get("vectorString"), 160)) if p)
                              + (f" ({by})" if by else ""))
    out += _section("Severity", scores or ["Not scored in this record."])
    if added := _day(record.get("cisaExploitAdd")):
        due = _day(record.get("cisaActionDue"))
        name, action = _line(record.get("cisaVulnerabilityName")), _line(record.get("cisaRequiredAction"), 600)
        out += _section("Known exploited (CISA KEV)", [
            _sentence(f"Added {added}", f"Action due {due}" if due else ""), f"Name: {name}" if name else "",
            f"Required action: {action}" if action else ""])
    else:                                                 # said in so many words: its absence would have to be noticed
        out += _section("Known exploited (CISA KEV)", [
            "Not listed: this record carries no entry of CISA's Known Exploited Vulnerabilities catalogue, which NVD adds "
            "to the record of every CVE in it."])
    weak: dict[str, None] = {}
    for entry in _list(record.get("weaknesses")):
        entry = _dict(entry)
        for described in _list(entry.get("description")):
            if value := _line(_dict(described).get("value"), 80):
                weak[f"- {value}" + (f" ({by})" if (by := _line(entry.get("source"), 80)) else "")] = None
    out += _section("Weaknesses", _rows(list(weak)))
    matched: dict[tuple[bool, str], dict[str, None]] = {}         # ranges of one product share a line
    for configuration in _list(record.get("configurations")):
        for node in _list(_dict(configuration).get("nodes")):
            for match in _list(_dict(node).get("cpeMatch")):
                match = _dict(match)
                if not (criteria := _line(match.get("criteria"), 200)):
                    continue
                span = ", ".join(f"{word} {value}" for word, key in (
                    ("from", "versionStartIncluding"), ("after", "versionStartExcluding"), ("before", "versionEndExcluding"),
                    ("up to", "versionEndIncluding")) if (value := _line(match.get(key), 60)))
                spans = matched.setdefault((match.get("vulnerable") is False, criteria), {})
                if span:
                    spans[span] = None
    listed = [f"- {criteria}" + (" " + "; ".join(list(spans)[:20]) if spans else "")
              + (" (not vulnerable itself: what the vulnerable part runs on)" if platform else "")
              for (platform, criteria), spans in sorted(matched.items(), key=lambda item: item[0][0])]
    out += _section("Affected, as NVD matches it (CPE)", _rows(listed, 120))
    out += _section("References", _references(record.get("references")))
    return "\n".join(out) + "\n"


def _metrics(entries) -> list[str]:
    """The scores of a cve.org record: CVSS of any version, and what else a publisher rates by."""
    rows = []
    for metric in _list(entries):
        metric = _dict(metric)
        for key, label in (("cvssV4_0", "4.0"), ("cvssV3_1", "3.1"), ("cvssV3_0", "3.0"), ("cvssV2_0", "2.0")):
            if score := _dict(metric.get(key)):
                rated = " ".join(p for p in (_line(score.get("baseScore"), 10), _line(score.get("baseSeverity"), 20)) if p)
                rows.append(f"- CVSS {label}: " + ", ".join(p for p in (rated, _line(score.get("vectorString"), 160)) if p))
        other = _dict(metric.get("other"))
        if kind := _line(other.get("type"), 60):
            content = _dict(other.get("content"))
            options = [f"{_line(k, 40)} {_line(v, 40)}" for option in _list(content.get("options")) for k, v in _dict(option).items()]
            if options:
                said = "; ".join(options)
            elif set(content) == {"value"} or "value" in content and len(content) <= 2:
                said = _line(content.get("value"))
            else:
                said = _line(json.dumps(content, ensure_ascii=False, default=str))
            rows.append(f"- {kind}: {said}")
    return _rows(rows)


def _cve(data, cve: str) -> str | None:
    data = _dict(data)
    meta, containers = _dict(data.get("cveMetadata")), _dict(data.get("containers"))
    if _line(meta.get("cveId")).upper() != cve:
        return None
    cna = _dict(containers.get("cna"))
    title = _line(cna.get("title"), 200)
    state, by = _line(meta.get("state"), 30), _line(meta.get("assignerShortName"), 60)
    published, updated = _day(meta.get("datePublished")), _day(meta.get("dateUpdated"))
    out = [f"# {cve}: {title} (cve.org record)" if title else f"# {cve}: cve.org record",
           "Read through the JSON interface of cve.org (cveawg.mitre.org), not from its web page.",
           _sentence(f"State: {state}" if state else "", f"Assigned by {by}" if by else "", f"Published {published}" if published else "",
                     f"Updated {updated}" if updated else "")]
    out += _section("Rejected", [_english(cna.get("rejectedReasons"))])
    out += _section("Description", [_english(cna.get("descriptions"))])
    out += _section("Severity", _metrics(cna.get("metrics")))
    weak: dict[str, None] = {}
    for problem in _list(cna.get("problemTypes")):
        for described in _list(_dict(problem).get("descriptions")):
            described = _dict(described)
            if name := ": ".join(p for p in (_line(described.get("cweId"), 20), _line(described.get("description"), 200)) if p):
                weak[f"- {name}"] = None
    out += _section("Weaknesses", _rows(list(weak)))
    affected = []
    for entry in _list(cna.get("affected")):
        entry = _dict(entry)
        name = " ".join(p for p in (_line(entry.get("vendor"), 80), _line(entry.get("product"), 120)) if p and p.lower() != "n/a")
        package, where = _line(entry.get("packageName"), 80), _line(entry.get("collectionURL"), 160)
        if not name:
            name = package + (f" ({where})" if package and where else "")
        elif package and package != name:
            name += f", package {package}"
        versions = []
        for version in _list(entry.get("versions"))[:12]:
            version = _dict(version)
            number, status = _line(version.get("version"), 60), _line(version.get("status"), 20)
            before, up_to = _line(version.get("lessThan"), 60), _line(version.get("lessThanOrEqual"), 60)
            span = f"from {number} before {before}" if before else f"from {number} up to {up_to}" if up_to else number
            versions += [f"{span} {status}".strip()] if span else []
        if len(_list(entry.get("versions"))) > 12:
            versions.append(f"… {len(_list(entry.get('versions'))) - 12} more")
        default = _line(entry.get("defaultStatus"), 20)
        head = "; ".join(p for p in (name or "(no product named)", f"otherwise {default}" if default else "") if p)
        affected.append(f"- {head}" + (": " + "; ".join(versions) if versions else ""))
    out += _section("Affected", _rows(affected))
    out += _section("References", _references(cna.get("references")))
    for added in _list(containers.get("adp"))[:5]:
        added = _dict(added)
        who = _line(added.get("title"), 80) or _line(_dict(added.get("providerMetadata")).get("shortName"), 60) or "another publisher"
        out += _section(f"Added by {who}", [*_metrics(added.get("metrics")), *_references(added.get("references"))[:15]])
    return "\n".join(out) + "\n"


def _msrc(data, cve: str, products) -> str | None:
    data = _dict(data)
    if _line(data.get("cveNumber")).upper() != cve:
        return None
    title = _line(data.get("cveTitle"), 200)
    released, revised = _day(data.get("releaseDate")), _day(data.get("latestRevisionDate"))
    score, temporal = _line(data.get("baseScore"), 10), _line(data.get("temporalScore"), 10)
    vector = _line(data.get("vectorString"), 160)
    rated = ", ".join(p for p in (f"CVSS {score}" + (f" (temporal {temporal})" if temporal else ""), vector) if p) if score else \
        f"Vector: {vector}" if vector else ""
    required = data.get("customerActionRequired")
    out = [f"# {cve}: {title} (MSRC record)" if title else f"# {cve}: MSRC record",
           "Read through the JSON interface of the Microsoft Security Response Center (api.msrc.microsoft.com), not from its web page.",
           _sentence(*(f"{label} {value}" for label, value in (
               ("Released", released), ("Last revised", revised), ("Component:", _line(data.get("tag"), 120)),
               ("Assigned by", _line(data.get("issuingCna"), 80))) if value)),
           _sentence(*(f"{label}: {value}" for label, value in (
               ("Impact", _line(data.get("impact"), 80)), ("Severity", _line(data.get("severity"), 40))) if value)),
           rated,
           _sentence(*(f"{label}: {value}" for label, value in (
               ("Exploited", _line(data.get("exploited"), 40)), ("Publicly disclosed", _line(data.get("publiclyDisclosed"), 40)),
               ("Exploitability", _line(data.get("latestSoftwareRelease"), 80)),
               ("Customer action required", "yes" if required is True else "no" if required is False else "")) if value))]
    out = [line for line in out if line]
    out += _section("Weaknesses", _rows([f"- {w}" for w in (_line(weak, 200) for weak in _list(data.get("cweList"))) if w]))
    out += _section("Description", [_plain(data.get("description"))])
    for article in _list(data.get("articles"))[:20]:
        article = _dict(article)
        if text := _plain(article.get("description"), 3000):
            kind = _line(article.get("articleType"), 40)
            out += _section(kind if kind.lower() in _KINDS else "Note", [text])       # a heading is never the answer's own words
    if products is None:
        out += _section("Affected products", ["The list of affected products could not be read for now."])
    else:
        rows = []
        for product in _list(_dict(products).get("value")):
            product = _dict(product)
            if not (name := _line(product.get("product"), 160)):
                continue
            fixes = []
            for article in _list(product.get("kbArticles"))[:4]:
                article = _dict(article)
                number, build = _line(article.get("articleName"), 40), _line(article.get("fixedBuildNumber"), 40)
                fix = " ".join(p for p in (f"KB{number}" if number.isdigit() else number, _line(article.get("downloadName"), 60)) if p)
                fixes += [", ".join(p for p in (fix, f"fixed build {build}" if build else "") if p)] if fix or build else []
            built = _line(product.get("architecture"), 20)
            rows.append(f"- {name}" + (f" ({built})" if built else "") + (": " + "; ".join(fixes) if fixes else ""))
        total = _dict(products).get("@odata.count")
        more = [f"({total} products in all; the first {len(rows)} are listed)"] if isinstance(total, int) and total > len(rows) else []
        out += _section("Affected products", [*_rows(rows, 60), *more])
    revisions = []
    for revision in _list(data.get("revisions"))[:20]:
        revision = _dict(revision)
        said = " ".join(line.removeprefix(">").strip() for line in _plain(revision.get("description"), 300).splitlines()).strip()
        when, number = _day(revision.get("revisionDate")), _line(revision.get("version"), 10)
        revisions += [f"- {number} ({when}): {said}"] if said else []
    out += _section("Revisions", revisions)
    return "\n".join(out) + "\n"


def _parsed(text: str):
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        raise FetchProblem("the answer is not a record") from None


async def read(record: Record, get) -> tuple[str, str, str]:
    """(the address the text came from, a title, the record as text). `get(address)` downloads one address and gives
    its Page, or raises FetchProblem. The site the address names is asked first, then the others that keep the same
    record. Raises FetchProblem when none of them has it. The answer is taken apart in a thread of its own: the
    program stays awake while that lasts."""
    tried, later = [], False
    for site in ORDER[record.site]:
        address = APIS[site].format(id=record.cve)
        try:
            page = await get(address)
            data = await asyncio.to_thread(_parsed, page.text)
            if site == "msrc":
                try:
                    products = await asyncio.to_thread(_parsed, (await get(MSRC_PRODUCTS.format(id=record.cve))).text)
                except FetchProblem:
                    products = None
                text = await asyncio.to_thread(_msrc, data, record.cve, products)
            else:
                text = await asyncio.to_thread(_nvd if site == "nvd" else _cve, data, record.cve)
        except FetchProblem as problem:
            why = str(problem).removeprefix("web_fetch: ")
            tried.append(f"{NAMES[site]}: " + ("no record" if why.endswith("status 404") else why))
            later = later or problem.later and not why.endswith("status 404")
            continue
        if text is None:
            tried.append(f"{NAMES[site]}: no record")
            continue
        if tried:
            head, _, rest = text.partition("\n")
            text = f"{head}\nAsked first, without a result: {'; '.join(tried)}. This is the record as {NAMES[site]} keeps it.\n{rest}"
        return page.url, f"{record.cve} ({NAMES[site]} record)", text
    raise FetchProblem(f"no record of {record.cve} could be read ({'; '.join(tried)})", later=later)

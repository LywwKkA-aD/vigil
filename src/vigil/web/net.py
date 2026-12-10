"""Downloading one page for the model, from public web servers only. A page address comes from a search engine or from
text, so it may name anything: this machine, the router, a cloud metadata service. Every address a name resolves to
is checked before a connection is made, the connection goes to that checked address (a second lookup could answer
differently), redirects are followed by hand with the same check at every step, and nothing that identifies the
engineer is sent: no cookie, no login, no referrer. robots.txt is obeyed: these requests are made by a program."""
import asyncio
import codecs
import ipaddress
import re
import socket
import ssl
import zlib
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx

from vigil.web.clean import sanitise

AGENT = "automated-agent"              # the name robots.txt rules are matched against
USER_AGENT = f"Mozilla/5.0 (compatible; {AGENT}/1.0; fetches single pages on a person's request)"
MAX_URL = 2000
MAX_BYTES = 5_000_000
MAX_REDIRECTS = 3
TIMEOUT = 20
READABLE = ("text/html", "application/xhtml+xml", "text/plain", "text/markdown", "application/json", "application/xml", "text/xml")
_BINARY = (b"%PDF", b"PK\x03\x04", b"\x7fELF", b"\x1f\x8b", b"\x89PNG", b"GIF8", b"\xff\xd8\xff", b"Rar!", b"7z\xbc\xaf")
_BOMS = ((codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"))
_META = re.compile(rb"<meta[^>]{0,300}?charset\s*=\s*[\"']?\s*([A-Za-z0-9_.:-]{2,40})", re.IGNORECASE)
_PORTS = {"http": 80, "https": 443}
# IPv6 ranges that carry an IPv4 address in their last 32 bits: NAT64, IPv4-compatible, IPv4-translated
_CARRIERS = tuple(map(ipaddress.ip_network, ("64:ff9b::/96", "64:ff9b:1::/48", "::/96", "::ffff:0:0:0/96")))
_SITE_LOCAL = ipaddress.ip_network("fec0::/10")
# types worth naming in the answer; any other is not repeated: the line would carry the server's own words to the model
_NAMED = frozenset({"application/pdf", "application/zip", "application/gzip", "application/octet-stream", "application/x-tar",
                    "application/msword", "application/vnd.ms-excel", "application/x-7z-compressed", "application/x-rar-compressed"})


class FetchProblem(Exception):
    """The page could not be fetched; the text is the line the model gets."""

    def __init__(self, why: str, *, later: bool = False) -> None:
        super().__init__(f"web_fetch: {why}")
        self.later = later          # the site failed or was not reached: another time it may answer


@dataclass(frozen=True)
class Page:
    url: str               # where the text really came from, after redirects
    content_type: str
    text: str


def address_problem(address: str) -> str | None:
    """Why no connection is made to this address, or None for a public one. Forms that carry an IPv4 address inside
    an IPv6 one are opened first: a private address stays private in any wrapping."""
    try:
        ip = ipaddress.ip_address(address.strip().strip("[]").split("%")[0])
    except ValueError:
        return "not an address"
    if ip.version == 6:
        if ip in _SITE_LOCAL:
            return "private address"
        inner = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if inner is None and any(ip in carrier for carrier in _CARRIERS):
            inner = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
        ip = inner or ip
    return None if ip.is_global and not ip.is_multicast else "private address"


def _host(parts) -> str | None:
    """The host of an address in the form the network uses (ASCII), or None when it is not a usable name."""
    host = (parts.hostname or "").rstrip(".")
    if not host or any(c.isspace() or c in "/\\@#?%" for c in host):
        return None
    if ":" in host:
        return host
    try:
        return host.encode("idna").decode("ascii").lower()
    except UnicodeError:
        return None


def url_problem(url: str) -> str | None:
    """Why this address is not fetched at all, before anything is looked up; None for an ordinary web address."""
    if len(url) > MAX_URL:
        return f"the address is too long (more than {MAX_URL} characters)"
    if any(c.isspace() or not c.isprintable() for c in url.strip()) or sanitise(url) != url:
        return "the address holds characters that no address has"
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return "the address has no usable host name"
    scheme = parts.scheme.lower()
    if scheme not in _PORTS:
        return "only http and https addresses can be fetched"
    if parts.username is not None or parts.password is not None:
        return "an address with a user name or password in it is not fetched"
    if _host(parts) is None:
        return "the address has no usable host name"
    if port is not None and port != _PORTS[scheme]:
        return "only the standard port of http and https can be fetched"
    return None


async def _lookup(host: str) -> list[str]:
    found = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(entry[4][0] for entry in found))


def _decoded(body: bytes, charset: str | None, html: bool) -> str:
    """The text of a body: by its byte-order mark, else by the encoding the server named, else by the one the page
    names in its head, else UTF-8, and for an old page that names none Windows-1252, which reads every byte."""
    named = [name for mark, name in _BOMS if body.startswith(mark)] + [charset]
    if html and (found := _META.search(body[:4096])):
        named.append(found.group(1).decode("ascii", "replace"))
    for name in (*named, "utf-8"):
        try:
            if name:
                return body.decode(codecs.lookup(name).name)
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("cp1252" if html else "utf-8", errors="replace")


class Robots:
    """What each site's robots.txt allows, asked once per site and session. A site without one allows everything."""

    def __init__(self) -> None:
        self._rules: dict[str, RobotFileParser | None] = {}

    async def problem(self, url: str, get) -> str | None:
        """Why the page is not fetched, or None. A site whose robots.txt cannot be had for now (its server fails or is
        not reached) is not fetched and is asked again next time; a site that has none allows everything."""
        parts = urlsplit(url)
        site = f"{parts.scheme}://{parts.netloc}"
        if site not in self._rules:
            try:
                page = await get(site + "/robots.txt")
            except FetchProblem as problem:
                if problem.later:
                    return f"robots.txt could not be read ({str(problem).removeprefix('web_fetch: ')}); the page was not fetched"
                self._rules[site] = None
            else:
                rules = RobotFileParser()
                rules.parse(page.text.splitlines())
                self._rules[site] = rules
        rules = self._rules[site]
        return None if rules is None or rules.can_fetch(AGENT, url) else "robots.txt disallows fetching this page"


async def fetch(url: str, *, client: httpx.AsyncClient | None = None, resolver=None, robots: Robots | None = None,
                never: tuple[str, ...] = (), timeout: float = TIMEOUT, max_bytes: int = MAX_BYTES, follow: bool = True) -> Page:
    """The page at `url`. `never`: host names that are not pages (the search server). `follow`: False for an address
    whose answer counts only when that very site gives it (a vulnerability record). Raises FetchProblem."""
    own = client is None
    client = client or httpx.AsyncClient(trust_env=False)
    resolver = resolver or _lookup

    async def get(address: str, *, ask_robots: bool = False) -> Page:
        for _ in range(MAX_REDIRECTS + 1):
            if why := url_problem(address):
                raise FetchProblem(why)
            parts = urlsplit(address.strip())
            scheme, host = parts.scheme.lower(), _host(parts)
            if host in never:
                raise FetchProblem("not a page that can be fetched (it is the search server)")
            try:
                ipaddress.ip_address(host.strip("[]"))
                addresses = [host]
            except ValueError:
                try:
                    addresses = await resolver(host)
                except OSError:
                    addresses = []
            if not addresses:
                raise FetchProblem("site not found (the name does not resolve)")
            if any(address_problem(a) for a in addresses):
                raise FetchProblem("blocked (private address)")
            called = host if ":" not in host else f"[{host.strip('[]')}]"
            named = urlunsplit((scheme, called, parts.path or "/", parts.query, ""))
            if ask_robots and robots is not None and (why := await robots.problem(named, get)):
                raise FetchProblem(why, later="could not be read" in why)
            pinned = addresses[0] if ":" not in addresses[0] else f"[{addresses[0]}]"
            target = urlunsplit((scheme, pinned, parts.path or "/", parts.query, ""))
            try:
                async with client.stream("GET", target, follow_redirects=False, timeout=timeout, extensions={"sni_hostname": host},
                                         headers={"Host": called, "User-Agent": USER_AGENT, "Accept-Encoding": "gzip",
                                                  "Accept": "text/html,text/plain,application/json;q=0.9,*/*;q=0.1"}) as response:
                    client.cookies.clear()
                    if response.status_code in (301, 302, 303, 307, 308) and response.headers.get("location"):
                        if not follow:
                            raise FetchProblem("the site sends the request elsewhere, and a record is read from the site itself only")
                        address = urljoin(named, response.headers["location"])
                        continue
                    if response.status_code != 200:
                        raise FetchProblem(f"the site answered with status {response.status_code}",
                                           later=response.status_code >= 500 or response.status_code in (408, 429))
                    declared = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if declared and declared not in READABLE:
                        known = declared in _NAMED or declared.split("/")[0] in ("image", "audio", "video", "font") and \
                            re.fullmatch(r"[a-z]+/[a-z0-9.+-]{1,30}", declared)
                        raise FetchProblem(f"unsupported type {declared}" if known else "unsupported type (not text)")
                    packing = response.headers.get("content-encoding", "").strip().lower()
                    if packing not in ("", "identity", "gzip", "x-gzip", "deflate"):
                        raise FetchProblem("the page is packed in a way that is not unpacked here")
                    # unpacked here, piece by piece and never past the limit: a small packed body can hold gigabytes
                    unpack = zlib.decompressobj(47) if packing not in ("", "identity") else None
                    body, arrived = bytearray(), 0
                    async for piece in response.aiter_raw():
                        arrived += len(piece)
                        while piece and len(body) <= max_bytes:
                            if unpack is None:
                                body += piece
                                break
                            body += unpack.decompress(piece, max_bytes + 1 - len(body))
                            piece = unpack.unconsumed_tail
                        if len(body) > max_bytes or arrived > max_bytes:
                            raise FetchProblem(f"too large (>{max_bytes // 1_000_000} MB)")
                    charset = response.charset_encoding
            except zlib.error:
                raise FetchProblem("the page could not be unpacked") from None
            except httpx.InvalidURL:
                raise FetchProblem("the address holds characters that no address has") from None
            except httpx.HTTPError as error:
                cause, bad_certificate = error, False
                while cause is not None and not bad_certificate:
                    bad_certificate = isinstance(cause, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(cause)
                    cause = cause.__cause__ or cause.__context__
                if bad_certificate:               # never asked again without the check
                    raise FetchProblem("the site's certificate is not valid; the page was not read") from None
                raise FetchProblem("site not reachable", later=True) from None
            body = bytes(body)
            wide = body.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
            if body.startswith(_BINARY) or not wide and b"\x00" in body[:2048]:
                raise FetchProblem("unsupported type (the content is not text)")
            kind = declared or "text/html"
            return Page(named, kind, _decoded(body, charset, kind in ("text/html", "application/xhtml+xml")))
        raise FetchProblem(f"too many redirects (more than {MAX_REDIRECTS})")

    try:
        async with asyncio.timeout(timeout):
            return await get(url, ask_robots=True)
    except TimeoutError:
        raise FetchProblem(f"the site did not answer in {timeout:g} s", later=True) from None
    finally:
        if own:
            await client.aclose()

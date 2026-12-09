"""Downloading one page for the model, from public web servers only. A page address comes from a search engine or from
text, so it may name anything: this machine, the router, a cloud metadata service. Every address a name resolves to
is checked before a connection is made, the connection goes to that checked address (a second lookup could answer
differently), redirects are followed by hand with the same check at every step, and nothing that identifies the
engineer is sent: no cookie, no login, no referrer. robots.txt is obeyed: these requests are made by a program."""
import asyncio
import codecs
import ipaddress
import socket
import ssl
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx

AGENT = "automated-agent"              # the name robots.txt rules are matched against
USER_AGENT = f"Mozilla/5.0 (compatible; {AGENT}/1.0; fetches single pages on a person's request)"
MAX_URL = 2000
MAX_BYTES = 5_000_000
MAX_REDIRECTS = 3
TIMEOUT = 20
READABLE = ("text/html", "application/xhtml+xml", "text/plain", "text/markdown", "application/json", "application/xml", "text/xml")
_BINARY = (b"%PDF", b"PK\x03\x04", b"\x7fELF", b"\x1f\x8b", b"\x89PNG", b"GIF8", b"\xff\xd8\xff", b"MZ", b"Rar!", b"7z\xbc\xaf")
_PORTS = {"http": 80, "https": 443}
_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class FetchProblem(Exception):
    """The page could not be fetched; the text is the line the model gets."""

    def __init__(self, why: str) -> None:
        super().__init__(f"web_fetch: {why}")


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
        inner = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if inner is None and ip in _NAT64:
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


def _decoded(body: bytes, charset: str | None) -> str:
    for name in (charset, "utf-8"):
        try:
            if name:
                return body.decode(codecs.lookup(name).name)
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("utf-8", errors="replace")


class Robots:
    """What each site's robots.txt allows, asked once per site and session. A site without one allows everything."""

    def __init__(self) -> None:
        self._rules: dict[str, RobotFileParser | None] = {}

    async def allows(self, url: str, get) -> bool:
        parts = urlsplit(url)
        site = f"{parts.scheme}://{parts.netloc}"
        if site not in self._rules:
            try:
                page = await get(site + "/robots.txt")
            except FetchProblem:
                self._rules[site] = None
            else:
                rules = RobotFileParser()
                rules.parse(page.text.splitlines())
                self._rules[site] = rules
        rules = self._rules[site]
        return rules is None or rules.can_fetch(AGENT, url)


async def fetch(url: str, *, client: httpx.AsyncClient | None = None, resolver=None, robots: Robots | None = None,
                never: tuple[str, ...] = (), timeout: float = TIMEOUT, max_bytes: int = MAX_BYTES) -> Page:
    """The page at `url`. `never`: host names that are not pages (the search server). Raises FetchProblem."""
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
            named = urlunsplit((scheme, host if ":" not in host else f"[{host.strip('[]')}]", parts.path or "/", parts.query, ""))
            if ask_robots and robots is not None and not await robots.allows(named, get):
                raise FetchProblem("robots.txt disallows fetching this page")
            pinned = addresses[0] if ":" not in addresses[0] else f"[{addresses[0]}]"
            target = urlunsplit((scheme, pinned, parts.path or "/", parts.query, ""))
            try:
                async with client.stream("GET", target, follow_redirects=False, timeout=timeout, extensions={"sni_hostname": host},
                                         headers={"Host": host, "User-Agent": USER_AGENT,
                                                  "Accept": "text/html,text/plain,application/json;q=0.9,*/*;q=0.1"}) as response:
                    client.cookies.clear()
                    if response.status_code in (301, 302, 303, 307, 308) and response.headers.get("location"):
                        address = urljoin(named, response.headers["location"])
                        continue
                    if response.status_code != 200:
                        raise FetchProblem(f"the site answered with status {response.status_code}")
                    declared = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if declared and declared not in READABLE:
                        raise FetchProblem(f"unsupported type {declared[:60]}")
                    body = b""
                    async for piece in response.aiter_bytes():
                        body += piece
                        if len(body) > max_bytes:
                            raise FetchProblem(f"too large (>{max_bytes // 1_000_000} MB)")
                    charset = response.charset_encoding
            except httpx.HTTPError as error:
                cause, bad_certificate = error, False
                while cause is not None and not bad_certificate:
                    bad_certificate = isinstance(cause, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(cause)
                    cause = cause.__cause__ or cause.__context__
                if bad_certificate:               # never asked again without the check
                    raise FetchProblem("the site's certificate is not valid; the page was not read") from None
                raise FetchProblem("site not reachable") from None
            if body.startswith(_BINARY) or b"\x00" in body[:2048]:
                raise FetchProblem("unsupported type (the content is not text)")
            return Page(named, declared or "text/html", _decoded(body, charset))
        raise FetchProblem(f"too many redirects (more than {MAX_REDIRECTS})")

    try:
        async with asyncio.timeout(timeout):
            return await get(url, ask_robots=True)
    except TimeoutError:
        raise FetchProblem(f"the site did not answer in {timeout:g} s") from None
    finally:
        if own:
            await client.aclose()

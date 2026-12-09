"""What a search query may not carry unasked. A query goes to a search engine on the public internet, so before it
is sent it is looked at for things that describe this machine or this job rather than a public question: keys, IP
addresses, the machine's and the engineer's names, home paths, internal host names, random-looking strings, and
lines copied from files or command output. A find is not a ban: the engineer is shown the query and its reason and
decides; without a terminal the query is not sent."""
import getpass
import ipaddress
import math
import re
import socket
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from vigil.web.clean import sanitise

SUFFIXES = (".lan", ".local", ".internal", ".intranet", ".corp", ".home.arpa")
MIN_NAME = 4               # shorter host or user names ("pc", "al") are ordinary words too often
COPIED = 40                # characters in a row shared with a file or command output
RANDOM = 20                # letters and digits in a row that may be a secret
_KEYS = re.compile(r"AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
                   r"|glpat-[A-Za-z0-9_-]{16,}|xox[abprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,}"
                   r"|eyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.|-----BEGIN [A-Z ]*-----")
_V4 = re.compile(r"(?<![\d.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?!\d|\.\d)")
_HOME = re.compile(r"(?:/home|/Users)/[\w.-]+")
_RUN = re.compile(rf"[A-Za-z0-9]{{{RANDOM},}}")
_BREAKS = re.compile(r"[\s,;()<>\"']+")


def _entropy(text: str) -> float:
    return -sum(n / len(text) * math.log2(n / len(text)) for n in Counter(text).values())


def _word(name: str) -> re.Pattern:
    return re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])", re.IGNORECASE)


@dataclass(frozen=True)
class Guard:
    hostname: str = ""
    username: str = ""
    home: str = ""
    suffixes: tuple[str, ...] = SUFFIXES

    @classmethod
    def here(cls, suffixes: tuple[str, ...] = SUFFIXES) -> "Guard":
        try:
            user = getpass.getuser()
        except (KeyError, OSError):
            user = ""
        return cls(hostname=socket.gethostname(), username=user, home=str(Path.home()), suffixes=suffixes)

    def problem(self, query: str, seen=()) -> str | None:
        """What kind of private-looking content the query holds, or None. `seen`: texts of this session's files and
        command output."""
        if sanitise(query) != query:                       # what nobody sees in the question could be anything
            return "invisible characters"
        if _KEYS.search(query):
            return "a key or token"
        if any(all(int(part) <= 255 for part in found) for found in _V4.findall(query)) or self._v6(query):
            return "an IP address"
        if _HOME.search(query) or len(self.home) > 1 and self.home in query:
            return "a path under a home folder"
        if len(self.hostname) >= MIN_NAME and _word(self.hostname).search(query):
            return "this machine's host name"
        if len(self.username) >= MIN_NAME and _word(self.username).search(query):
            return "your user name"
        if any(re.search(rf"[\w-]{re.escape(suffix)}(?![\w-])", query, re.IGNORECASE) for suffix in self.suffixes if suffix):
            return "an internal host name"
        for run in _RUN.findall(query):
            digits = sum(c.isdigit() for c in run)
            if digits >= 4 and len(run) - digits >= 4 and _entropy(run) >= 3.2:
                return "a long random-looking string"
        if self._copied(query, seen):
            return "a line copied from a file or command output"
        return None

    @staticmethod
    def _v6(query: str) -> bool:
        for token in _BREAKS.split(query):
            token = token.strip("[].").split("%")[0].split("/")[0]
            if token.count(":") >= 2:
                try:
                    ipaddress.IPv6Address(token)
                    return True
                except ValueError:
                    pass
        return False

    @staticmethod
    def _copied(query: str, seen) -> bool:
        flat = " ".join(query.split())
        if len(flat) < COPIED:
            return False
        windows = {flat[i:i + COPIED] for i in range(len(flat) - COPIED + 1)}
        for text in seen:
            text = " ".join(str(text).split())
            if any(window in text for window in windows):
                return True
        return False

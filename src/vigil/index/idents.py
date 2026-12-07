"""Exact identifiers found by regular expressions. The keyword index splits them apart (T1003.001 becomes t1003 and
001), so they are kept whole in a table of their own, in lower case."""
import re

_SECURITY_IDS = re.compile(r"\b(?:CVE-\d{4}-\d{4,}|CWE-\d+|CAPEC-\d+|GHSA(?:-[a-z0-9]{4}){3}|T\d{4}(?:\.\d{3})?|TA\d{4}"
                           r"|DS\d{4}|DET\d{4}|AN\d{4}|[MSGC]\d{4})\b", re.IGNORECASE)
_FLAG = re.compile(r"(?<![\w-])--[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\b", re.IGNORECASE)
_ACTION = re.compile(r"\b[a-z0-9][a-z0-9-]*:[A-Z*][A-Za-z0-9*]*\b")                     # iam:PassRole, s3:GetObject
_DOTTED = re.compile(r"\b[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)+\b")                       # a.b.c, securityContext.runAsNonRoot
_CAMEL = re.compile(r"\b[a-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+\b")                            # hostPath, runAsNonRoot
_PASCAL = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b")                           # AssumeRole, NetworkPolicy
_UPPER_SNAKE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")                          # CAP_SYS_ADMIN
_LOWER_SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")                          # ip_forward
_CONTROL = re.compile(r"\b(?:[A-Z]{2,6}\d{2}-BP\d{2}|[A-Z]{2,3}-\d{1,2}|[A-Z][A-Za-z0-9]{1,14}\.\d{1,3})\b")  # SEC01-BP01, DP-3, IAM.6
_FINDING = re.compile(r"\b[A-Z][A-Za-z]+:[A-Za-z0-9]+/[A-Za-z0-9.!-]*[A-Za-z0-9]")       # GuardDuty finding types
_PATH = re.compile(r"(?<![\w.:/~-])(?:/[\w.@+-]+){2,}")                                  # /etc/shadow
_SIMPLE = (_SECURITY_IDS, _FLAG, _ACTION, _CAMEL, _PASCAL, _UPPER_SNAKE, _LOWER_SNAKE, _CONTROL, _FINDING)

MAX_LENGTH = 80
IDENTS_VERSION = 2               # raise when the patterns change: stored documents are processed again


def extract(text: str) -> set[str]:
    found: set[str] = set()
    for pattern in _SIMPLE:
        found.update(m.group(0) for m in pattern.finditer(text))
    for m in _DOTTED.finditer(text):
        parts = m.group(0).split(".")
        if len(parts) >= 3 or any(_CAMEL.fullmatch(p) for p in parts):
            found.add(m.group(0))
    found.update(m.group(0).rstrip(".,;:") for m in _PATH.finditer(text))
    return {token.lower() for token in found if 3 <= len(token) <= MAX_LENGTH}

"""A search query is checked before it leaves the machine: nothing private goes to a search engine unasked."""
import pytest

from vigil.web.guard import Guard

GUARD = Guard(hostname="forge-pc7", username="marta", home="/home/marta", suffixes=(".lan", ".local", ".internal", ".corp.example"))


@pytest.mark.parametrize("query", [
    "trafilatura 2.4.0 changelog",
    "CVE-2026-54018 fixed version open webui",
    "sshd_config KbdInteractiveAuthentication UsePAM",
    "kubernetes 1.34 pod security admission restricted profile",
    "sntrup761x25519-sha512@openssh.com support added in which OpenSSH release",
    "error: externally-managed-environment pip install",
    "what happened at 12:30:45 UTC time format strftime",
    "T1003.001 LSASS memory detection sigma",
    "nginx 1.27 proxy_pass trailing slash",
])
def test_ordinary_queries_pass(query):
    assert GUARD.problem(query) is None


@pytest.mark.parametrize("query, kind", [
    ("AKIAIOSFODNN7EXAMPLE leaked what to do", "a key or token"),
    ("ghp_abcdefghijklmnopqrstuvwxyz0123456789 github", "a key or token"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl decode", "a key or token"),
    ("-----BEGIN OPENSSH PRIVATE KEY----- format", "a key or token"),
    ("who owns 203.0.113.77", "an IP address"),
    ("connection refused 10.8.0.14 port 5432", "an IP address"),
    ("2001:db8::1 reverse dns", "an IP address"),
    ("forge-pc7 kernel panic", "this machine's host name"),
    ("permission denied for user marta", "your user name"),
    ("cannot open /home/marta/projects/app/config.yaml", "a path under a home folder"),
    ("cannot open /home/someone/.ssh/id_ed25519", "a path under a home folder"),
    ("db01.prod.lan connection reset", "an internal host name"),
    ("vault.corp.example sealed", "an internal host name"),
    ("3f2a9c81d4e5b6a7f8091a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f90a1b2c3 malware", "a long random-looking string"),
    ("token Zx8Qw3Er7Ty2Ui9Op4As6Df1Gh5Jk0Lz what is it", "a long random-looking string"),
])
def test_private_looking_content_is_named(query, kind):
    assert GUARD.problem(query) == kind


def test_a_line_copied_from_the_session_is_named():
    seen = ["Dec  1 10:12:01 host sshd[411]: Failed password for invalid user oracle from port 51122 ssh2\nshort line\n"]
    assert GUARD.problem("Failed password for invalid user oracle from port 51122 ssh2 meaning", seen) == "a line copied from a file or command output"
    assert GUARD.problem("sshd Failed password for invalid user meaning", seen) is None


def test_the_guard_of_this_machine_knows_its_own_names():
    import getpass
    import socket
    here = Guard.here()
    assert here.hostname == socket.gethostname() and here.username == getpass.getuser()
    if len(socket.gethostname()) >= 4:
        assert here.problem(f"{socket.gethostname()} is slow") in ("this machine's host name", "your user name", "an internal host name")


def test_short_names_do_not_make_every_query_suspicious():
    guard = Guard(hostname="pc", username="al", home="/home/al")
    assert guard.problem("pc gaming alternatives to wine") is None


def test_a_query_with_invisible_characters_is_asked_about_and_an_address_at_the_end_of_a_sentence_is_seen():
    hidden = "".join(chr(0xE0000 + ord(c)) for c in "AKIAIOSFODNN7EXAMPLE")
    guard = Guard("forge-pc7", "ada", "/home/ada")
    assert guard.problem("openssl 3.4 changelog" + hidden) == "invisible characters"
    assert guard.problem("openssl​ changelog") == "invisible characters"
    assert guard.problem("who owns 10.0.0.5.") == "an IP address" and guard.problem("cve for 192.168.1.10.") == "an IP address"

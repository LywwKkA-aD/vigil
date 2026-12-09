"""The engineer's rules for what the model may do without a question. A rule is "tool" (every call of the tool) or
"tool: pattern" (in a pattern * stands for any text; "git status *" also matches a bare "git status"). There are three
lists: deny (the call is refused), ask (it is shown first), allow (it runs at once); deny beats ask beats allow. In
the auto mode a call that no rule names runs at once, except host commands on a built-in list, which are asked about.

Host commands are taken apart first: "a && b | c" is three commands, and each must be allowed for the line to run
unasked, while one denied or asked-about command is enough to refuse or ask. What stands behind sudo, env, sh -c,
xargs or find -exec is looked at too. A line that cannot be read as plain commands (substitutions, loops, several
lines) is never allowed by a pattern.

This is a convenience with sensible brakes, not a wall: a pattern cannot know what a program does with its arguments,
and a script the model wrote runs as written. The wall is the sandbox (the `run` tool)."""
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path

ALLOW, ASK, DENY = "allow", "ask", "deny"
TOOLS = {"run_host": "command", "run": "command", "write_file": "file_path", "edit_file": "file_path", "web_search": "query"}
_COMMANDS, _FILES = ("run_host", "run"), ("write_file", "edit_file")
AUTO = "the auto mode"


@dataclass(frozen=True)
class Rule:
    tool: str
    pattern: str = ""                 # "": every call of the tool

    def __str__(self) -> str:
        return f"{self.tool}: {self.pattern}" if self.pattern else self.tool


@dataclass(frozen=True)
class Verdict:
    decision: str = ""                # allow | ask | deny, or "": no rule speaks, the tool's own default holds
    why: str = ""                     # for the engineer (ask) and the model (deny)
    built_in: bool = False            # asked about by the auto mode's own list, not by a rule of the engineer


NONE = Verdict()


def parse(text) -> Rule:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'a rule is text like "run_host: git status *" or "web_search", got {text!r}')
    tool, colon, pattern = text.strip().partition(":")
    tool, pattern = tool.strip(), pattern.strip()
    if tool not in TOOLS:
        raise ValueError(f"rule {text!r}: it must begin with one of {', '.join(TOOLS)}")
    if colon and not pattern:
        raise ValueError(f"rule {text!r}: nothing follows the colon; the tool name alone stands for every call of it")
    return Rule(tool, pattern)


def _matches(pattern: str, text: str) -> bool:
    """* is any text, everything else is itself. A pattern ending in " *" also matches without arguments."""
    def whole(p: str) -> bool:
        return re.fullmatch(".*".join(map(re.escape, p.split("*"))), text, re.DOTALL) is not None
    return whole(pattern) or pattern.endswith(" *") and whole(pattern[:-2])


# --- taking a command line apart ------------------------------------------------------------------------------------
class _Op(str):
    """An operator of the shell, as against a quoted word that looks like one."""


class _Dyn(str):
    """A word the shell rewrites before it is used ($x, *, ~, {a,b}): what it will be is not known here."""


_OPERATORS = sorted(("&&", "||", "|&", ";;&", ";;", ";&", "<<<", "<<-", "<<", ">>", "<&", ">&", "<>", ">|", "&>>", "&>", ";", "&", "|",
                     "<", ">", "(", ")"), key=len, reverse=True)
_REDIRECTION = re.compile(r"\d*(>|>>|<|>&|<&|&>|&>>|<>|>\|)")
_SEPARATORS = frozenset({";", "&&", "||", "|", "&", "|&"})
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")
# words that start a shell statement, run text as code or change what a name runs: a line with one of them in the place
# of a command is not a plain list of commands
_STATEMENTS = frozenset("if then else elif fi for while until do done case esac select function ! [[ { } eval source . coproc "
                        "alias unalias trap hash enable mapfile readarray bind complete compopt".split())
_QUIET = frozenset({(">", "/dev/null"), (">>", "/dev/null"), ("&>", "/dev/null"), ("&>>", "/dev/null")})


def _tokens(line: str) -> list[str] | None:
    """The words and operators of a line as bash reads them, or None where this reading would be a guess: a command
    substitution, a comment, a quote that is not closed."""
    out: list[str] = []
    word: list[str] | None = None
    dynamic = False

    def end() -> None:
        nonlocal word, dynamic
        if word is not None:
            text = "".join(word)
            out.append(_Dyn(text) if dynamic and text not in ("[", "]") else text)
        word, dynamic = None, False

    i, n = 0, len(line)
    while i < n:
        c = line[i]
        if c in " \t":
            end()
            i += 1
        elif c == "\\":
            if i + 1 >= n:
                return None
            word = [*(word or []), line[i + 1]]
            i += 2
        elif c == "'":
            close = line.find("'", i + 1)
            if close < 0:
                return None
            word = [*(word or []), line[i + 1:close]]
            i = close + 1
        elif c == '"':
            word = word or []
            i += 1
            while i < n and line[i] != '"':
                if line[i] == "\\" and i + 1 < n and line[i + 1] in '$`"\\':
                    i += 1
                elif line[i] == "`" or line[i] == "$" and line[i + 1:i + 2] == "(":
                    return None
                elif line[i] == "$":
                    dynamic = True
                word.append(line[i])
                i += 1
            if i >= n:
                return None
            i += 1
        elif c == "`" or c == "$" and line[i + 1:i + 2] in ("(", "'", '"'):
            return None                                       # a command substitution, or $'…' with its own escapes
        elif c == "#" and word is None:
            return None                                       # a comment: bash stops reading here
        elif c in ";&|<>()":
            operator = next(op for op in _OPERATORS if line.startswith(op, i))
            fd = ""
            if word is not None and not dynamic and operator[0] in "<>" and "".join(word).isdigit() and line[i - len("".join(word)):i].isdigit():
                fd, word = "".join(word), None                # the 2 of 2>file
            end()
            out.append(_Op(fd + operator))
            i += len(operator)
        else:
            if c in "$*?[{}" or c == "~" and word is None:
                dynamic = True
            word = [*(word or []), c]
            i += 1
    end()
    return out


def _unreadable(word: str) -> bool:
    """A word in the place of a command that does not name the program that will run."""
    return isinstance(word, (_Op, _Dyn)) or word in _STATEMENTS or not word or any(c.isspace() for c in word)


def _command_word(argv: list[str]) -> str | None:
    words, _ = _split(argv)
    return next((word for word in words if isinstance(word, _Dyn) or not _ASSIGNMENT.match(word)), None)


def segments(command) -> list[list[str]] | None:
    """The simple commands of a line, each as its words (quotes removed; redirections stay in place as operators), or
    None when the line is more than a plain list of commands joined by ; && || | &, and so cannot be judged part by
    part."""
    if not isinstance(command, str) or not command.strip():
        return None
    if any(ord(c) < 32 and c != "\t" or ord(c) == 127 for c in command):
        return None
    tokens = _tokens(command)
    if tokens is None:
        return None
    found: list[list[str]] = [[]]
    for n, token in enumerate(tokens):
        if isinstance(token, _Op):
            if token in _SEPARATORS:
                found.append([])
                continue
            if not _REDIRECTION.fullmatch(token) or isinstance((tokens + [_Op("")])[n + 1], _Op):
                return None                                   # a subshell, a here-document, or a redirection to nowhere
        found[-1].append(token)
    found = [argv for argv in found if argv]
    for argv in found:
        first = _command_word(argv)
        if first is not None and _unreadable(first):
            return None
    return found or None


def _split(argv: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """The words of a command without its redirections, and the redirections as (operator, target)."""
    words: list[str] = []
    moved: list[tuple[str, str]] = []
    i = 0
    while i < len(argv):
        if isinstance(argv[i], _Op):
            moved.append((argv[i].lstrip("0123456789"), argv[i + 1] if i + 1 < len(argv) else ""))
            i += 2
            continue
        words.append(argv[i])
        i += 1
    return words, moved


def _harmless(moved: list[tuple[str, str]]) -> bool:
    """Output thrown away or joined to another stream: nothing is written and nothing is read."""
    return all(m in _QUIET or m[0] in (">&", "<&") and m[1].isdigit() for m in moved)


def _writes(moved: list[tuple[str, str]]) -> bool:
    return any(">" in op and (op, target) not in _QUIET and not (op == ">&" and target.isdigit()) for op, target in moved)


class _Opaque(Exception):
    """Part of the line cannot be read as plain commands."""


_WITH_VALUE = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U", "-r", "-t", "--user", "--group", "--host", "--prompt", "--chdir"},
    "doas": {"-u", "-C"}, "env": {"-u", "-C", "--unset", "--chdir"}, "nice": {"-n", "--adjustment"},
    "ionice": {"-c", "-n", "-p", "--class", "--classdata"}, "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "stdbuf": {"-i", "-o", "-e"}, "watch": {"-n", "-d", "--interval"}, "strace": {"-o", "-e", "-p", "-s", "-u", "-E"},
    "ltrace": {"-o", "-e", "-p", "-s", "-u"}, "setsid": set(), "nohup": set(), "time": {"-o", "-f", "--output", "--format"},
    "command": set(), "exec": {"-a"}, "builtin": set(), "chrt": {"-p"}, "taskset": {"-p"}, "runuser": {"-u", "-g", "-G"},
    "xargs": {"-I", "-n", "-P", "-L", "-d", "-a", "-s", "-E", "-i", "--max-args", "--max-procs", "--delimiter", "--arg-file", "--replace"},
    "busybox": set(), "toybox": set(),
}
_POSITIONAL = {"timeout": 1, "chrt": 1, "taskset": 1}         # words of their own before the command they run
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish", "ash"})
_STDIN = frozenset({"-", "/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"})


def _after_options(args: list[str], with_value: set[str], positional: int = 0) -> list[str]:
    i = 0
    while i < len(args) and args[i].startswith("-") and args[i] != "--":
        i += 2 if args[i] in with_value else 1
    if i < len(args) and args[i] == "--":
        i += 1
    return args[i + positional:]


def _script(text: str, depth: int):
    """The commands of a text that a shell is given to run."""
    inner = None if isinstance(text, _Dyn) else segments(text)
    if inner is None:
        raise _Opaque                                         # rewritten before the shell sees it, or more than plain commands
    for part in inner:
        yield from _views(part, depth + 1)


def _views(argv: list[str], depth: int = 0):
    """A command and the commands it runs in turn, behind sudo, env, timeout, sh -c, xargs, find -exec, …: each as
    (its words, its redirections)."""
    if depth > 6:
        raise _Opaque
    words, moved = _split(argv)
    while words and not isinstance(words[0], _Dyn) and _ASSIGNMENT.match(words[0]):
        words = words[1:]
    if not words:
        return
    if _unreadable(words[0]):
        raise _Opaque
    yield words, moved
    name, args = posixpath.basename(words[0]), words[1:]
    if name in _WITH_VALUE:
        rest = _after_options(args, _WITH_VALUE[name], _POSITIONAL.get(name, 0))
        if name == "env":
            if any(re.match(r"-[A-Za-z]*S|--split-string", a) for a in args[:len(args) - len(rest)]):
                raise _Opaque                                 # env -S takes a whole command line in one word
            while rest and "=" in rest[0]:                    # env takes every word with = in it as a setting
                rest = rest[1:]
        if name == "watch" and rest:
            yield from _script(" ".join(rest) if len(rest) > 1 else rest[0], depth)      # watch hands its words to a shell
        else:
            yield from _views(rest, depth + 1)
    elif name in _SHELLS:
        for i, arg in enumerate(args):
            if re.fullmatch(r"-[A-Za-z]*c", arg) and i + 1 < len(args):
                yield from _script(args[i + 1], depth)
                break
    elif name == "find":
        for i, arg in enumerate(args):
            if arg in ("-exec", "-execdir", "-ok", "-okdir"):
                end = next((j for j in range(i + 1, len(args)) if args[j] in (";", "+")), len(args))
                yield from _views(args[i + 1:end], depth + 1)


def _texts(words: list[str]) -> list[str]:
    """How a command is written, for a pattern: as it stands, and with the folder of its program left out."""
    named = [posixpath.basename(words[0]), *words[1:]]
    return list(dict.fromkeys((" ".join(words), " ".join(named))))


# --- the auto mode's own list: host commands that are asked about -----------------------------------------------------
R_PLAIN = "it is not a plain list of commands, so its parts cannot be checked"
R_USER = "it runs as another user"
R_FILES = "it changes or removes files outside the sandbox"
R_WRITE = "it writes a file outside the sandbox"
R_NET = "it can send data to another machine"
R_REPO = "it rewrites or sends the repository, or changes its settings"
R_CLUSTER = "it changes the cluster"
R_CONTAINER = "it changes containers or sends images"
R_INFRA = "it changes the infrastructure"
R_CLOUD = "it changes cloud resources"
R_SYSTEM = "it changes the system"
R_SOFTWARE = "it installs, removes or publishes software"
R_CODE = "it runs code given on the command line or on standard input"
R_UNSEEN = "what it runs comes from standard input, so it cannot be checked"
R_FORGE = "it changes things on GitHub or GitLab"
BUILT_IN = (R_USER, R_FILES, R_NET, R_REPO, R_CLUSTER, R_CONTAINER, R_INFRA, R_CLOUD, R_SYSTEM, R_SOFTWARE, R_CODE, R_UNSEEN, R_FORGE, R_PLAIN)

_ALWAYS = {
    **dict.fromkeys("sudo su doas pkexec runuser".split(), R_USER),
    **dict.fromkeys("rm rmdir unlink shred dd truncate mv cp ln install chmod chown chgrp chattr setfacl tee wipefs mkfs".split(), R_FILES),
    **dict.fromkeys("curl wget nc ncat netcat socat telnet ftp sftp scp rsync ssh ssh-copy-id sshpass mail mailx sendmail ansible "
                    "ansible-playbook salt pdsh pssh".split(), R_NET),
    **dict.fromkeys("kill pkill killall shutdown reboot poweroff halt init telinit mount umount swapon swapoff modprobe rmmod insmod "
                    "useradd userdel usermod groupadd groupdel groupmod passwd chpasswd visudo fdisk sfdisk parted lvremove lvcreate "
                    "vgremove pvremove cryptsetup systemd-run at batch chroot nsenter unshare".split(), R_SYSTEM),
}
# program: (the option words that take a value, what it may do unasked, why the rest is asked about)
_SAFE = {
    "systemctl": ({"-H", "--host", "-M", "--machine", "-t", "--type", "--state", "-p", "--property", "-n", "--lines", "-o", "--output", "--root"},
                  set("status show list-units list-unit-files list-timers list-sockets list-jobs list-dependencies is-active is-enabled "
                      "is-failed cat get-default help show-environment".split()), R_SYSTEM),
    "kubectl": ({"-n", "--namespace", "--context", "--kubeconfig", "-s", "--server", "--cluster", "--user", "--as", "--as-group", "--token",
                 "--request-timeout", "-v", "--cache-dir"},
                set("get describe logs top explain version api-resources api-versions cluster-info diff auth events wait completion help".split()),
                R_CLUSTER),
    "helm": ({"-n", "--namespace", "--kube-context", "--kubeconfig"},
             set("list ls status get history show search template version lint env help completion".split()), R_CLUSTER),
    "docker": ({"-H", "--host", "-c", "--context", "--config", "-l", "--log-level"},
               set("ps images logs inspect version info stats top history diff port events search help".split()), R_CONTAINER),
    "git": ({"-C", "--git-dir", "--work-tree", "--namespace"},
            set("status log diff show blame grep ls-files ls-tree ls-remote rev-parse rev-list describe cat-file shortlog reflog merge-base "
                "name-rev whatchanged fetch add commit branch tag stash version help show-ref for-each-ref count-objects check-ignore var".split()),
            R_REPO),
    "terraform": (set(), set("plan show validate fmt output version providers graph init get help".split()), R_INFRA),
    "pulumi": (set(), set("preview version whoami about help".split()), R_INFRA),
    "apt": (set(), set("list search show info policy depends rdepends changelog madison showpkg pkgnames check help version".split()), R_SOFTWARE),
    "dnf": (set(), set("list search info repolist provides whatprovides repoquery check-update history help".split()), R_SOFTWARE),
    "brew": (set(), set("list search info outdated leaves deps uses doctor config help".split()), R_SOFTWARE),
}
_SAFE.update({"oc": _SAFE["kubectl"], "podman": _SAFE["docker"], "nerdctl": _SAFE["docker"], "tofu": _SAFE["terraform"],
              "apt-get": _SAFE["apt"], "apt-cache": _SAFE["apt"], "yum": _SAFE["dnf"], "zypper": _SAFE["dnf"], "snap": _SAFE["apt"],
              "flatpak": _SAFE["apt"], "apk": _SAFE["apt"]})
_GROUPS = {   # a second word decides: `docker image ls`, `kubectl config view`
    "docker": ({"image", "container", "volume", "network", "system", "compose", "context", "buildx", "manifest"},
               set("ls list inspect ps logs df config images top version show port events".split())),
    "kubectl": ({"config"}, set("view get-contexts current-context get-clusters get-users".split())),
    "helm": ({"repo", "dependency", "plugin"}, {"list", "ls"}),
    "terraform": ({"workspace", "state"}, {"list", "show"}),
}
_GROUPS.update({"oc": _GROUPS["kubectl"], "podman": _GROUPS["docker"], "nerdctl": _GROUPS["docker"], "tofu": _GROUPS["terraform"]})
_INSTALLERS = frozenset("pip pip3 pipx npm pnpm yarn gem cargo go uv poetry conda mamba".split())
_INSTALLS = frozenset("install uninstall add remove rm publish upgrade update login logout link unlink i ci get self global yank owner "
                      "adduser token sync".split())
_CLOUDS = frozenset("aws gcloud az doctl oci hcloud linode-cli".split())
_CHANGES = frozenset("delete create update put cp mv rm sync deploy apply set add remove start stop terminate run exec ssh scp reboot modify "
                     "attach detach revoke authorize associate disassociate invoke publish send import restore reset rotate enable disable "
                     "tag untag login configure mb rb".split())
_FORGES = frozenset({"gh", "glab"})
_LOOKS = frozenset("list view status diff checks search help version".split())
_INLINE = {"perl": {"-e", "-E"}, "ruby": {"-e"}, "node": {"-e", "--eval", "-p", "--print"}, "nodejs": {"-e", "--eval", "-p", "--print"},
           "php": {"-r"}, "lua": {"-e"}, "deno": {"eval"}, "bun": {"-e", "--eval"}, "Rscript": {"-e"}, "pwsh": {"-c", "-Command", "-EncodedCommand"}}
_FIREWALLS = frozenset("iptables ip6tables nft ufw firewall-cmd ebtables arptables ipset".split())
_LISTS = frozenset("-L -S --list --list-rules list status --list-all --list-all-zones --state --get-active-zones --get-default-zone "
                   "-V --version show".split())
_CONTROLS = frozenset("hostnamectl timedatectl localectl loginctl networkctl resolvectl".split())


_AWKS = frozenset({"awk", "gawk", "mawk", "nawk"})
# sed's own commands that write a file (w) or run a program (e), alone or as a flag of s///
_SED_E = re.compile(r"(?:^|[;{}!\s\d$/])[ew]\s+\S|(?:^|[;{\d$])\s*e\s*(?:$|[;}])")
_SED_FLAG = re.compile(r"/[gpiImM0-9]*[ew][gpiImM0-9ew]*\s*(?:$|[;}]|\s+\S)")


def _by_its_words(name: str) -> bool:
    """Whether what this program does is read from its words: with words that are not on the line, nothing is known."""
    return (name in _WITH_VALUE or name in _SHELLS or name in _SAFE or name in _INSTALLERS or name in _CLOUDS or name in _FORGES
            or name in _INLINE or name in _AWKS or name in _FIREWALLS or name in _CONTROLS or bool(re.fullmatch(r"python[\d.]*", name))
            or name in ("pacman", "yay", "paru", "dpkg", "rpm", "sed", "find", "ip", "sysctl", "crontab", "service", "journalctl", "make"))


def _verb(args: list[str], with_value: set[str]) -> tuple[str, str]:
    """The first two words that are not options or the values of options."""
    words, skip = [], False
    for arg in args:
        if skip:
            skip = False
        elif arg.startswith("-"):
            skip = arg in with_value
        else:
            words.append(arg)
    return (words + ["", ""])[0], (words + ["", ""])[1]


def _program_risk(words: list[str]) -> str | None:
    """Why this one command is asked about in the auto mode, or None."""
    name, args = posixpath.basename(words[0]), words[1:]
    plain = [a for a in args if not a.startswith("-")]
    if name in _ALWAYS:
        return _ALWAYS[name]
    if name == "xargs":                                               # the words it adds are not on the line
        inner = _after_options(args, _WITH_VALUE[name])
        return R_UNSEEN if inner and _by_its_words(posixpath.basename(inner[0])) else None
    if name == "parallel":
        return R_UNSEEN
    if name.startswith("mkfs."):
        return R_FILES
    if name in _SAFE:
        with_value, safe, why = _SAFE[name]
        if name == "git" and any(a == "-c" or a.startswith(("--config-env", "--exec-path")) for a in args):
            return R_REPO                                             # a setting given on the line can name a program to run
        verb, second = _verb(args, with_value)
        groups, looks = _GROUPS.get(name, (set(), set()))
        if verb in groups:
            return None if second in looks else why
        return None if verb in safe or not verb else why
    if name in _INSTALLERS:
        return R_SOFTWARE if set(plain[:2]) & _INSTALLS else None
    if name in ("pacman", "yay", "paru"):
        return None if args and args[0].startswith(("-Q", "-Ss", "-Si", "-Sl", "-F", "-V", "-h")) else R_SOFTWARE
    if name in ("dpkg", "rpm"):
        looks = {"-l", "-L", "-s", "-S", "-p", "-c", "-I", "--list", "--listfiles", "--status", "--search", "--print-avail", "--get-selections",
                 "--version", "--contents", "--info", "--query", "-V", "--verify"}
        return None if any(a in looks or name == "rpm" and a.startswith("-q") for a in args) else R_SOFTWARE
    if name in _CLOUDS:
        return R_CLOUD if {word.split("-")[0] for word in plain} & _CHANGES else None
    if name in _FORGES:
        return None if set(plain[:2]) & _LOOKS or not plain else R_FORGE
    if re.fullmatch(r"python[\d.]*", name):
        if "-m" in args and args[args.index("-m") + 1:args.index("-m") + 2] == ["pip"]:
            return _program_risk(["pip", *args[args.index("-m") + 2:]])
        return R_CODE if "-c" in args or set(args) & _STDIN or not plain and "-m" not in args else None
    if name in _INLINE:
        return R_CODE if set(args) & (_INLINE[name] | _STDIN) or not plain else None
    if name in _SHELLS:                                               # a shell without a script reads its commands from a pipe
        return R_CODE if not plain or set(args) & _STDIN or any(re.fullmatch(r"-[A-Za-z]*s[A-Za-z]*", a) for a in args) else None
    if name in _AWKS:
        if any("system(" in a or "getline" in a or '| "' in a or "|\"" in a for a in args):
            return R_CODE
        return R_WRITE if any(re.search(r"\bprintf?\b[^;}\n]*>", a) for a in args) else None
    if name == "sed":
        if any(re.match(r"-[A-Za-z]*i", a) or a.startswith("--in-place") for a in args):
            return R_FILES
        return R_CODE if any(_SED_E.search(a) or _SED_FLAG.search(a) for a in args if not a.startswith("-")) else None
    if name == "find":
        return R_FILES if set(args) & {"-delete", "-fprint", "-fprint0", "-fprintf", "-fls"} else None
    if name == "ip":
        return R_SYSTEM if set(plain) & set("add del delete set flush replace change append prepend restore exec".split()) else None
    if name == "sysctl":
        return R_SYSTEM if set(args) & {"-w", "--write", "-p", "--load", "--system"} or any("=" in a for a in args) else None
    if name in _FIREWALLS:
        return None if set(args) & _LISTS else R_SYSTEM
    if name == "crontab":
        return None if "-l" in args and "-r" not in args else R_SYSTEM
    if name == "service":
        return None if plain[1:2] == ["status"] or "--status-all" in args else R_SYSTEM
    if name == "journalctl":
        return R_SYSTEM if any(a.startswith(("--vacuum", "--rotate", "--flush", "--sync")) for a in args) else None
    if name in _CONTROLS:
        return None if (plain[:1] or [""])[0] in ("", "status", "show", "list", "list-sessions", "list-users", "list-seats", "query", "statistics") else R_SYSTEM
    return None


def _segment_risk(argv: list[str]) -> str | None:
    if _writes(_split(argv)[1]):                                      # also where no command stands: `> file` alone makes the file
        return R_WRITE
    try:
        for words, moved in _views(argv):
            if _writes(moved):
                return R_WRITE
            if why := _program_risk(words):
                return why
    except _Opaque:
        return R_PLAIN
    return None


def risk(command) -> str | None:
    """Why the auto mode asks about this host command, or None when it runs it at once."""
    parts = segments(command)
    if parts is None:
        return R_PLAIN
    return next((why for why in map(_segment_risk, parts) if why), None)


# --- the rules ----------------------------------------------------------------------------------------------------------
class Rules:
    def __init__(self, allow=(), ask=(), deny=(), auto: bool = False) -> None:
        self.auto = bool(auto)
        self._lists = {DENY: [parse(r) for r in deny], ASK: [parse(r) for r in ask], ALLOW: [parse(r) for r in allow]}

    @classmethod
    def of(cls, cfg) -> "Rules":
        return cls(cfg.allow, cfg.ask, cfg.deny, cfg.auto)

    @property
    def active(self) -> bool:
        return self.auto or any(self._lists.values())

    def mentions(self, tool: str, *kinds: str) -> bool:
        """Whether a rule of these kinds (any kind by default) or the auto mode can decide a call of this tool."""
        kinds = kinds or (DENY, ASK, ALLOW)
        return any(r.tool == tool for kind in kinds for r in self._lists[kind]) or \
            self.auto and ALLOW in kinds and tool in ("run_host", "web_search")

    def _for(self, kind: str, tool: str) -> list[Rule]:
        return [r for r in self._lists[kind] if r.tool == tool]

    def _first(self, kind: str, tool: str, texts: list[str]) -> Rule | None:
        return next((r for r in self._for(kind, tool) if not r.pattern or any(_matches(r.pattern, t) for t in texts)), None)

    def verdict(self, tool: str, args, workspace: Path | None = None) -> Verdict:
        key = TOOLS.get(tool)
        value = args.get(key) if key and isinstance(args, dict) else None
        if not isinstance(value, str):
            return NONE                                               # not a call these rules can read: never unasked
        if tool in _COMMANDS:
            return self._command(tool, value)
        fold = str
        if tool in _FILES:
            root = str(workspace).rstrip("/") if workspace is not None else None
            if root and (value == root or value.startswith(root + "/")):
                value = value[len(root):]
            path = posixpath.normpath("/" + value.lstrip("/"))
            texts = [path]

            def fits(rule: Rule) -> bool:
                return not rule.pattern or _matches(rule.pattern if rule.pattern.startswith("/") else "*/" + rule.pattern, path)
        else:
            fold = str.casefold
            texts = [" ".join(value.split()).casefold()]

            def fits(rule: Rule) -> bool:
                return not rule.pattern or _matches(fold(rule.pattern), texts[0])
        for kind in (DENY, ASK, ALLOW):
            if rule := next((r for r in self._for(kind, tool) if fits(r)), None):
                return Verdict(kind, _WHY[kind].format(rule=rule))
        return Verdict(ALLOW, AUTO) if self.auto and tool == "web_search" else NONE

    def _command(self, tool: str, command: str) -> Verdict:
        parts = segments(command)
        texts, opaque = [command.strip()], parts is None
        for argv in parts or []:
            try:
                for words, _ in _views(argv):
                    texts += _texts(words)
            except _Opaque:
                opaque = True
        for kind in (DENY, ASK):
            if rule := self._first(kind, tool, texts):
                return Verdict(kind, _WHY[kind].format(rule=rule))
        if tool != "run_host":
            return NONE                                               # a sandboxed command runs unless a rule spoke
        if rule := next((r for r in self._for(ALLOW, tool) if not r.pattern), None):
            return Verdict(ALLOW, str(rule))
        if opaque:
            return Verdict(ASK, R_PLAIN, built_in=True) if self.auto else NONE
        patterns = [r.pattern for r in self._for(ALLOW, tool)]
        for argv in parts or []:
            words, moved = _split(argv)
            if _harmless(moved) and any(_matches(p, " ".join(words)) for p in patterns):
                continue                                              # this command the engineer allowed as it is written
            if not self.auto:
                return NONE
            if why := _segment_risk(argv):
                return Verdict(ASK, why, built_in=True)
        return Verdict(ALLOW, AUTO if self.auto else "your rules allow it")

    def listing(self) -> list[str]:
        """The rules in the order they are tried, for `vigil rules`."""
        lines = ["mode: auto (a call that no rule names runs at once; host commands on the built-in list are asked about)" if self.auto
                 else "mode: default (host commands and web queries are asked about unless a rule allows them)"]
        for kind in (DENY, ASK, ALLOW):
            lines += [f"{kind:<6} {rule}" for rule in self._lists[kind]]
        if not any(self._lists.values()):
            lines.append("no rules of your own (settings: allow, ask, deny)")
        if self.auto:
            lines.append("built in, asked about in the auto mode unless a rule of yours allows it: a host command when "
                         + "; ".join(BUILT_IN))
        return lines


_WHY = {DENY: "your rule denies it ({rule})", ASK: "your rule asks about it ({rule})", ALLOW: "your rule allows it ({rule})"}

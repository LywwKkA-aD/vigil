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
import os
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
    """A word the shell rewrites before it is used ($x, *, ~, {a,b}): what it will be is not known here. `one`: it
    stays one word ("$x", ~); `var`: a variable or a list in braces, which can be anything, not only names of files."""
    one = var = list = False


_OPERATORS = sorted(("&&", "||", "|&", ";;&", ";;", ";&", "<<<", "<<-", "<<", ">>", "<&", ">&", "<>", ">|", "&>>", "&>", ";", "&", "|",
                     "<", ">", "(", ")"), key=len, reverse=True)
_REDIRECTION = re.compile(r"\d*(>|>>|<|>&|<&|&>|&>>|<>|>\|)")
_SEPARATORS = frozenset({";", "&&", "||", "|", "&", "|&"})
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")
# words that start a shell statement, run text as code or change what a name runs: a line with one of them in the place
# of a command is not a plain list of commands
_STATEMENTS = frozenset("if then else elif fi for while until do done case esac select function ! [[ { } eval source . coproc "
                        "alias unalias trap hash enable mapfile readarray bind complete compopt compgen let".split())
_QUIET = frozenset({(">", "/dev/null"), (">>", "/dev/null"), ("&>", "/dev/null"), ("&>>", "/dev/null")})


def _tokens(line: str) -> list[str] | None:
    """The words and operators of a line as bash reads them, or None where this reading would be a guess: a command
    substitution, a comment, a quote that is not closed."""
    out: list[str] = []
    word: list[str] | None = None
    dynamic = splits = var = braces = False

    def end() -> None:
        nonlocal word, dynamic, splits, var, braces
        if word is not None:
            text = "".join(word)
            listed = braces and re.search(r"\{[^{}]*(,|\.\.)[^{}]*\}", text) is not None     # {a,b} and {1..3}; {} and {0} stay as written
            if (dynamic or listed) and text not in ("[", "]"):
                text = _Dyn(text)
                text.one, text.var, text.list = not (splits or listed), var, listed
            out.append(text)
        word, dynamic, splits, var, braces = None, False, False, False, False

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
                    dynamic = var = True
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
            if c in "$*?[" or c == "~" and word is None:
                dynamic = True
                splits = splits or c != "~"
                var = var or c == "$"
            braces = braces or c in "{}"
            word = [*(word or []), c]
            i += 1
    end()
    return out


def _unreadable(word: str) -> bool:
    """A word in the place of a command that does not name the program that will run."""
    return isinstance(word, (_Op, _Dyn)) or word in _STATEMENTS or not word or "{}" in word or any(c.isspace() for c in word)


def _command_word(argv: list[str]) -> str | None:
    words, _ = _split(argv)
    return next((word for word in words if not _ASSIGNMENT.match(word)), None)


def segments(command) -> list[list[str]] | None:
    """The simple commands of a line, each as its words (quotes removed; redirections stay in place as operators), or
    None when the line is more than a plain list of commands joined by ; && || | &, and so cannot be judged part by
    part."""
    if not isinstance(command, str) or not command.strip():
        return None
    if any(ord(c) < 32 and c != "\t" or ord(c) == 127 for c in command) or re.search(r"\$\{[^}]*@[A-Za-z]\}", command):
        return None                                           # several lines, or ${x@P}, which runs what x holds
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


# programs that run the program named in their words: the option words that take a value of their own
_WITH_VALUE = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U", "-r", "-t", "--user", "--group", "--host", "--prompt", "--chdir"},
    "doas": {"-u", "-C"}, "env": {"-u", "-C", "--unset", "--chdir"}, "nice": {"-n", "--adjustment"},
    "ionice": {"-c", "-n", "-p", "--class", "--classdata"}, "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "stdbuf": {"-i", "-o", "-e"}, "watch": {"-n", "--interval"}, "strace": {"-o", "-e", "-p", "-s", "-u", "-E"},
    "ltrace": {"-o", "-e", "-p", "-s", "-u"}, "setsid": set(), "nohup": set(), "time": {"-o", "-f", "--output", "--format"},
    "command": set(), "exec": {"-a"}, "builtin": set(), "chrt": {"-p"}, "taskset": {"-p"}, "runuser": {"-u", "-g", "-G"},
    "xargs": {"-I", "-n", "-P", "-L", "-d", "-a", "-s", "-E", "--max-args", "--max-procs", "--max-lines", "--max-chars", "--delimiter",
              "--arg-file"},
    "busybox": set(), "toybox": set(), "flock": {"-w", "--timeout", "-E", "--conflict-exit-code"}, "prlimit": {"-p", "--pid"},
    "setpriv": {"--reuid", "--regid", "--groups", "--inh-caps", "--ambient-caps", "--bounding-set", "--securebits", "--pdeathsig"},
    "unbuffer": set(), "chronic": set(), "fakeroot": set(), "gosu": set(), "su-exec": set(),
}
_POSITIONAL = {"timeout": 1, "chrt": 1, "taskset": 1, "flock": 1, "gosu": 1, "su-exec": 1}      # words of their own before the command
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish", "ash"})
_STDIN = frozenset({"-", "/dev/stdin", "/dev/fd/0", "/proc/self/fd/0"})
# programs that only read or print: a word after them that names another program is a word, not a command
_READERS = frozenset(
    "ls cat head tail less more tac nl wc cut tr column grep egrep fgrep ag ack strings hexdump od base64 jq xmllint "
    "echo printf which type whereis apropos whatis tldr help info pgrep pidof ps top htop lsof netstat id whoami groups getent file "
    "stat du df diff cmp md5sum sha1sum sha256sum sha512sum cksum basename dirname realpath readlink test [ true false : seq sleep "
    "uname uptime free printenv dig host nslookup ping traceroute cd pushd popd pwd export unset set declare typeset local readonly "
    "read wait mkdir touch lsblk lscpu lsmod last w who nproc zcat zgrep".split())
# programs that run a text given to them as a shell would
_TEXT_RUNNERS = frozenset("tmux screen byobu zellij su sg newgrp expect".split())
_TEXT_OPTIONS = frozenset({"-c", "--command", "-e", "--exec", "-x", "--execute"})


def _after_options(args: list[str], with_value: set[str], positional: int = 0) -> tuple[list[str], list[str]]:
    """(the command a wrapper runs, the wrapper's own words before it)."""
    i = 0
    while i < len(args) and args[i].startswith("-") and args[i] != "--":
        i += 2 if args[i] in with_value else 1
    if i < len(args) and args[i] == "--":
        i += 1
    return args[i + positional:], args[:i + positional]


def _script(text: str, depth: int, extra: frozenset):
    """The commands of a text that a shell is given to run."""
    inner = None if isinstance(text, _Dyn) else segments(text)
    if inner is None:
        raise _Opaque                                         # rewritten before the shell sees it, or more than plain commands
    if _sets_variables(inner) and any(isinstance(word, _Dyn) and word.var for part in inner for word in part):
        raise _Opaque                                         # a word made on the spot from a variable the text itself sets
    for part in inner:
        yield from _views(part, depth + 1, extra)


_SETS = frozenset("export declare typeset local readonly read getopts".split())


def _sets_variables(parts: list[list[str]]) -> bool:
    """Whether a line gives a shell variable a value, so that a $word later on it may be anything the line chose."""
    for argv in parts:
        words, _ = _split(argv)
        if words and all(_ASSIGNMENT.match(word) for word in words):
            return True
        if words and (words[0] in _SETS or words[0] == "printf" and any(a.startswith("-v") for a in words[1:])):
            return True
        if any(re.search(r"\$\{[^}]*=", word) for word in words):          # ${x:=value}
            return True
    return False


def _shell_text(args: list[str]) -> str | None:
    """The text a shell is told to run with -c, however its options are written; None when it is given a file or
    nothing."""
    code, i = False, 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            i += 1
            break
        if arg.startswith("--command="):
            return arg.partition("=")[2]
        if arg == "--command":
            code, i = True, i + 1
            break
        if arg in ("-o", "+o", "-O", "+O", "--rcfile", "--init-file"):
            i += 2
        elif arg[:1] in "-+" and len(arg) > 1:
            if isinstance(arg, _Dyn):
                raise _Opaque
            code = code or arg[0] == "-" and not arg.startswith("--") and "c" in arg
            i += 1
        else:
            break
    if not code:
        return None
    if i >= len(args):
        raise _Opaque
    return args[i]


def _named(word: str, extra: frozenset) -> bool:
    """Whether a word names a program that the tables or the engineer's rules say something about."""
    name = posixpath.basename(word)
    return not isinstance(word, _Dyn) and (name in _ALWAYS or name in extra or _by_its_words(name))


def _views(argv: list[str], depth: int = 0, extra: frozenset = frozenset(), scan: bool = True):
    """A command and the commands it runs in turn, behind sudo, env, timeout, sh -c, xargs, find -exec, …: each as
    (its words, its redirections, the settings in front of it). `extra`: programs the engineer's rules name."""
    if depth > 6:
        raise _Opaque
    words, moved = _split(argv)
    settings: list[str] = []
    while words and _ASSIGNMENT.match(words[0]):
        settings, words = [*settings, words[0]], words[1:]
    if not words:
        if settings or moved:
            yield [], moved, settings                         # NAME=value or > file by itself
        return
    if _unreadable(words[0]):
        raise _Opaque
    yield words, moved, settings
    name, args = posixpath.basename(words[0]), words[1:]
    wrapper = name in _WITH_VALUE
    if wrapper:
        rest, own = _after_options(args, _WITH_VALUE[name], _POSITIONAL.get(name, 0))
        if any(isinstance(a, _Dyn) for a in own):
            raise _Opaque                                     # where the command starts depends on a word not known here
        if any(a.startswith("-") for a in own) and any(isinstance(a, _Dyn) and (a.list or a.var and not a.one) for a in rest):
            raise _Opaque                                     # an option may have taken the command's place, and a word that becomes several may be the command
        if name == "env":
            if any(re.match(r"-[A-Za-z]*S|--split-string", a) for a in own):
                raise _Opaque                                 # env -S takes a whole command line in one word
            while rest and "=" in rest[0]:                    # env takes every word with = in it as a setting
                if isinstance(rest[0], _Dyn) and not rest[0].one:
                    raise _Opaque
                rest = rest[1:]
        if name == "watch" and rest:
            yield from _script(" ".join(rest) if len(rest) > 1 else rest[0], depth, extra)       # watch hands its words to a shell
        else:
            yield from _views(rest, depth + 1, extra, scan=False)
    elif name in _SHELLS:
        text = _shell_text(args)
        if text is not None:
            yield from _script(text, depth, extra)
    elif name == "script":                                    # script -c TEXT runs the text in a shell
        for i, arg in enumerate(args):
            if arg.startswith("--command="):
                yield from _script(arg.partition("=")[2], depth, extra)
            elif (arg == "--command" or re.fullmatch(r"-[A-Za-z]*c", arg)) and i + 1 < len(args):
                yield from _script(args[i + 1], depth, extra)
    elif name == "find":
        for i, arg in enumerate(args):
            if arg in ("-exec", "-execdir", "-ok", "-okdir"):
                end = next((j for j in range(i + 1, len(args)) if args[j] in (";", "+")), len(args))
                inner = args[i + 1:end]
                if inner and _by_its_words(posixpath.basename(inner[0])) and any("{}" in a and a != "{}" for a in inner[1:]):
                    raise _Opaque                             # a file's name becomes part of a text that is run
                yield from _views(inner, depth + 1, extra, scan=False)
    if not scan or not wrapper and name not in _TEXT_RUNNERS and (name in _READERS or name in _ALWAYS or _by_its_words(name)):
        return
    # A wrapper whose options are not all in the table, or a program not known here at all, may run what its words
    # name: every word that names a known program is read as the start of a command, and a quoted text as a script
    # where it follows an option like -c or the program is one that runs texts (tmux, su).
    for i, arg in enumerate(args):                            # a guess that cannot be read makes the line one that cannot be read
        if _named(arg, extra):
            yield from _views(args[i:], depth + 1, extra, scan=False)
        elif (not isinstance(arg, _Dyn) and any(c.isspace() for c in arg.strip())
              and (name in _TEXT_RUNNERS or i and (args[i - 1] in _TEXT_OPTIONS or re.fullmatch(r"-[A-Za-z]*c", args[i - 1])))):
            for part in segments(arg) or []:
                first = _command_word(part)
                if first is not None and _named(first, extra):
                    yield from _views(part, depth + 1, extra, scan=False)


def _texts(words: list[str]) -> list[str]:
    """How a command is written, for a pattern: as it stands, and with the folder of its program left out."""
    named = [posixpath.basename(words[0]), *words[1:]]
    return list(dict.fromkeys((" ".join(words), " ".join(named))))


# --- the auto mode's own list: host commands that are asked about -----------------------------------------------------
R_PLAIN = "it is not a plain list of commands, so its parts cannot be checked"
R_UNCHECKED = "it is not a plain list of commands, so your deny and ask rules cannot check its parts"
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
R_ENV = "it sets a variable that changes what programs run"
R_VAR = "a word that decides what it does is made by the shell on the spot, so it cannot be checked"
R_FORGE = "it changes things on GitHub or GitLab"
BUILT_IN = (R_USER, R_FILES, R_NET, R_REPO, R_CLUSTER, R_CONTAINER, R_INFRA, R_CLOUD, R_SYSTEM, R_SOFTWARE, R_CODE, R_UNSEEN, R_ENV,
            R_FORGE, R_VAR, R_PLAIN)

_ALWAYS = {
    **dict.fromkeys("sudo su doas pkexec runuser".split(), R_USER),
    **dict.fromkeys("rm rmdir unlink shred dd truncate mv cp ln install chmod chown chgrp chattr setfacl tee wipefs mkfs".split(), R_FILES),
    **dict.fromkeys("curl wget nc ncat netcat socat telnet ftp sftp scp rsync ssh ssh-copy-id sshpass mail mailx sendmail ansible "
                    "ansible-playbook salt pdsh pssh".split(), R_NET),
    **dict.fromkeys("kill pkill killall shutdown reboot poweroff halt init telinit mount umount swapon swapoff modprobe rmmod insmod "
                    "useradd userdel usermod groupadd groupdel groupmod passwd chpasswd visudo fdisk sfdisk parted lvremove lvcreate "
                    "vgremove pvremove cryptsetup systemd-run at batch chroot nsenter unshare".split(), R_SYSTEM),
    **dict.fromkeys("npx pnpx bunx uvx".split(), R_SOFTWARE), "zip": R_FILES,
    "parallel": R_UNSEEN, "script": R_WRITE,                          # script keeps a copy of the session in a file
}
_HELP = {"-h", "--help", "--version"}
# program: (option words that take a value, option words that take none, what it may do unasked, why the rest is asked
# about). An option in neither list may take the next word as its value, so the command is then asked about.
_SAFE = {
    "systemctl": ({"-H", "--host", "-M", "--machine", "-t", "--type", "--state", "-p", "--property", "-P", "-n", "--lines", "-o", "--output",
                   "--root", "-s", "--signal", "--kill-whom", "--kill-who", "--job-mode", "--what", "--message", "--reboot-argument",
                   "--check-inhibitors", "--boot-loader-entry", "--image", "--preset-mode", "--timestamp"},
                  {"--user", "--system", "--no-pager", "-l", "--full", "-a", "--all", "-q", "--quiet", "--no-legend", "--plain", "-r",
                   "--recursive", "--failed", "--no-block", "--no-wall", "-i", "--no-ask-password", "--global", "--runtime", "--value",
                   "--show-types", "--reverse", "--after", "--before", "--with-dependencies", "-T", "--no-warn"} | _HELP,
                  set("status show list-units list-unit-files list-timers list-sockets list-jobs list-dependencies is-active is-enabled "
                      "is-failed cat get-default help show-environment".split()), R_SYSTEM),
    "kubectl": ({"-n", "--namespace", "--context", "--kubeconfig", "-s", "--server", "--cluster", "--user", "--as", "--as-group", "--as-uid",
                 "--token", "--request-timeout", "-v", "--v", "--cache-dir", "--certificate-authority", "--client-certificate",
                 "--client-key", "--tls-server-name", "--password", "--username", "--profile", "--profile-output", "-o", "--output", "-l",
                 "--selector", "--field-selector", "--sort-by", "-c", "--container", "--tail", "--since"},
                {"--insecure-skip-tls-verify", "--match-server-version", "--warnings-as-errors", "-A", "--all-namespaces", "-w", "--watch",
                 "--show-labels", "--no-headers"} | _HELP,
                set("get describe logs top explain version api-resources api-versions cluster-info diff events wait completion help "
                    "kustomize".split()),
                R_CLUSTER),
    "helm": ({"-n", "--namespace", "--kube-context", "--kubeconfig", "--kube-apiserver", "--kube-as-user", "--kube-as-group", "--kube-ca-file",
              "--kube-token", "--kube-tls-server-name", "--registry-config", "--repository-cache", "--repository-config", "--burst-limit",
              "--qps"}, {"--debug", "--kube-insecure-skip-tls-verify"} | _HELP,
             set("list ls status get history show search template version lint env help completion".split()), R_CLUSTER),
    "docker": ({"-H", "--host", "-c", "--context", "--config", "-l", "--log-level", "--tlscacert", "--tlscert", "--tlskey",
                "-f", "--file", "-p", "--project-name", "--project-directory", "--profile", "--env-file", "--parallel", "--progress", "--ansi"},
               {"-D", "--debug", "--tls", "--tlsverify", "-v", "--dry-run", "--compatibility"} | _HELP,
               set("ps images logs inspect version info stats top history diff port events search help".split()), R_CONTAINER),
    "git": ({"-C", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--attr-source"},
            {"--no-pager", "-p", "--paginate", "-P", "--bare", "--no-replace-objects", "--literal-pathspecs", "--glob-pathspecs",
             "--noglob-pathspecs", "--icase-pathspecs", "--no-optional-locks", "--html-path", "--man-path", "--info-path"} | _HELP,
            set("status log diff show blame grep ls-files ls-tree ls-remote rev-parse rev-list describe cat-file shortlog reflog merge-base "
                "name-rev whatchanged fetch add commit branch tag stash version help show-ref for-each-ref count-objects check-ignore var "
                "cherry config remote worktree submodule".split()),
            R_REPO),
    "terraform": (set(), {"-version", "-help", "-v"} | _HELP, set("plan show validate fmt output version providers graph help".split()), R_INFRA),
    "pulumi": ({"-C", "--cwd", "--color", "-s", "--stack"}, {"--non-interactive", "--emoji"} | _HELP,
               set("preview version whoami about help".split()), R_INFRA),
    "apt": ({"-o", "--option", "-c", "--config-file", "-t", "--target-release"},
            {"-y", "--yes", "-q", "-qq", "--quiet", "-s", "--simulate", "--dry-run", "-V", "-v", "-a", "--installed", "--upgradable",
             "--all-versions"} | _HELP,
            set("list search show info policy depends rdepends changelog madison showpkg pkgnames check help version".split()), R_SOFTWARE),
    "dnf": ({"-c", "--config", "--installroot", "--releasever", "--repo", "--repoid", "--enablerepo", "--disablerepo", "-x", "--exclude"},
            {"-y", "-q", "-C", "--cacheonly", "-v", "--refresh", "--assumeno"} | _HELP,
            set("list search info repolist provides whatprovides repoquery check-update help".split()), R_SOFTWARE),
    "brew": (set(), {"-v", "--verbose", "-q", "--quiet", "-d", "--debug"} | _HELP,
             set("list search info outdated leaves deps uses doctor config help".split()), R_SOFTWARE),
    "gsutil": ({"-o", "-h", "-i", "-u"}, {"-m", "-q", "-d", "-D"} | _HELP, set("ls cat du stat version help hash".split()), R_CLOUD),
}
_SAFE.update({"oc": _SAFE["kubectl"], "podman": _SAFE["docker"], "nerdctl": _SAFE["docker"], "tofu": _SAFE["terraform"],
              "apt-get": _SAFE["apt"], "apt-cache": _SAFE["apt"], "yum": _SAFE["dnf"], "zypper": _SAFE["dnf"], "snap": _SAFE["apt"],
              "flatpak": _SAFE["apt"], "apk": _SAFE["apt"]})
_GROUPS = {   # a second word decides: `docker image ls`, `kubectl config view`
    "docker": ({"image", "container", "volume", "network", "system", "compose", "context", "buildx", "manifest"},
               set("ls list inspect ps logs df config images top version show port events info history".split())),
    "kubectl": ({"config", "auth", "rollout"},
                set("view get-contexts current-context get-clusters get-users can-i whoami status history".split())),
    "helm": ({"repo", "dependency", "plugin"}, {"list", "ls"}),
    "terraform": ({"workspace", "state"}, {"list", "show"}),
    "dnf": ({"history"}, {"list", "info", ""}),
}
_GROUPS.update({"oc": _GROUPS["kubectl"], "podman": _GROUPS["docker"], "nerdctl": _GROUPS["docker"], "tofu": _GROUPS["terraform"],
                "yum": _GROUPS["dnf"]})
_INSTALLERS = frozenset("pip pip3 pipx npm pnpm yarn gem cargo go uv poetry conda mamba bun".split())
_INSTALLS = frozenset("install uninstall add remove rm publish upgrade update login logout link unlink i ci get self global yank owner "
                      "adduser token sync exec init create dlx x set".split())
_AWS_FLAGS = frozenset("--debug --no-verify-ssl --no-paginate --no-sign-request --no-cli-pager --no-cli-auto-prompt --cli-auto-prompt".split())
_CLOUDS = frozenset("aws gcloud az doctl oci hcloud linode-cli".split())
_READS = frozenset("describe list get ls show head help wait view check lookup search query scan select tail filter read info version "
                   "whoami cat du stat".split())
_CHANGES = frozenset("delete create update put cp mv rm sync deploy apply set add remove start stop terminate run exec ssh scp reboot modify "
                     "attach detach revoke authorize associate disassociate invoke publish send import restore reset rotate enable disable "
                     "tag untag login configure mb rb change batch schedule upload patch rsync up register deregister cancel purge release "
                     "allocate copy move promote rollback failover resize scale upgrade grant lock unlock push write execute "
                     "replace rename destroy stop-instances".split())
_FORGES = frozenset({"gh", "glab"})
_LOOKS = frozenset("list view status diff checks search help version".split())
_FORGE_CHANGES = frozenset("merge close create delete edit comment review reopen ready sync fork set add remove rerun cancel dispatch enable "
                           "disable upload push lock unlock transfer rename archive unarchive approve apply import deploy revert".split())
# programs that take code in a word: (the letters of their short options that do, the long options that do)
_INLINE = {"perl": ("eE", set()), "ruby": ("e", set()), "node": ("ep", {"--eval", "--print"}), "nodejs": ("ep", {"--eval", "--print"}),
           "php": ("rBRE", set()), "lua": ("e", set()), "deno": ("", {"eval"}), "bun": ("e", {"--eval"}), "Rscript": ("e", set()),
           "pwsh": ("cCeE", set())}
_FIREWALLS = frozenset("iptables ip6tables nft ufw firewall-cmd ebtables arptables ipset".split())
_LISTS = frozenset("-L -S --list --list-rules list status --list-all --list-all-zones --state --get-active-zones --get-default-zone "
                   "-V --version show".split())
_FIREWALL_CHANGES = frozenset("flush delete add insert replace create rename destroy reset enable disable allow deny reject limit reload "
                              "restore save swap".split())
_CONTROLS = frozenset("hostnamectl timedatectl localectl loginctl networkctl resolvectl".split())
_AWKS = frozenset({"awk", "gawk", "mawk", "nawk"})
_PACKERS = frozenset("gzip gunzip bzip2 bunzip2 xz unxz zstd unzstd lz4".split())
_PROXIES = frozenset("HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY".split())
_BUILTINS = frozenset("test [ printf read unset wait getopts declare typeset local export readonly".split())
_SETTERS = frozenset("export declare typeset local readonly env".split())
# variables that make a program, or the shell itself, run other code than it would
_SETTINGS = frozenset("BASH_ENV ENV PS0 PS1 PS4 PROMPT_COMMAND SHELLOPTS BASHOPTS IFS PATH CDPATH GLOBIGNORE HOME XDG_CONFIG_HOME "
                      "PYTHONSTARTUP PYTHONPATH PYTHONHOME PYTHONINSPECT PERL5OPT PERL5LIB PERL5DB RUBYOPT RUBYLIB NODE_OPTIONS NODE_PATH "
                      "EDITOR VISUAL PAGER MANPAGER LESSOPEN LESSCLOSE SSH_ASKPASS SUDO_ASKPASS BROWSER DOCKER_HOST JAVA_TOOL_OPTIONS "
                      "_JAVA_OPTIONS RIPGREP_CONFIG_PATH".split())
_SETTING_FAMILIES = ("GIT_", "LD_", "DYLD_", "BASH_FUNC_", "npm_config_")


def _setting_risk(word: str) -> str | None:
    """Why a NAME=value in front of a command, or by itself, is asked about."""
    name, equals, value = word.partition("=")
    name = name.rstrip("+")
    if not equals:
        return None
    if name.upper() in _PROXIES:
        return R_NET                                          # what the program sends then goes by way of another machine
    if name in _SETTINGS or name.startswith(_SETTING_FAMILIES):
        return R_ENV
    return R_CODE if "$(" in value or "`" in value else None  # text that a shell runs when the variable is used in some places


def _by_its_words(name: str) -> bool:
    """Whether what this program does is read from its words: with words that are not on the line, nothing is known."""
    return (name in _WITH_VALUE or name in _SHELLS or name in _SAFE or name in _INSTALLERS or name in _CLOUDS or name in _FORGES
            or name in _INLINE or name in _AWKS or name in _FIREWALLS or name in _CONTROLS or bool(re.fullmatch(r"(python|pip)[\d.]*", name))
            or name in _PACKERS
            or name in ("pacman", "yay", "paru", "dpkg", "rpm", "sed", "find", "ip", "sysctl", "crontab", "service", "journalctl", "make",
                        "xargs", "tar", "rg", "unzip", "uniq", "sort", "date", "hostname", "dmesg", "yq", "xxd", "tree", "ss", "man"))


def _abbrev(arg: str, *names: str) -> bool:
    """Whether a long option is one of these, written out or cut short as getopt allows."""
    key = arg.partition("=")[0]
    return key.startswith("--") and len(key) > 2 and any(name.startswith(key) for name in names)


def _short(args: list[str]) -> set[str]:
    """The letters of the short options."""
    return set("".join(a[1:] for a in args if a.startswith("-") and not a.startswith("--")))


def _own_words(args: list[str]) -> list[str]:
    """The words that are surely not the value of an option: those that do not follow an option without = in it."""
    found, after_option = [], False
    for arg in args:
        if arg.startswith("-") and len(arg) > 1:
            after_option = "=" not in arg
            continue
        if not after_option:
            found.append(arg)
        after_option = False
    return found


def _verb(args: list[str], with_value: set[str], flags: set[str]) -> tuple[str, str, bool, bool]:
    """The first two words that are not options or the values of options, and for each whether that is certain: an
    option the table does not know may take the next word as its value, and a rewritten word may be anything."""
    words: list[str] = []
    sure: list[bool] = []
    certain, skip = True, False
    for arg in args:
        if len(words) == 2:
            break
        if skip:                                              # the value of an option: one word, whatever it holds, changes nothing
            skip, certain = False, certain and not (isinstance(arg, _Dyn) and not arg.one)
            continue
        if isinstance(arg, _Dyn) and (arg.var or arg.list):
            certain = False
        if arg.startswith("-") and len(arg) > 1:
            short = not arg.startswith("--")
            if arg in with_value:
                skip = True
            elif "=" in arg or arg in flags or short and all("-" + c in flags for c in arg[1:]):
                pass
            elif not (short and len(arg) > 2 and arg[:2] in with_value):          # -nprod: the value is in the same word
                certain = False
        else:
            words.append(arg)
            sure.append(certain)
    return (words + ["", ""])[0], (words + ["", ""])[1], (sure + [certain, certain])[0], (sure + [certain, certain])[1]


def _first_words(args: list[str], flags: frozenset = frozenset()) -> tuple[list[str], list[str]]:
    """(the words that may be the subcommand, what follows it): a word after an option may be that option's value, so
    the next word is taken too. `flags`: options known to take no value."""
    found, after_option = [], False
    for i, arg in enumerate(args):
        if arg.startswith("-") and len(arg) > 1:
            after_option = "=" not in arg and arg not in flags
            continue
        found.append(arg)
        if not after_option:
            return found, args[i + 1:]
        after_option = False
    return found, []


def _git_risk(verb: str, args: list[str]) -> str | None:
    """What a git command that only looks or adds may still do: run a program, write a file, drop history, call another
    machine."""
    plain = [a for a in args if not a.startswith("-")]
    short = _short(args)
    if any(a.startswith("-O") or _abbrev(a, "--upload-pack", "--receive-pack", "--exec", "--open-files-in-pager", "--ext-diff") for a in args):
        return R_CODE
    if verb == "ls-remote" and "u" in short:
        return R_CODE                                                 # -u names the program to run on the other side
    if any(_abbrev(a, "--output") for a in args):
        return R_WRITE
    if verb in ("fetch", "ls-remote") and any("://" in a or re.match(r"[\w.-]+@[\w.-]+:", a) for a in plain):
        return R_NET
    drops = {"branch": (set("dDmMcCfu"), ("--delete", "--move", "--copy", "--force", "--set-upstream-to", "--unset-upstream",
                                          "--edit-description")),
             "tag": (set("df"), ("--delete", "--force")), "commit": (set(), ("--amend",))}
    if verb in drops and (short & drops[verb][0] or any(_abbrev(a, *drops[verb][1]) for a in args)):
        return R_REPO
    after = "".join(plain[plain.index(verb) + 1:plain.index(verb) + 2]) if verb in plain else ""
    if verb == "stash" and after in ("drop", "clear") or verb == "reflog" and after in ("expire", "delete"):
        return R_REPO
    if verb == "config":                                              # reading a setting is looking; anything else changes one
        reads = set(args) & {"--get", "--get-all", "--get-regexp", "--get-urlmatch", "--list", "-l", "get", "list"}
        return None if reads and not {"set", "unset", "edit", "-e"} & set(args) and not any(
            _abbrev(a, "--unset", "--unset-all", "--add", "--replace-all", "--edit", "--rename-section", "--remove-section") for a in args) else R_REPO
    looks = {"remote": ("", "show", "get-url"), "worktree": ("list",), "submodule": ("", "status", "summary")}
    return R_REPO if verb in looks and after not in looks[verb] else None


def _python_risk(args: list[str]) -> str | None:
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in _STDIN:
            return R_CODE
        if arg.startswith("--") or not arg.startswith("-"):
            if arg.startswith("--"):
                i += 1
                continue
            return None                                               # a script: it runs as written
        letters, i = arg[1:], i + 1
        for k, letter in enumerate(letters, 1):
            if letter == "c":
                return R_CODE
            if letter == "m":
                module, rest = letters[k:] or "".join(args[i:i + 1]), args[i + (0 if letters[k:] else 1):]
                if module == "pip":
                    return _program_risk(["pip", *rest])
                return R_CODE if module in ("timeit", "code", "pdb", "trace", "cProfile", "profile") else \
                    R_NET if module in ("http.server", "smtpd", "ftplib", "telnetlib", "webbrowser") else None
            if letter in "WX":                                        # their value: the rest of the word, or the next word
                i += 0 if letters[k:] else 1
                break
    return R_CODE                                                     # nothing to run on the line: it reads standard input


def _sed_scripts(args: list[str]) -> tuple[list[str], bool, bool]:
    """(the script texts sed is given on the line, whether it rewrites its files, whether its script comes from
    standard input). Long options are taken cut short too, as sed takes them."""
    scripts, files, explicit, in_place, piped, i = [], [], False, False, False, 0
    while i < len(args):
        arg = args[i]
        i += 1
        if arg == "--":
            files += args[i:]
            break
        if arg.startswith("--"):
            key, equals, value = arg.partition("=")
            if _abbrev(key, "--in-place"):
                in_place = True
            elif _abbrev(key, "--expression", "--file") and key != "--f":
                explicit, value = True, value if equals else "".join(args[i:i + 1])
                if _abbrev(key, "--expression"):
                    scripts.append(value)
                piped = piped or _abbrev(key, "--file") and value in _STDIN
                i += 0 if equals else 1
            elif _abbrev(key, "--line-length") and len(key) > 3 and not equals:
                i += 1
        elif arg.startswith("-") and len(arg) > 1:
            for k, letter in enumerate(arg[1:], 2):
                if letter == "i":
                    in_place = True
                    break                                             # what follows in the word is the suffix of the copy
                if letter in "efl":
                    explicit, value = explicit or letter in "ef", arg[k:] or "".join(args[i:i + 1])
                    if letter == "e":
                        scripts.append(value)
                    piped = piped or letter == "f" and value in _STDIN
                    i += 0 if arg[k:] else 1
                    break
        else:
            files.append(arg)
    if not explicit and files:
        scripts.append(files[0])
    return scripts, in_place, piped


def _sed_risk(script: str, made: bool = False) -> str | None:
    """Why a sed script is asked about: it writes a file (w, W, the w flag of s) or runs a program (e, the e flag). It
    is read as sed reads it; where this reading loses its way, the script is asked about."""
    if made:                                                          # a variable stands for some text: the commands around it are read
        script = re.sub(r"\$\{[^}]*\}|\$[A-Za-z_]\w*", "1", script)
    n = len(script)

    def closing(at: int) -> int:
        """`at` is at an opening delimiter: where the same character closes the part, or -1."""
        mark, at = script[at], at + 1
        while at < n and script[at] != mark:
            at += 2 if script[at] == "\\" else 1
        return at if at < n else -1

    def address(at: int) -> int:
        if at < n and script[at].isdigit():
            while at < n and script[at].isdigit():
                at += 1
        elif at < n and script[at] == "$":
            at += 1
        elif at < n and (script[at] == "/" or script[at] == "\\" and at + 1 < n):
            at = closing(at if script[at] == "/" else at + 1)
            if at < 0:
                return -1
            at += 1
            while at < n and script[at] in "IM":
                at += 1
        return at

    i = 0
    while i < n:
        if script[i] in " \t\n;}":
            i += 1
            continue
        if script[i] == "#":
            return None
        start, i = i, address(i)
        if i < 0:
            return R_CODE
        if i > start:
            if i < n and script[i] == "~":
                i = address(i + 1)
            while i < n and script[i] in " \t":
                i += 1
            if i < n and script[i] == ",":
                i += 1
                while i < n and script[i] in " \t+~":
                    i += 1
                i = address(i)
                if i < 0:
                    return R_CODE
            while i < n and script[i] in " \t!":
                i += 1
        if i >= n:
            return R_CODE
        command, i = script[i], i + 1
        if command in "wW":
            return R_WRITE
        if command == "e":
            return R_CODE
        if command in "sy":
            if i >= n:
                return R_CODE
            middle = closing(i)
            end = closing(middle) if middle >= 0 and script[middle] == script[i] else -1
            if end < 0:
                return R_CODE
            i = end + 1
            while command == "s" and i < n and script[i] not in ";}":
                if script[i] == "w":
                    return R_WRITE
                if script[i] not in "gpiImM0123456789 \t":
                    return R_CODE                                     # the e flag, or a flag not known here
                i += 1
        elif command in "aicrR":
            return None                                               # the rest of the line is text, or the name of a file to read
        elif command in "btT:v":
            while i < n and script[i] not in ";}":
                i += 1
        elif command in "qQlL":
            while i < n and (script[i].isdigit() or script[i] in " \t"):
                i += 1
        elif command not in "{dDgGhHnNpPxz=F":
            return R_CODE
    return None


def _program_risk(words: list[str], sets: bool = False) -> str | None:
    """Why this one command is asked about in the auto mode, or None. `sets`: the line gives shell variables a value."""
    name, args = posixpath.basename(words[0]), words[1:]
    plain = [a for a in args if not a.startswith("-")]
    short = _short(args)
    if name in _ALWAYS:
        return _ALWAYS[name]
    if name.startswith("mkfs."):
        return R_FILES
    if name in _BUILTINS and any("$(" in a or "`" in a for a in args):
        return R_CODE                                                 # a name with [$(…)] in it is worked out, and that runs it
    if name in _SETTERS:
        if why := next((why for why in map(_setting_risk, args) if why), None):
            return why
    if name == "xargs":                                               # the words it adds are not on the line
        inner, _ = _after_options(args, _WITH_VALUE[name])
        return R_UNSEEN if any(_by_its_words(posixpath.basename(a)) for a in inner[:1] + [a for a in args if not a.startswith("-")]) else None
    if _by_its_words(name) and name not in _WITH_VALUE and any(isinstance(a, _Dyn) and (a.list or sets and a.var) for a in args):
        return R_VAR                                                  # a list in braces, or a variable the line itself sets
    if name in _SAFE:
        with_value, flags, safe, why = _SAFE[name]
        if name == "git" and any(a == "-c" or a.startswith(("--config-env", "--exec-path")) or re.match(r"-c.+=", a) for a in args):
            return R_REPO                                             # a setting given on the line can name a program to run
        if name in ("kubectl", "oc", "helm") and any(a in ("-s", "--server", "--kube-apiserver") or a.startswith(
                ("--server=", "--kube-apiserver=", "--insecure-skip-tls-verify", "--kube-insecure-skip-tls-verify")) for a in args):
            return R_NET                                              # the login for the cluster goes to the server named here
        verb, second, sure, sure_second = _verb(args, with_value, flags)
        groups, looks = _GROUPS.get(name, (set(), set()))
        if not sure:
            return why
        if verb in groups:
            return None if sure_second and second in looks else why
        if verb and verb not in safe:
            return why
        if name == "git":
            return _git_risk(verb, args)
        if verb == "fmt" and name in ("terraform", "tofu"):
            return None if any(a.lstrip("-") in ("check", "write=false") for a in args) else R_FILES
        return None
    if name in _INSTALLERS or re.fullmatch(r"pip[\d.]*", name):
        first, rest = _first_words(args)
        if not first and name in ("yarn", "pnpm", "bun") or name == "pipx" and first[-1:] != ["list"] or name == "go" and any("@" in a for a in plain):
            return R_SOFTWARE                                         # installs what the project names, or fetches a program and runs it
        return R_SOFTWARE if set(first + _first_words(rest)[0]) & _INSTALLS else None
    if name in ("pacman", "yay", "paru"):
        return None if args and args[0].startswith(("-Q", "-Ss", "-Si", "-Sl", "-F", "-V", "-h")) else R_SOFTWARE
    if name in ("dpkg", "rpm"):
        looks = {"-l", "-L", "-s", "-S", "-p", "-c", "-I", "--list", "--listfiles", "--status", "--search", "--print-avail", "--get-selections",
                 "--version", "--contents", "--info", "--query", "-V", "--verify"}
        return None if any(a in looks or name == "rpm" and a.startswith("-q") for a in args) else R_SOFTWARE
    if name == "aws":                                                 # aws SERVICE OPERATION: the operation must be one that reads
        operation = _first_words(_first_words(args, _AWS_FLAGS)[1], _AWS_FLAGS)[0]
        return None if not plain or operation and all(o.split("-")[0] in _READS for o in operation) else R_CLOUD
    if name in _CLOUDS:                                               # the first word that says what is done must be one that reads
        said = next((w for w in _own_words(args) if w in _READS or w.split("-")[0] in _READS | _CHANGES), None)
        return None if not plain or said is not None and said.split("-")[0] in _READS else R_CLOUD
    if name in _FORGES:
        own = _own_words(args)
        if own[:1] == ["api"]:                                        # a plain request reads; a method or a field makes it a change
            return R_FORGE if short & set("XfF") or any(_abbrev(a, "--method", "--field", "--raw-field", "--input") for a in args) else None
        if set(plain) & _FORGE_CHANGES or {"workflow", "run"} <= set(plain):
            return R_FORGE
        return None if set(own) & _LOOKS or not plain else R_FORGE
    if re.fullmatch(r"python[\d.]*", name):
        return _python_risk(args)
    if name in _INLINE:
        letters, long = _INLINE[name]
        inline = any(a in long or a.startswith("-") and not a.startswith("--") and set(a[1:]) & set(letters) for a in args)
        return R_CODE if inline or set(args) & _STDIN or not plain else None
    if name in _SHELLS:                                               # a shell without a script reads its commands from a pipe
        return R_CODE if not plain or set(args) & _STDIN or any(re.fullmatch(r"-[A-Za-z]*s[A-Za-z]*", a) for a in args) else None
    if name in _AWKS:
        texts, skip = [], ""
        for arg in args:
            if skip:
                if skip == "file" and arg in _STDIN:
                    return R_CODE                                     # the program comes from standard input
                skip = ""
            elif arg in ("-F", "-v", "--field-separator", "--assign"):
                skip = "value"
            elif arg == "-f" or _abbrev(arg, "--file") and "=" not in arg:
                skip = "file"
            elif arg.startswith("-f") and not arg.startswith("--") or _abbrev(arg, "--file"):
                if arg.partition("=")[2] in _STDIN or arg[2:] in _STDIN:
                    return R_CODE
            elif arg.startswith("-i") or _abbrev(arg, "--include"):
                return R_FILES                                        # gawk -i inplace rewrites its files
            elif not arg.startswith(("-F", "-v")):
                texts.append(arg)
        # outside its strings and its /patterns/, a | is a pipe to a program
        bare = [re.sub(r"(^|[(,~{;!&|])(\s*)/(?:\\.|[^/\\\n])+/", r"\1\2//", re.sub(r'"(?:\\.|[^"\\])*"', '""', t)) for t in texts]
        if any(re.search(r"system\s*\(|getline|@\w+\s*\(", t) for t in texts) or any(re.search(r"(?<!\|)\|&?(?!\|)", t) for t in bare):
            return R_CODE
        for text in bare:                                             # and outside brackets, a > after print names a file
            while re.search(r"\([^()]*\)", text):
                text = re.sub(r"\([^()]*\)", "", text)
            if re.search(r"\bprintf?\b[^;}\n]*>", text):
                return R_WRITE
        return None
    if name == "sed":
        scripts, in_place, piped = _sed_scripts(args)
        return R_FILES if in_place else R_CODE if piped else next(
            (why for why in (_sed_risk(text, isinstance(text, _Dyn) and text.var) for text in scripts) if why), None)
    if name == "find":
        return R_FILES if set(args) & {"-delete", "-fprint", "-fprint0", "-fprintf", "-fls"} else None
    if name == "rg":
        return R_CODE if any(_abbrev(a, "--pre", "--pre-glob", "--hostname-bin") for a in args) else None
    if name == "tar":                                                 # only listing an archive is looking
        letters = short | set(args[0] if args and not args[0].startswith("-") else "")
        long = [a.partition("=")[0] for a in args if a.startswith("--")]
        plain_long = {"--list", "--file", "--verbose", "--gzip", "--gunzip", "--bzip2", "--xz", "--zstd", "--lzma", "--wildcards", "--exclude",
                      "--numeric-owner", "--full-time", "--utc"}
        lists = ("t" in letters or "--list" in long) and not letters & set("cxruAdIF")
        return None if lists and all(key in plain_long for key in long) else R_FILES
    if name in _PACKERS:                                              # to standard output, a listing or a test changes no file
        return None if short & set("clt") or not plain or any(_abbrev(a, "--stdout", "--to-stdout", "--list", "--test") for a in args) else R_FILES
    if name == "unzip":
        return None if short & set("ltpZv") else R_FILES
    if name == "uniq":
        files = [a for i, a in enumerate(args) if not a.startswith("-") and (i == 0 or args[i - 1] not in ("-f", "-s", "-w"))]
        return R_WRITE if len(files) > 1 else None
    if name == "sort":
        if any(_abbrev(a, "--compress-program") for a in args):
            return R_CODE
        return R_WRITE if "o" in short or any(_abbrev(a, "--output") for a in args) else None
    if name == "date":
        return R_SYSTEM if "s" in short or any(_abbrev(a, "--set") for a in args) else None
    if name == "hostname":
        return R_SYSTEM if plain or short & set("Fb") or any(_abbrev(a, "--file", "--boot") for a in args) else None
    if name == "dmesg":
        return R_SYSTEM if short & set("CcnDE") or any(_abbrev(a, "--clear", "--read-clear", "--console-level", "--console-off", "--console-on")
                                                       for a in args) else None
    if name == "yq":
        return R_FILES if "i" in short or any(_abbrev(a, "--inplace") for a in args) else None
    if name == "xxd":
        return R_FILES if "r" in short else None
    if name == "tree":
        return R_WRITE if "o" in short else None
    if name == "ss":
        return R_SYSTEM if "K" in short or "--kill" in args else None
    if name == "man":
        return R_CODE if short & set("PH") or any(_abbrev(a, "--pager", "--html") for a in args) else None
    if name == "ip":
        if any(a in ("-b", "-B", "-batch") or a.startswith("-ba") for a in args):
            return R_CODE
        return R_SYSTEM if set(plain) & set("add del delete set flush replace change append prepend restore exec".split()) else None
    if name == "sysctl":
        return R_SYSTEM if set(args) & {"-w", "--write", "-p", "--load", "--system"} or any("=" in a for a in args) else None
    if name in _FIREWALLS:
        changes = ";" in args or set(args) & _FIREWALL_CHANGES or any(re.fullmatch(r"-[A-Za-z]*[ADIRFXPZNE][A-Za-z]*", a) for a in args)
        return None if set(args) & _LISTS and not changes else R_SYSTEM
    if name == "crontab":
        return None if "-l" in args and "-r" not in args else R_SYSTEM
    if name == "service":
        return None if plain[1:2] == ["status"] or "--status-all" in args else R_SYSTEM
    if name == "journalctl":
        return R_SYSTEM if any(a.startswith(("--vacuum", "--rotate", "--flush", "--sync")) for a in args) else None
    if name in _CONTROLS:
        return None if (plain[:1] or [""])[0] in ("", "status", "show", "list", "list-sessions", "list-users", "list-seats", "query", "statistics") else R_SYSTEM
    return None


def _segment_risk(argv: list[str], sets: bool = False) -> str | None:
    try:
        for words, moved, settings in _views(argv):                   # also where no command stands: `> file` alone makes the file
            if _writes(moved):
                return R_WRITE
            if why := next((why for why in map(_setting_risk, settings) if why), None):
                return why
            if words and (why := _program_risk(words, sets)):
                return why
    except _Opaque:
        return R_PLAIN
    return None


def risk(command) -> str | None:
    """Why the auto mode asks about this host command, or None when it runs it at once."""
    parts = segments(command)
    if parts is None:
        return R_PLAIN
    sets = _sets_variables(parts)
    return next((why for why in (_segment_risk(argv, sets) for argv in parts) if why), None)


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
        return any(self._for(kind, tool) for kind in kinds) or \
            self.auto and ALLOW in kinds and tool in ("run_host", "web_search")

    def _for(self, kind: str, tool: str) -> list[Rule]:
        return [r for r in self._lists[kind] if r.tool == tool or tool == "edit_file" and r.tool == "write_file"]      # an edit writes the file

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
            texts, inside = [path], True
            if root:                                                  # the file a link in the path leads to is the file written
                real_root = os.path.realpath(root)
                real = os.path.realpath(real_root + path)
                inside = real == real_root or real.startswith(real_root + "/")
                texts.append(real[len(real_root):] or "/" if inside else real)

            def fits(rule: Rule, text: str) -> bool:
                return not rule.pattern or _matches(rule.pattern if rule.pattern.startswith("/") else "*/" + rule.pattern, text)
        else:
            texts, inside = [" ".join(value.split()).casefold()], True

            def fits(rule: Rule, text: str) -> bool:
                return not rule.pattern or _matches(rule.pattern.casefold(), text)
        for kind in (DENY, ASK, ALLOW):                               # deny and ask: either name of the file is enough; allow: both
            among = all if kind == ALLOW else any
            if rule := next((r for r in self._for(kind, tool) if among(fits(r, t) for t in texts) and (inside or kind != ALLOW)), None):
                return Verdict(kind, _WHY[kind].format(rule=rule))
        return Verdict(ALLOW, AUTO) if self.auto and tool == "web_search" else NONE

    def _command(self, tool: str, command: str) -> Verdict:
        parts = segments(command)
        texts, opaque = [command.strip()], parts is None
        guarded = self._for(DENY, tool) + self._for(ASK, tool)
        named = frozenset(posixpath.basename(r.pattern.split()[0]) for r in guarded if r.pattern.split() and "*" not in r.pattern.split()[0])
        for argv in parts or []:
            try:
                for words, _, _ in _views(argv, extra=named):
                    texts += _texts(words) if words else []
            except _Opaque:
                opaque = True
        for kind in (DENY, ASK):
            if rule := self._first(kind, tool, texts):
                return Verdict(kind, _WHY[kind].format(rule=rule))
        if tool != "run_host":
            return NONE                                               # a sandboxed command runs unless a rule spoke
        if rule := next((r for r in self._for(ALLOW, tool) if not r.pattern), None):
            if opaque and guarded:                                    # allowed, but the deny and ask rules could not look inside
                return Verdict(ASK, R_UNCHECKED)
            return Verdict(ALLOW, str(rule))
        if opaque:
            return Verdict(ASK, R_PLAIN, built_in=True) if self.auto else NONE
        patterns = [r.pattern for r in self._for(ALLOW, tool)]
        sets = _sets_variables(parts or [])
        for argv in parts or []:
            words, moved = _split(argv)
            if _harmless(moved) and any(_matches(p, " ".join(words)) for p in patterns):
                continue                                              # this command the engineer allowed as it is written
            if not self.auto:
                return NONE
            if why := _segment_risk(argv, sets):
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

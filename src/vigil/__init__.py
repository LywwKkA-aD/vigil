"""vigil: a terminal agent for DevSecOps work on a local model."""
import os
import sys

# Set before any langchain import: no tracing leaves the machine, strict checkpoint decoding.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")


def main() -> None:
    try:
        from vigil.cli import main as cli_main
        code = cli_main()
    except KeyboardInterrupt:          # Ctrl-C while the program loads: leave without a traceback
        code = 130
    except BrokenPipeError:            # the reader of the output has gone: the rest of it is not wanted
        code = 141                     # as a program stopped by SIGPIPE
    raise SystemExit(_end(code))


def _end(code):
    """Print what is still buffered. A reader that has gone (| head -1: a broken pipe) or a terminal that has gone
    (EIO: its window was closed) shows here, not as a traceback or as Python's complaint at exit: what is left goes
    to /dev/null."""
    try:
        if sys.stdout is not None:
            sys.stdout.flush()
        if code != 141:
            return code
    except BrokenPipeError:
        code = 141
    except OSError:
        pass
    from vigil.cli import quiet_stdout
    quiet_stdout()
    return code

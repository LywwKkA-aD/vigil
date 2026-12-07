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
        if sys.stdout is not None:
            sys.stdout.flush()         # a reader that has gone (| head -1) shows here, not as Python's complaint at exit
    except KeyboardInterrupt:          # Ctrl-C while the program loads: leave without a traceback
        code = 130
    except BrokenPipeError:            # the reader of the output has gone: the rest of it is not wanted
        from vigil.cli import quiet_stdout
        quiet_stdout()
        code = 141                     # as a program stopped by SIGPIPE
    raise SystemExit(code)

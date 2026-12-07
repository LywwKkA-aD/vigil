"""vigil: a terminal agent for DevSecOps work on a local model."""
import os

# Set before any langchain import: no tracing leaves the machine, strict checkpoint decoding.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")


def main() -> None:
    try:
        from vigil.cli import main as cli_main
        code = cli_main()
    except KeyboardInterrupt:          # Ctrl-C while the program loads: leave without a traceback
        code = 130
    raise SystemExit(code)

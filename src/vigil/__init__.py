"""vigil: a terminal agent for DevSecOps work on a local model."""
import os

# Set before any langchain import: no tracing leaves the machine, strict checkpoint decoding.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")


def main() -> None:
    from vigil.cli import main as cli_main
    raise SystemExit(cli_main())

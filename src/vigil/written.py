"""Which files the model wrote or edited, read from its own tool calls. After a compaction vigil lists them itself:
a summary written by the model may leave a path out or get it wrong, and these are the files the work is in."""
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

WRITERS = ("write_file", "edit_file")
FILES = "vigil_files"                       # on a summary message: the paths it listed, for the next compaction
MOST = 30                                   # paths named after a summary; older ones are in the saved full text


def written(messages: list[AnyMessage], workspace: str) -> list[str]:
    """Paths of successful write_file and edit_file calls, each once, in the order of their last change. A real
    workspace path is shown as the file tools show it (from "/"). An earlier summary adds the paths it listed."""
    root = str(workspace).rstrip("/")
    calls: dict[str, str] = {}              # call id -> path, for the calls of the latest assistant step
    paths: dict[str, None] = {}             # insertion order = order of the last change

    def changed(path: str) -> None:
        paths.pop(path, None)
        paths[path] = None

    for m in messages:
        if isinstance(m, HumanMessage):
            for path in m.additional_kwargs.get(FILES) or []:
                changed(path)
        elif isinstance(m, AIMessage):
            calls = {c["id"]: c["args"]["file_path"] for c in m.tool_calls
                     if c["name"] in WRITERS and isinstance(c.get("args"), dict)
                     and isinstance(c["args"].get("file_path"), str)}
        elif isinstance(m, ToolMessage) and m.status != "error" and m.tool_call_id in calls:
            path = calls[m.tool_call_id]
            if path == root or path.startswith(root + "/"):
                path = "/" + path[len(root):].lstrip("/")
            changed(path)
    return list(paths)


def listing(paths: list[str]) -> str:
    """The line vigil appends to a summary; empty when nothing was written."""
    if not paths:
        return ""
    shown = paths[-MOST:]
    more = f" (and {len(paths) - len(shown)} earlier ones)" if len(paths) > len(shown) else ""
    return f"Files written or edited before this point (listed by vigil, most recent last){more}: {', '.join(shown)}"

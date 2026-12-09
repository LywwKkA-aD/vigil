"""Web access: search through the engineer's own SearXNG. Text from the web is untrusted data; what leaves the
machine is checked first. Nothing here is offered to the model unless a session was started with web access."""

SEARCH = "web_search"
WEB_TOOLS = (SEARCH,)
WEB_ALLOW = "\0web_search"          # in the session's allowed commands: queries go out unasked (no command holds a NUL)
WEB_IN_CONTEXT = "web text is in this conversation"

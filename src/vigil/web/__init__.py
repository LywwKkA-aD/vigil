"""Web access: search through the engineer's own SearXNG, and reading the pages it found. Text from the web is untrusted data; what leaves the
machine is checked first. Nothing here is offered to the model unless a session was started with web access."""

SEARCH = "web_search"
FETCH = "web_fetch"
WEB_TOOLS = (SEARCH, FETCH)
WEB_ALLOW = "\0web_search"          # in the session's allowed commands: queries go out unasked (no command holds a NUL)
WEB_IN_CONTEXT = "web text is in this conversation"

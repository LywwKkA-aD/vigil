"""Client of the embedding server: OpenAI-style POST {embed_url}/embeddings, no proxy from the environment.

Documents are sent as they are; a query gets the instruction format of Qwen3-Embedding (`Instruct: ...\\nQuery:...`,
instruction in English whatever the query language). The server refuses inputs beyond its context (2,048 tokens):
texts are cut to MAX_INPUT_CHARS first, and a text the server still refuses is halved until it fits.
"""
import httpx

QUERY_TASK = ("Given a question about security, Linux, Kubernetes, networking or cloud operations, "
              "retrieve documentation passages that answer it")
MAX_INPUT_CHARS = 6000
MIN_INPUT_CHARS = 400


class EmbedError(Exception):
    """A failure of the embedding server, as one plain sentence."""


class _TooLong(Exception):
    pass


def query_text(query: str) -> str:
    return f"Instruct: {QUERY_TASK}\nQuery:{query}"


class Embedder:
    def __init__(self, url: str, model: str, *, batch: int = 16, timeout: float = 120.0, connect_timeout: float = 3.0):
        self.url = url.rstrip("/")
        self.model = model
        self.batch = batch
        self._client = httpx.Client(trust_env=False, timeout=httpx.Timeout(timeout, connect=connect_timeout))

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "Embedder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _post(self, texts: list[str]) -> list[list[float]]:
        try:
            reply = self._client.post(f"{self.url}/embeddings", json={"model": self.model, "input": texts})
        except httpx.TimeoutException:
            raise EmbedError(f"embedding server at {self.url} did not answer in time") from None
        except httpx.TransportError:
            raise EmbedError(f"embedding server is not reachable at {self.url}; check that it is running") from None
        if reply.status_code != 200:
            try:
                message = str(reply.json().get("error", {}).get("message", ""))
            except (ValueError, AttributeError):
                message = reply.text[:200]
            if reply.status_code == 400 and ("context" in message or "too long" in message or "too large" in message):
                raise _TooLong(message)
            raise EmbedError(f"embedding server answered HTTP {reply.status_code}: {message[:300]}")
        try:
            items = sorted(reply.json()["data"], key=lambda item: item["index"])
            vectors = [[float(x) for x in item["embedding"]] for item in items]
        except (ValueError, KeyError, TypeError):
            raise EmbedError("embedding server sent an answer that is not a list of embeddings") from None
        if len(vectors) != len(texts) or not all(vectors):
            raise EmbedError(f"embedding server returned {len(vectors)} embeddings for {len(texts)} inputs")
        return vectors

    def _one(self, text: str) -> list[float]:
        while True:
            try:
                return self._post([text])[0]
            except _TooLong as problem:
                if len(text) <= MIN_INPUT_CHARS:
                    raise EmbedError(f"embedding server refuses even a short input: {problem}") from None
                text = text[: len(text) // 2]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch):
            group = [t[:MAX_INPUT_CHARS] for t in texts[start:start + self.batch]]
            try:
                out.extend(self._post(group))
            except _TooLong:                     # find the input that is too long; embed the others as they are
                out.extend(self._one(text) for text in group)
        return out

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query_text(query)])[0]

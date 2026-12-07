"""A stand-in for the embedding server: OpenAI-style POST /v1/embeddings on an ephemeral local port, in a thread (the
indexer is synchronous). Vectors are hashed bags of words, so texts that share words are close; a few Russian words
are mapped to English ones so that a cross-language query can be tested. Inputs longer than `max_chars` are refused
the way llama-server refuses an input beyond its context (HTTP 400)."""
import hashlib
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIM = 64
TRANSLATE = {"пароль": "password", "пароля": "password", "хранение": "storage", "хранения": "storage",
             "секреты": "secrets", "секретов": "secrets", "подов": "pod", "под": "pod", "безопасности": "security"}


def vector(text: str) -> list[float]:
    v = [0.0] * DIM
    for word in re.findall(r"\w+", text.lower()):
        word = TRANSLATE.get(word, word)
        digest = hashlib.md5(word.encode()).digest()
        v[digest[0] % DIM] += 1.0 if digest[1] % 2 else -1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class FakeEmbedServer:
    def __init__(self, max_chars: int = 20_000):
        self.max_chars = max_chars
        self.requests: list[dict] = []
        self.status = 200              # set to 500 to make every request fail
        self.dim = DIM
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.endswith("/models"):
                    return self._send(200, {"object": "list", "data": [{"id": "fake-embed", "object": "model"}]})
                self._send(404, {"error": {"message": "not found"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if not self.path.endswith("/embeddings"):
                    return self._send(404, {"error": {"message": "not found"}})
                server.requests.append(body)
                if server.status != 200:
                    return self._send(server.status, {"error": {"message": "server trouble", "code": server.status}})
                inputs = body.get("input")
                inputs = [inputs] if isinstance(inputs, str) else inputs
                for text in inputs:
                    if len(text) > server.max_chars:
                        return self._send(400, {"error": {"code": 400, "type": "exceed_context_size_error", "message":
                                                          f"request ({len(text)} tokens) exceeds the available context size "
                                                          f"({server.max_chars} tokens), try increasing it"}})
                data = [{"object": "embedding", "index": i, "embedding": [x for x in vector(t)][:server.dim]}
                        for i, t in reversed(list(enumerate(inputs)))]            # out of order on purpose
                self._send(200, {"object": "list", "model": body.get("model"), "data": data,
                                 "usage": {"prompt_tokens": 1, "total_tokens": 1}})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def start(self) -> "FakeEmbedServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    @property
    def inputs(self) -> list[str]:
        out = []
        for r in self.requests:
            out.extend([r["input"]] if isinstance(r["input"], str) else r["input"])
        return out

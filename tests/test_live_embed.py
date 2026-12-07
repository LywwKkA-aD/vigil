"""Against the real embedding server (`uv run pytest -m live`); left out of the default run."""
import math

import pytest

from vigil.config import Config
from vigil.index.embed import Embedder

pytestmark = pytest.mark.live


def test_the_real_server_embeds_queries_and_documents_across_languages(tmp_path):
    cfg = Config.load(None, workspace=tmp_path)
    with Embedder(cfg.embed_url, cfg.embed_model) as embedder:
        doc, other = embedder.embed_documents(["Disable root login over SSH with PermitRootLogin no.",
                                               "Kubernetes NetworkPolicy selects pods by label."])
        query = embedder.embed_query("Как запретить вход root по SSH?")
    assert len(doc) == len(query) and len(doc) >= 256
    assert math.isclose(sum(x * x for x in doc), 1.0, rel_tol=1e-3)
    cosine = lambda a, b: sum(x * y for x, y in zip(a, b))
    assert cosine(query, doc) > cosine(query, other) + 0.1

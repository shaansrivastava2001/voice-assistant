"""SQLite vector search smoke test (no Ollama needed — embedder is faked)."""
import numpy as np

from assistant.memory.db import connect
from assistant.memory.vectors import VectorStore


class FakeEmbedder:
    dim = 8

    def embed(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return rng.standard_normal(self.dim).astype(np.float32)


def test_vector_roundtrip_and_search(tmp_path):
    conn = connect(tmp_path / "m.db")
    vs = VectorStore(conn, FakeEmbedder())
    vs.add("the cat sat on the mat", kind="note")
    vs.add("python async event loops", kind="note")
    vs.add("piper text to speech voices", kind="note")

    hits = vs.vector_search("python async", k=2)
    assert len(hits) == 2
    assert all(isinstance(h[2], float) for h in hits)

    kw = vs.keyword_search("python", k=5)
    assert any("python" in t.lower() for _, t in kw)

    fused = vs.hybrid_search("python async", k=2)
    assert fused and isinstance(fused[0], str)

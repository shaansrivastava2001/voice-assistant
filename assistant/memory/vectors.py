"""Embeddings via Ollama + pure-SQLite cosine search (no vector DB).

Strategy: store float32 BLOB + precomputed norm; brute-force vectorized cosine
in NumPy with a cached matrix. Scales to ~50–100k rows in single-digit ms
(ARCHITECTURE.md §7.2/§7.3). Hybrid = vector + FTS5 fused by RRF.
"""
from __future__ import annotations

import logging
import sqlite3
import time

import numpy as np

log = logging.getLogger("memory.vec")


class Embedder:
    """Ollama embeddings. httpx imported lazily so the pure-SQLite vector
    search has zero network dependencies."""

    def __init__(self, host: str, model: str, dim: int) -> None:
        import httpx
        self.url = host.rstrip("/") + "/api/embeddings"
        self.model = model
        self.dim = dim
        self._client = httpx.Client(timeout=30.0)

    def embed(self, text: str) -> np.ndarray:
        r = self._client.post(self.url,
                              json={"model": self.model, "prompt": text})
        r.raise_for_status()
        v = np.asarray(r.json()["embedding"], np.float32)
        return v


def pack(vec: np.ndarray) -> tuple[bytes, int, float]:
    vec = np.asarray(vec, np.float32)
    return vec.tobytes(), vec.size, float(np.linalg.norm(vec) + 1e-9)


class VectorStore:
    """Owns the embedding cache; invalidated on add()."""

    def __init__(self, conn: sqlite3.Connection, embedder: Embedder) -> None:
        self.conn = conn
        self.embedder = embedder
        self._cache: tuple | None = None  # (ids, texts, M, norms)

    def add(self, text: str, kind: str = "note", meta: str = "{}") -> int:
        blob, dim, norm = pack(self.embedder.embed(text))
        cur = self.conn.execute(
            "INSERT INTO memories(kind,text,embedding,dim,norm,created_at,meta)"
            " VALUES (?,?,?,?,?,?,?)",
            (kind, text, blob, dim, norm, time.time(), meta))
        self.conn.commit()
        self._cache = None
        return cur.lastrowid

    def _load(self):
        if self._cache is not None:
            return self._cache
        rows = self.conn.execute(
            "SELECT id,text,embedding,norm FROM memories").fetchall()
        if not rows:
            self._cache = ([], [], np.zeros((0, self.embedder.dim), np.float32),
                           np.zeros(0, np.float32))
            return self._cache
        ids = [r[0] for r in rows]
        texts = [r[1] for r in rows]
        M = np.frombuffer(b"".join(r[2] for r in rows),
                          np.float32).reshape(len(rows), -1)
        norms = np.asarray([r[3] for r in rows], np.float32)
        self._cache = (ids, texts, M, norms)
        return self._cache

    def vector_search(self, query: str, k: int = 5) -> list[tuple[int, str, float]]:
        ids, texts, M, norms = self._load()
        if not ids:
            return []
        q = self.embedder.embed(query)
        qn = float(np.linalg.norm(q) + 1e-9)
        scores = (M @ q) / (norms * qn)
        k = min(k, len(ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(ids[i], texts[i], float(scores[i])) for i in top]

    def keyword_search(self, query: str, k: int = 5):
        q = " OR ".join(w for w in query.split() if w.isalnum())
        if not q:
            return []
        rows = self.conn.execute(
            "SELECT m.id, m.text FROM memories_fts f JOIN memories m"
            " ON m.id=f.rowid WHERE memories_fts MATCH ?"
            " ORDER BY rank LIMIT ?", (q, k)).fetchall()
        return [(r[0], r[1]) for r in rows]

    def hybrid_search(self, query: str, k: int = 5) -> list[str]:
        """Reciprocal Rank Fusion of vector + keyword results."""
        vec = self.vector_search(query, k * 2)
        kw = self.keyword_search(query, k * 2)
        fused: dict[int, list] = {}
        for rank, (mid, text, _) in enumerate(vec):
            fused.setdefault(mid, [text, 0.0])[1] += 1.0 / (60 + rank)
        for rank, (mid, text) in enumerate(kw):
            fused.setdefault(mid, [text, 0.0])[1] += 1.0 / (60 + rank)
        ordered = sorted(fused.values(), key=lambda x: -x[1])
        return [t for t, _ in ordered[:k]]

"""STM/LTM/semantic memory facade. All writes go through one thread (§7.5)."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from .db import connect
from .vectors import Embedder, VectorStore

log = logging.getLogger("memory")


class Memory:
    def __init__(self, db_path: Path, llm_host: str, embed_model: str,
                 embed_dim: int, stm_max_turns: int, retrieval_k: int) -> None:
        self.conn = connect(db_path)
        self.vec = VectorStore(self.conn, Embedder(llm_host, embed_model,
                                                   embed_dim))
        self.stm_max_turns = stm_max_turns
        self.retrieval_k = retrieval_k
        cur = self.conn.execute(
            "INSERT INTO sessions(started_at) VALUES (?)", (time.time(),))
        self.conn.commit()
        self.session_id = cur.lastrowid

    # --- short-term ---
    def add_turn(self, role: str, content: str, interrupted: bool = False) -> None:
        self.conn.execute(
            "INSERT INTO turns(session_id,role,content,ts,tokens,interrupted)"
            " VALUES (?,?,?,?,?,?)",
            (self.session_id, role, content, time.time(),
             len(content) // 4, int(interrupted)))
        self.conn.commit()

    def recent_turns(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role,content FROM turns WHERE session_id=? "
            "ORDER BY id DESC LIMIT ?",
            (self.session_id, self.stm_max_turns)).fetchall()
        return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

    # --- long-term facts ---
    def set_fact(self, key: str, value: str, source: str = "user",
                 confidence: float = 0.9) -> None:
        self.conn.execute(
            "INSERT INTO facts(key,value,source,confidence,updated_at)"
            " VALUES (?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET"
            " value=excluded.value, confidence=excluded.confidence,"
            " updated_at=excluded.updated_at",
            (key, value, source, confidence, time.time()))
        self.conn.commit()

    def all_facts(self) -> list[str]:
        return [f"{k}: {v}" for k, v in self.conn.execute(
            "SELECT key,value FROM facts ORDER BY confidence DESC LIMIT 30")]

    # --- semantic ---
    def remember(self, text: str, kind: str = "note") -> None:
        self.vec.add(text, kind=kind)

    def retrieve(self, query: str) -> str:
        """Bounded MEMORY block: facts + hybrid semantic hits."""
        parts: list[str] = []
        facts = self.all_facts()
        if facts:
            parts.append("Known facts:\n" + "\n".join(f"- {f}" for f in facts))
        hits = self.vec.hybrid_search(query, self.retrieval_k)
        if hits:
            parts.append("Recalled:\n" + "\n".join(f"- {h}" for h in hits))
        return "\n\n".join(parts)

    # --- maintenance ---
    def prune(self, retention_days: int) -> None:
        cutoff = time.time() - retention_days * 86400
        self.conn.execute(
            "DELETE FROM turns WHERE ts < ? AND session_id != ?",
            (cutoff, self.session_id))
        self.conn.commit()

    def close(self) -> None:
        self.conn.execute("UPDATE sessions SET ended_at=? WHERE id=?",
                          (time.time(), self.session_id))
        self.conn.commit()
        self.conn.close()

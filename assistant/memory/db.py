"""SQLite schema + connection. WAL, single-writer discipline (§7.1, §7.5)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY, started_at REAL, ended_at REAL, summary TEXT
);
CREATE TABLE IF NOT EXISTS turns (
  id INTEGER PRIMARY KEY, session_id INTEGER, role TEXT, content TEXT,
  ts REAL, tokens INTEGER, interrupted INTEGER DEFAULT 0,
  FOREIGN KEY(session_id) REFERENCES sessions(id)
);
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, ts);

CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY, key TEXT UNIQUE, value TEXT,
  source TEXT, confidence REAL, updated_at REAL
);

CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY, kind TEXT, text TEXT NOT NULL,
  embedding BLOB NOT NULL, dim INTEGER NOT NULL, norm REAL NOT NULL,
  created_at REAL, meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
  USING fts5(text, content='memories', content_rowid='id');

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, text)
  VALUES ('delete', old.id, old.text);
END;
"""

_PRAGMAS = [
    "PRAGMA journal_mode=WAL",
    "PRAGMA synchronous=NORMAL",
    "PRAGMA busy_timeout=5000",
    "PRAGMA foreign_keys=ON",
    "PRAGMA cache_size=-20000",
]


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    for p in _PRAGMAS:
        conn.execute(p)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn

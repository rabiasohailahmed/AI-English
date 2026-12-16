"""SQLite persistence: documents, reading history, vocabulary, pronunciation, chat, cache."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Optional

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL,
    full_text TEXT NOT NULL,
    reading_text TEXT NOT NULL,
    page_info TEXT DEFAULT '',
    ocr_used INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    last_opened_at TEXT NOT NULL,
    sentence_index INTEGER DEFAULT 0,
    total_sentences INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS reading_events(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    sentence_idx INTEGER NOT NULL,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vocabulary(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    word TEXT NOT NULL UNIQUE,
    base_form TEXT, pos TEXT, urdu TEXT, simple_english TEXT,
    example_en TEXT, example_ur TEXT, ipa TEXT, context_sentence TEXT,
    doc_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
    status TEXT NOT NULL DEFAULT 'learning',
    times_seen INTEGER NOT NULL DEFAULT 1,
    added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pron_attempts(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
    sentence TEXT NOT NULL,
    method TEXT NOT NULL,
    overall REAL, accuracy REAL, fluency REAL, completeness REAL,
    transcript TEXT,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pron_words(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    attempt_id INTEGER NOT NULL REFERENCES pron_attempts(id) ON DELETE CASCADE,
    expected TEXT, heard TEXT, status TEXT NOT NULL, score REAL,
    flagged INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS chat_messages(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, ref TEXT DEFAULT '', ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cache(
    key TEXT PRIMARY KEY, value TEXT NOT NULL, created_at TEXT NOT NULL
);
"""

_initialised: set[str] = set()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def init_db() -> None:
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=15)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()
    _initialised.add(str(config.DB_PATH))


@contextmanager
def connect():
    if str(config.DB_PATH) not in _initialised:
        init_db()
    conn = sqlite3.connect(config.DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------- documents
def add_document(title: str, source_type: str, full_text: str, reading_text: str,
                 page_info: str = "", ocr_used: bool = False, total_sentences: int = 0) -> int:
    now = _now()
    with connect() as c:
        cur = c.execute(
            "INSERT INTO documents(title, source_type, full_text, reading_text, page_info, ocr_used,"
            " created_at, last_opened_at, total_sentences) VALUES(?,?,?,?,?,?,?,?,?)",
            (title, source_type, full_text, reading_text, page_info, int(ocr_used), now, now, total_sentences))
        return int(cur.lastrowid)


def list_documents(limit: int = 50) -> list[sqlite3.Row]:
    with connect() as c:
        return c.execute(
            "SELECT id, title, source_type, page_info, last_opened_at, sentence_index, total_sentences"
            " FROM documents ORDER BY last_opened_at DESC, id DESC LIMIT ?", (limit,)).fetchall()


def get_document(doc_id: int) -> Optional[sqlite3.Row]:
    with connect() as c:
        row = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if row:
            c.execute("UPDATE documents SET last_opened_at=? WHERE id=?", (_now(), doc_id))
        return row


def update_progress(doc_id: int, sentence_index: int) -> None:
    with connect() as c:
        c.execute("UPDATE documents SET sentence_index=?, last_opened_at=? WHERE id=?",
                  (sentence_index, _now(), doc_id))


def delete_document(doc_id: int) -> None:
    with connect() as c:
        c.execute("DELETE FROM documents WHERE id=?", (doc_id,))


def log_read(doc_id: int, sentence_indices: list[int]) -> None:
    ts = _now()
    with connect() as c:
        c.executemany("INSERT INTO reading_events(doc_id, sentence_idx, ts) VALUES(?,?,?)",
                      [(doc_id, i, ts) for i in sentence_indices])


# -------------------------------------------------------------------- cache
def cache_get(key: str) -> Optional[Any]:
    with connect() as c:
        row = c.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
    if not row:
        return None
    try:
        return json.loads(row["value"])
    except json.JSONDecodeError:
        return None


def cache_set(key: str, value: Any) -> None:
    with connect() as c:
        c.execute("INSERT OR REPLACE INTO cache(key, value, created_at) VALUES(?,?,?)",
                  (key, json.dumps(value, ensure_ascii=False), _now()))


# --------------------------------------------------------------- vocabulary
def save_vocab(entry: dict, doc_id: Optional[int] = None) -> None:
    word = entry["word"].lower()
    with connect() as c:
        c.execute(
            "INSERT INTO vocabulary(word, base_form, pos, urdu, simple_english, example_en, example_ur,"
            " ipa, context_sentence, doc_id, added_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(word) DO UPDATE SET times_seen=times_seen+1, urdu=excluded.urdu,"
            " simple_english=excluded.simple_english, example_en=excluded.example_en,"
            " example_ur=excluded.example_ur, context_sentence=excluded.context_sentence",
            (word, entry.get("base_form", ""), entry.get("pos", ""), entry.get("urdu", ""),
             entry.get("simple_english", ""), entry.get("example_en", ""), entry.get("example_ur", ""),
             entry.get("ipa") or "", entry.get("context", ""), doc_id, _now()))


def list_vocab() -> list[sqlite3.Row]:
    with connect() as c:
        return c.execute("SELECT * FROM vocabulary ORDER BY added_at DESC, id DESC").fetchall()


def known_words() -> set[str]:
    with connect() as c:
        rows = c.execute("SELECT word FROM vocabulary WHERE status='mastered'").fetchall()
    return {r["word"] for r in rows}


def set_vocab_status(word: str, status: str) -> None:
    with connect() as c:
        c.execute("UPDATE vocabulary SET status=? WHERE word=?", (status, word.lower()))


# ------------------------------------------------------------ pronunciation
def add_pron_attempt(doc_id: Optional[int], sentence: str, method: str, words: list[dict],
                     overall=None, accuracy=None, fluency=None, completeness=None,
                     transcript: str = "") -> int:
    with connect() as c:
        cur = c.execute(
            "INSERT INTO pron_attempts(doc_id, sentence, method, overall, accuracy, fluency, completeness,"
            " transcript, ts) VALUES(?,?,?,?,?,?,?,?,?)",
            (doc_id, sentence, method, overall, accuracy, fluency, completeness, transcript, _now()))
        attempt_id = int(cur.lastrowid)
        c.executemany(
            "INSERT INTO pron_words(attempt_id, expected, heard, status, score, flagged) VALUES(?,?,?,?,?,?)",
            [(attempt_id, w.get("expected"), w.get("heard"), w["status"], w.get("score"),
              int(bool(w.get("flagged")))) for w in words])
        return attempt_id


def problem_words(limit: int = 20) -> list[sqlite3.Row]:
    with connect() as c:
        return c.execute(
            "SELECT lower(w.expected) AS word, SUM(w.flagged) AS flagged, COUNT(*) AS attempts,"
            " MAX(a.method) AS method, MAX(a.ts) AS last_seen"
            " FROM pron_words w JOIN pron_attempts a ON a.id=w.attempt_id"
            " WHERE w.expected IS NOT NULL GROUP BY lower(w.expected) HAVING SUM(w.flagged)>0"
            " ORDER BY flagged DESC, last_seen DESC LIMIT ?", (limit,)).fetchall()


def pron_history(limit: int = 30) -> list[sqlite3.Row]:
    with connect() as c:
        return c.execute(
            "SELECT id, ts, method, overall, completeness, sentence FROM pron_attempts"
            " ORDER BY id DESC LIMIT ?", (limit,)).fetchall()


# --------------------------------------------------------------------- chat
def add_chat(doc_id: int, role: str, content: str, ref: str = "") -> None:
    with connect() as c:
        c.execute("INSERT INTO chat_messages(doc_id, role, content, ref, ts) VALUES(?,?,?,?,?)",
                  (doc_id, role, content, ref, _now()))


def get_chat(doc_id: int, limit: int = 40) -> list[sqlite3.Row]:
    with connect() as c:
        rows = c.execute("SELECT * FROM chat_messages WHERE doc_id=? ORDER BY id DESC LIMIT ?",
                         (doc_id, limit)).fetchall()
    return list(reversed(rows))


# -------------------------------------------------------------------- stats
def get_stats() -> dict:
    with connect() as c:
        one = lambda q: c.execute(q).fetchone()[0]  # noqa: E731
        return {
            "documents": one("SELECT COUNT(*) FROM documents"),
            "sentences_read": one("SELECT COUNT(*) FROM (SELECT DISTINCT doc_id, sentence_idx FROM reading_events)"),
            "vocab_total": one("SELECT COUNT(*) FROM vocabulary"),
            "vocab_mastered": one("SELECT COUNT(*) FROM vocabulary WHERE status='mastered'"),
            "pron_attempts": one("SELECT COUNT(*) FROM pron_attempts"),
            "days_active": one("SELECT COUNT(DISTINCT substr(ts,1,10)) FROM reading_events"),
        }


def reading_activity(days: int = 30) -> list[sqlite3.Row]:
    with connect() as c:
        return c.execute(
            "SELECT substr(ts,1,10) AS day, COUNT(*) AS sentences FROM reading_events"
            " WHERE ts >= datetime('now', ?) GROUP BY day ORDER BY day", (f"-{days} days",)).fetchall()

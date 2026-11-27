"""Multi-turn conversation memory store with Redis and SQLite/in-memory fallback."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class TurnRecord:
    turn_id: int
    user_query: str
    intent: str
    confidence_score: float
    retrieved_doc_ids: list[str]
    llm_response: str
    escalated: int
    response_time_ms: int
    timestamp: str


@dataclass
class SessionMemory:
    session_id: str
    turns: list[TurnRecord] = field(default_factory=list)
    summary: str = ""
    entities: dict[str, str] = field(default_factory=dict)
    low_confidence_streak: int = 0
    escalated: bool = False


ORDER_ID_RE = re.compile(r"\b(?:ORD|ORDER|#)[-\s]?(\d{4,10})\b", re.IGNORECASE)
PRODUCT_KEYWORDS = {
    "phone": "Smartphones & Tablets",
    "tablet": "Smartphones & Tablets",
    "laptop": "Laptops & Workstations",
    "headphone": "Audio & Headphones",
    "bluetooth": "Audio & Headphones",
    "router": "Networking & Routers",
    "wifi": "Networking & Routers",
    "watch": "Wearables & Fitness",
    "console": "Gaming Consoles",
    "subscription": "Cloud & SaaS Subscriptions",
}


class MemoryStore:
    """Persists conversation history, entities, and rolling summaries per session_id."""

    def __init__(self, db_path: str | Path | None = None, redis_url: str | None = None, max_window: int = 10) -> None:
        self.max_window = max_window
        self._redis = None
        self._cache: dict[str, SessionMemory] = {}
        self.backend_name = "sqlite"

        redis_url = redis_url or os.getenv("REDIS_URL", "")
        if redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=0.5)
                client.ping()
                self._redis = client
                self.backend_name = "redis"
            except Exception:
                self._redis = None

        default_db = Path(__file__).resolve().parent.parent / "data" / "memory_store.db"
        self.db_path = Path(db_path) if db_path else default_db
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _serialize(self, mem: SessionMemory) -> str:
        return json.dumps(
            {
                "session_id": mem.session_id,
                "turns": [asdict(t) for t in mem.turns],
                "summary": mem.summary,
                "entities": mem.entities,
                "low_confidence_streak": mem.low_confidence_streak,
                "escalated": mem.escalated,
            }
        )

    def _deserialize(self, raw: str) -> SessionMemory:
        data: dict[str, Any] = json.loads(raw)
        return SessionMemory(
            session_id=data["session_id"],
            turns=[TurnRecord(**t) for t in data.get("turns", [])],
            summary=data.get("summary", ""),
            entities=data.get("entities", {}),
            low_confidence_streak=data.get("low_confidence_streak", 0),
            escalated=data.get("escalated", False),
        )

    def load(self, session_id: str) -> SessionMemory:
        if self._redis is not None:
            raw = self._redis.get(f"chatbot:session:{session_id}")
            if raw:
                return self._deserialize(raw)

        if session_id in self._cache:
            return self._cache[session_id]

        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT payload FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if row:
                mem = self._deserialize(row[0])
                self._cache[session_id] = mem
                return mem

        mem = SessionMemory(session_id=session_id)
        self._cache[session_id] = mem
        return mem

    def save(self, mem: SessionMemory) -> None:
        payload = self._serialize(mem)
        now = datetime.now(timezone.utc).isoformat()
        self._cache[mem.session_id] = mem

        if self._redis is not None:
            self._redis.set(f"chatbot:session:{mem.session_id}", payload, ex=86400)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, payload, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at
                """,
                (mem.session_id, payload, now),
            )
            conn.commit()

    def extract_entities(self, mem: SessionMemory, user_query: str, intent: str) -> None:
        order_match = ORDER_ID_RE.search(user_query)
        if order_match:
            mem.entities["order_id"] = f"ORD-{order_match.group(1)}"
        lowered = user_query.lower()
        for kw, category in PRODUCT_KEYWORDS.items():
            if kw in lowered:
                mem.entities["product_category"] = category
                break
        mem.entities["last_intent"] = intent

    def update_summary(self, mem: SessionMemory) -> None:
        recent = mem.turns[-self.max_window :]
        intents = [t.intent for t in recent]
        entity_str = ", ".join(f"{k}={v}" for k, v in mem.entities.items()) or "none"
        mem.summary = (
            f"Session {mem.session_id} has {len(mem.turns)} turn(s). "
            f"Recent intents: {' -> '.join(intents)}. "
            f"Tracked context: {entity_str}."
        )

    def clear(self, session_id: str) -> None:
        self._cache.pop(session_id, None)
        if self._redis is not None:
            self._redis.delete(f"chatbot:session:{session_id}")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()

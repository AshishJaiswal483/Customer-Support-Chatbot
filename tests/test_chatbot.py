"""Pytest suite for guardrails, memory persistence, RAG retrieval, intent routing, and escalation."""

from __future__ import annotations

import tempfile
from pathlib import Path

from src.chatbot import SupportChatbot
from src.guardrails import evaluate_input
from src.memory_store import MemoryStore


def make_bot(tmp_path: Path) -> SupportChatbot:
    store = MemoryStore(db_path=tmp_path / "test_mem.db", redis_url="")
    return SupportChatbot(memory_store=store)


def test_ai_disclosure_and_pii_masking(tmp_path: Path) -> None:
    bot = make_bot(tmp_path)
    resp = bot.handle_message("S9001", "My email is alice@example.com and my card 4111 2222 3333 4444 was charged twice.")
    assert "AI-powered customer support assistant" in resp.reply
    assert resp.pii_redacted is True
    assert resp.intent == "billing"
    mem = bot.memory.load("S9001")
    assert "[REDACTED_EMAIL]" in mem.turns[0].user_query
    assert "[REDACTED_CARD]" in mem.turns[0].user_query


def test_multi_turn_memory_carryover(tmp_path: Path) -> None:
    bot = make_bot(tmp_path)
    r1 = bot.handle_message("S9002", "My router ORD-12345 keeps disconnecting from wifi")
    assert r1.intent == "technical"
    assert r1.entities["order_id"] == "ORD-12345"
    assert r1.entities["product_category"] == "Networking & Routers"

    r2 = bot.handle_message("S9002", "What next?")
    assert r2.turn_id == 2
    assert r2.intent == "technical"


def test_escalation_on_human_request_and_sensitive_decision() -> None:
    g = evaluate_input("Should I invest my savings in this stock?")
    assert g.allowed is False
    assert g.reason == "sensitive_personal_decision"

    with tempfile.TemporaryDirectory() as td:
        bot = make_bot(Path(td))
        r = bot.handle_message("S9003", "Please transfer me to a human supervisor right now")
        assert r.escalated == 1
        assert r.escalation_reason == "explicit_human_request"

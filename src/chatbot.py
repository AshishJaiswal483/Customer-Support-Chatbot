"""End-to-end LLM Customer Support Chatbot orchestrator with Memory, RAG, Guardrails & Telemetry."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone

from src.guardrails import AI_DISCLOSURE_PREFIX, evaluate_input
from src.intent_router import route_query
from src.memory_store import MemoryStore, TurnRecord
from src.rag_engine import RAGEngine


@dataclass
class ChatResponse:
    session_id: str
    turn_id: int
    intent: str
    confidence_score: float
    escalated: int
    escalation_reason: str
    response_time_ms: int
    retrieved_doc_ids: list[str]
    retrieved_context: str
    reply: str
    memory_summary: str
    entities: dict[str, str]
    ai_disclosure: str
    pii_redacted: bool


class SupportChatbot:
    """Coordinates ethical guardrails, conversation memory, intent routing, and RAG generation."""

    def __init__(self, memory_store: MemoryStore | None = None, rag_engine: RAGEngine | None = None) -> None:
        self.memory = memory_store or MemoryStore()
        self.rag = rag_engine or RAGEngine()

    def handle_message(self, session_id: str, user_query: str) -> ChatResponse:
        start = time.perf_counter()
        mem = self.memory.load(session_id)
        turn_id = len(mem.turns) + 1

        guard = evaluate_input(user_query)
        last_intent = mem.entities.get("last_intent")

        if not guard.allowed:
            elapsed_ms = max(1, int((time.perf_counter() - start) * 1000))
            reply = (
                f"{AI_DISCLOSURE_PREFIX} "
                + (
                    "I cannot assist with harmful or unsafe requests. This session has been flagged and escalated."
                    if guard.reason == "harmful_content"
                    else "I am not authorized to make sensitive personal, medical, legal, or financial decisions. "
                    "I am escalating you to an appropriate specialist."
                )
            )
            record = TurnRecord(
                turn_id=turn_id,
                user_query=guard.sanitized_text,
                intent="complaint",
                confidence_score=0.95,
                retrieved_doc_ids=["KB-SEC-801"],
                llm_response=reply,
                escalated=1,
                response_time_ms=elapsed_ms,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            mem.turns.append(record)
            mem.escalated = True
            self.memory.update_summary(mem)
            self.memory.save(mem)
            return ChatResponse(
                session_id=session_id,
                turn_id=turn_id,
                intent="complaint",
                confidence_score=0.95,
                escalated=1,
                escalation_reason=f"guardrail:{guard.reason}",
                response_time_ms=elapsed_ms,
                retrieved_doc_ids=["KB-SEC-801"],
                retrieved_context="KB-SEC-801: AI Disclosure & Sensitive Personal Decision Guardrail",
                reply=reply,
                memory_summary=mem.summary,
                entities=dict(mem.entities),
                ai_disclosure=AI_DISCLOSURE_PREFIX,
                pii_redacted=guard.pii_redacted,
            )

        decision = route_query(
            text=guard.sanitized_text,
            turn_id=turn_id,
            last_intent=last_intent,
            low_confidence_streak=mem.low_confidence_streak,
        )
        if decision.confidence_score < 0.65:
            mem.low_confidence_streak += 1
        else:
            mem.low_confidence_streak = 0

        self.memory.extract_entities(mem, guard.sanitized_text, decision.intent)
        retrieved = self.rag.retrieve(guard.sanitized_text, intent_hint=decision.intent, top_k=2)

        temp_summary = (
            f"Turn {turn_id}; last_intent={decision.intent}; "
            f"entities={mem.entities or 'none'}"
        )
        reply_body = self.rag.generate_response(
            user_query=guard.sanitized_text,
            intent=decision.intent,
            retrieved=retrieved,
            memory_summary=mem.summary or temp_summary,
            escalated=bool(decision.escalated),
            escalation_reason=decision.escalation_reason,
        )
        full_reply = f"{AI_DISCLOSURE_PREFIX}\n\n{reply_body}" if turn_id == 1 else reply_body

        elapsed_ms = max(1, int((time.perf_counter() - start) * 1000))
        doc_ids = [d.doc_id for d in retrieved]
        ctx_summary = " | ".join(f"[{d.doc_id}] {d.title}" for d in retrieved)

        mem.turns.append(
            TurnRecord(
                turn_id=turn_id,
                user_query=guard.sanitized_text,
                intent=decision.intent,
                confidence_score=decision.confidence_score,
                retrieved_doc_ids=doc_ids,
                llm_response=full_reply,
                escalated=decision.escalated,
                response_time_ms=elapsed_ms,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        )
        if decision.escalated:
            mem.escalated = True
        self.memory.update_summary(mem)
        self.memory.save(mem)

        return ChatResponse(
            session_id=session_id,
            turn_id=turn_id,
            intent=decision.intent,
            confidence_score=decision.confidence_score,
            escalated=decision.escalated,
            escalation_reason=decision.escalation_reason,
            response_time_ms=elapsed_ms,
            retrieved_doc_ids=doc_ids,
            retrieved_context=ctx_summary,
            reply=full_reply,
            memory_summary=mem.summary,
            entities=dict(mem.entities),
            ai_disclosure=AI_DISCLOSURE_PREFIX,
            pii_redacted=guard.pii_redacted,
        )

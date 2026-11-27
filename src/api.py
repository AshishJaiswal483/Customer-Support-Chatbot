"""FastAPI backend for the LLM-Powered Customer Support Chatbot with Memory."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.chatbot import SupportChatbot

app = FastAPI(
    title="LLM Customer Support Chatbot API",
    description="Context-aware customer support chatbot with conversation memory, RAG, intent routing, and escalation logic.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

bot = SupportChatbot()
ROOT_DIR = Path(__file__).resolve().parent.parent


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=2, max_length=64, examples=["S1001"])
    message: str = Field(..., min_length=1, max_length=2000)


class FeedbackRequest(BaseModel):
    session_id: str
    turn_id: int
    satisfaction_score: int = Field(..., ge=1, le=5)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "memory_backend": bot.memory.backend_name}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    resp = bot.handle_message(req.session_id, req.message)
    return asdict(resp)


@app.get("/session/{session_id}")
def get_session(session_id: str) -> dict:
    mem = bot.memory.load(session_id)
    return {
        "session_id": mem.session_id,
        "turn_count": len(mem.turns),
        "summary": mem.summary,
        "entities": mem.entities,
        "escalated": mem.escalated,
        "turns": [asdict(t) for t in mem.turns],
    }


@app.delete("/session/{session_id}")
def delete_session(session_id: str) -> dict[str, str]:
    bot.memory.clear(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/analytics")
def get_analytics() -> dict:
    summary_path = ROOT_DIR / "reports" / "eda_summary.json"
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="EDA summary not found.")
    return json.loads(summary_path.read_text(encoding="utf-8"))


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest) -> dict:
    feedback_log = ROOT_DIR / "data" / "csat_feedback.jsonl"
    with feedback_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(req.model_dump()) + "\n")
    return {"status": "recorded", **req.model_dump()}

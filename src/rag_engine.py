"""TF-IDF / Cosine RAG retriever over product FAQs with optional LangChain + OpenAI synthesis."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class RetrievedDoc:
    doc_id: str
    intent: str
    category: str
    title: str
    content: str
    score: float


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class RAGEngine:
    """Vectorized TF-IDF knowledge base retriever with optional LLM generation."""

    def __init__(self, kb_path: str | Path | None = None) -> None:
        default_kb = Path(__file__).resolve().parent.parent / "knowledge_base" / "faqs.json"
        self.kb_path = Path(kb_path) if kb_path else default_kb
        self.docs: list[dict] = json.loads(self.kb_path.read_text(encoding="utf-8"))
        self._doc_vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._build_index()

    def _build_index(self) -> None:
        df: Counter[str] = Counter()
        tokenized_docs: list[list[str]] = []
        for doc in self.docs:
            text = f"{doc['title']} {doc['intent']} {doc['category']} {doc['content']}"
            tokens = _tokenize(text)
            tokenized_docs.append(tokens)
            for tok in set(tokens):
                df[tok] += 1

        n_docs = len(self.docs)
        self._idf = {tok: math.log((n_docs + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()}

        self._doc_vectors = []
        for tokens in tokenized_docs:
            tf = Counter(tokens)
            total = max(len(tokens), 1)
            vec = {tok: (cnt / total) * self._idf.get(tok, 1.0) for tok, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._doc_vectors.append({tok: val / norm for tok, val in vec.items()})

    def retrieve(self, query: str, intent_hint: str | None = None, top_k: int = 2) -> list[RetrievedDoc]:
        tokens = _tokenize(f"{query} {intent_hint or ''}")
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        q_vec = {tok: (cnt / total) * self._idf.get(tok, 1.0) for tok, cnt in tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {tok: val / q_norm for tok, val in q_vec.items()}

        scored: list[RetrievedDoc] = []
        for doc, d_vec in zip(self.docs, self._doc_vectors):
            sim = sum(q_vec.get(tok, 0.0) * d_vec.get(tok, 0.0) for tok in q_vec)
            if intent_hint and doc["intent"] == intent_hint:
                sim += 0.15
            scored.append(
                RetrievedDoc(
                    doc_id=doc["doc_id"],
                    intent=doc["intent"],
                    category=doc["category"],
                    title=doc["title"],
                    content=doc["content"],
                    score=round(min(1.0, sim), 4),
                )
            )
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:top_k]

    def generate_response(
        self,
        user_query: str,
        intent: str,
        retrieved: list[RetrievedDoc],
        memory_summary: str,
        escalated: bool,
        escalation_reason: str,
    ) -> str:
        """Use OpenAI via LangChain when OPENAI_API_KEY is configured, otherwise deterministic RAG template."""
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        context_block = "\n".join(f"[{d.doc_id}] {d.title}: {d.content}" for d in retrieved)

        if api_key:
            try:
                from langchain_openai import ChatOpenAI  # type: ignore
                from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

                llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2, api_key=api_key)
                system_prompt = (
                    "You are an AI-powered customer support chatbot. Always maintain a helpful, concise tone, "
                    "ground answers strictly in the retrieved knowledge base, and acknowledge conversation memory."
                )
                user_prompt = (
                    f"Memory Summary: {memory_summary}\n"
                    f"Detected Intent: {intent}\n"
                    f"Escalated: {escalated} ({escalation_reason})\n"
                    f"Retrieved KB:\n{context_block}\n\n"
                    f"Customer Query: {user_query}"
                )
                result = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
                return str(result.content)
            except Exception:
                pass

        if escalated:
            return (
                f"[AI Assistant] I understand this requires priority attention ({escalation_reason}). "
                f"I have packaged your conversation context ({memory_summary}) and escalated your request "
                f"to a human support specialist. Reference: {retrieved[0].doc_id if retrieved else 'KB-CMP-701'}."
            )

        lead = retrieved[0] if retrieved else None
        if not lead:
            return "[AI Assistant] I could not locate an exact article in our FAQ. Would you like me to connect you with a human agent?"
        return (
            f"[AI Assistant] Based on {lead.doc_id} ({lead.title}): {lead.content}"
        )

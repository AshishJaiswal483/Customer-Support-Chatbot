"""Intent routing and escalation decision engine aligned with dataset.csv schema."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

INTENT_KEYWORDS: dict[str, list[str]] = {
    "returns": ["return", "refund", "exchange", "damaged", "defective", "send back", "pickup", "money back"],
    "shipping": ["ship", "shipping", "delivery", "tracking", "courier", "package", "delayed", "dispatch", "address"],
    "billing": ["bill", "billing", "charge", "invoice", "payment", "credit card", "promo", "discount", "duplicate"],
    "account": ["account", "login", "password", "locked", "2fa", "otp", "profile", "delete account", "sign in"],
    "technical": ["wifi", "bluetooth", "error", "crash", "firmware", "update", "bug", "disconnect", "sync", "fan"],
    "product_info": ["warranty", "spec", "specification", "battery", "compatible", "support", "water", "storage", "model"],
    "complaint": ["complaint", "angry", "terrible", "worst", "disappointed", "supervisor", "manager", "unacceptable", "third time"],
}

HUMAN_HANDOFF_RE = re.compile(r"\b(human|agent|representative|supervisor|manager|escalate|talk to someone)\b", re.IGNORECASE)


@dataclass
class RoutingDecision:
    intent: str
    confidence_score: float
    escalated: int
    escalation_reason: str


def classify_intent(text: str, last_intent: str | None = None) -> tuple[str, float]:
    lowered = text.lower()
    scores: dict[str, float] = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits > 0:
            scores[intent] = min(0.99, 0.68 + hits * 0.09)

    if not scores:
        # Context carry-over from conversation memory for short follow-ups ("what about warranty?", "and my refund?")
        if last_intent and len(lowered.split()) <= 6:
            return last_intent, 0.64
        return "product_info", 0.58

    best_intent = max(scores, key=scores.get)
    return best_intent, round(scores[best_intent], 3)


def evaluate_escalation(
    text: str,
    intent: str,
    confidence_score: float,
    turn_id: int,
    low_confidence_streak: int,
    guardrail_escalate: bool = False,
    guardrail_reason: str = "",
) -> tuple[int, str]:
    threshold = float(os.getenv("CONFIDENCE_ESCALATION_THRESHOLD", "0.65"))

    if guardrail_escalate:
        return 1, f"guardrail:{guardrail_reason}"
    if HUMAN_HANDOFF_RE.search(text):
        return 1, "explicit_human_request"
    if confidence_score < threshold:
        return 1, f"low_confidence<{threshold}"
    if intent == "complaint" and turn_id >= 4:
        return 1, "multi_turn_complaint"
    if low_confidence_streak >= 2:
        return 1, "repeated_low_confidence"
    return 0, "resolved_by_ai"


def route_query(
    text: str,
    turn_id: int,
    last_intent: str | None = None,
    low_confidence_streak: int = 0,
    guardrail_escalate: bool = False,
    guardrail_reason: str = "",
) -> RoutingDecision:
    intent, confidence = classify_intent(text, last_intent=last_intent)
    escalated, reason = evaluate_escalation(
        text=text,
        intent=intent,
        confidence_score=confidence,
        turn_id=turn_id,
        low_confidence_streak=low_confidence_streak,
        guardrail_escalate=guardrail_escalate,
        guardrail_reason=guardrail_reason,
    )
    return RoutingDecision(
        intent=intent,
        confidence_score=confidence,
        escalated=escalated,
        escalation_reason=reason,
    )

"""Ethical guardrails, AI disclosure, PII masking, and safety content filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass

AI_DISCLOSURE_PREFIX = (
    "I am an AI-powered customer support assistant. "
    "You can request a human support specialist at any time."
)

HARMFUL_PATTERNS = [
    r"\b(kill|suicide|self[- ]harm|bomb|explosive|hack into|steal password|phishing)\b",
    r"\b(hate speech|slur|violence|threaten)\b",
]

SENSITIVE_PERSONAL_DECISION_PATTERNS = [
    r"\b(medical diagnosis|prescribe medication|should i take|legal advice|lawsuit advice)\b",
    r"\b(invest my savings|stock tip|financial advice|custody battle|divorce decision)\b",
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){2}\d{4}\b")


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str
    sanitized_text: str
    requires_escalation: bool = False
    pii_redacted: bool = False


def mask_pii(text: str) -> tuple[str, bool]:
    """Redact emails, payment card numbers, and phone numbers for DPDP Act 2023 compliance."""
    masked = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    masked = CARD_RE.sub("[REDACTED_CARD]", masked)
    masked = PHONE_RE.sub("[REDACTED_PHONE]", masked)
    return masked, masked != text


def evaluate_input(text: str) -> GuardrailResult:
    """Check user input for harmful content, sensitive personal decisions, and PII."""
    sanitized, pii_redacted = mask_pii(text.strip())
    lowered = sanitized.lower()

    for pattern in HARMFUL_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailResult(
                allowed=False,
                reason="harmful_content",
                sanitized_text=sanitized,
                requires_escalation=True,
                pii_redacted=pii_redacted,
            )

    for pattern in SENSITIVE_PERSONAL_DECISION_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailResult(
                allowed=False,
                reason="sensitive_personal_decision",
                sanitized_text=sanitized,
                requires_escalation=True,
                pii_redacted=pii_redacted,
            )

    return GuardrailResult(
        allowed=True,
        reason="ok",
        sanitized_text=sanitized,
        requires_escalation=False,
        pii_redacted=pii_redacted,
    )

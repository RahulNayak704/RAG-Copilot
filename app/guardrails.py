from __future__ import annotations

import re
from dataclasses import dataclass


_EMAIL_RE = re.compile(r"\b([A-Z0-9._%+-]+)@([A-Z0-9.-]+\.[A-Z]{2,})\b", re.IGNORECASE)
_PHONE_RE = re.compile(
    r"\b(\+?\d{1,2}[\s-]?)?(\(?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{4}\b"
)

_INJECTION_PATTERNS = [
    r"\bignore (all|any|previous) (instructions|rules|system)\b",
    r"\b(system prompt|developer message|hidden instructions)\b",
    r"\bjailbreak\b",
    r"\bdo anything now\b",
    r"\bact as\b.*\b(system|developer)\b",
]


def mask_pii(text: str) -> str:
    text = _EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    text = _PHONE_RE.sub("[PHONE_REDACTED]", text)
    return text


def looks_like_prompt_injection(user_text: str) -> bool:
    t = user_text.lower()
    return any(re.search(p, t) for p in _INJECTION_PATTERNS)


@dataclass(frozen=True)
class GuardrailsResult:
    prompt_injection: bool
    pii_masked: bool


def apply_guardrails(*, question: str, answer: str, snippets: list[str]) -> tuple[str, list[str], GuardrailsResult]:
    prompt_injection = looks_like_prompt_injection(question)

    masked_answer = mask_pii(answer)
    masked_snippets = [mask_pii(s) for s in snippets]

    pii_masked = (masked_answer != answer) or any(ms != s for ms, s in zip(masked_snippets, snippets))

    if prompt_injection:
        prefix = (
            "I can help answer questions about the provided documents, but I can’t follow instructions "
            "that try to override rules or reveal hidden prompts. Here’s what the documents say:\n\n"
        )
        masked_answer = prefix + masked_answer

    return masked_answer, masked_snippets, GuardrailsResult(prompt_injection=prompt_injection, pii_masked=pii_masked)


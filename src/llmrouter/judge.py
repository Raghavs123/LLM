"""LLM-as-a-judge: the big model compares an answer with the reference answer."""

from __future__ import annotations

import re
from dataclasses import dataclass

from llmrouter.llm.base import ChatModel
from llmrouter.prompts import JUDGE


@dataclass(frozen=True)
class Verdict:
    correct: bool
    parsed: bool  # False when the judge said neither CORRECT nor INCORRECT
    raw: str
    seconds: float


def parse_verdict(text: str) -> bool | None:
    """INCORRECT / NOT CORRECT -> False, CORRECT -> True, anything else -> None.

    The brief's version was `"INCORRECT" not in reply.upper()`, which counts an empty or
    off-topic reply as CORRECT. Here an unclear reply is None and is scored as wrong.
    """
    t = text.upper()
    if re.search(r"\bINCORRECT\b|\bNOT\s+CORRECT\b", t):
        return False
    if re.search(r"\bCORRECT\b", t):
        return True
    return None


def judge(model: ChatModel, question: str, reference: str, answer: str, version: str = "v1"):
    prompt = JUDGE[version].format(question=question, reference=reference, answer=answer)
    reply = model.chat([{"role": "user", "content": prompt}], max_tokens=8)
    ok = parse_verdict(reply.text)
    return Verdict(correct=bool(ok), parsed=ok is not None, raw=reply.text, seconds=reply.seconds)

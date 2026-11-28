"""The router: decide SMALL or BIG for one question.

Two kinds of router:
* classifier router  - ask the small model "EASY or HARD?" (prompt version v1 or v2)
* rules + classifier - a regular expression sends obvious hard questions (code, maths,
                       "why", "compare") straight to the big model with no model call;
                       everything else goes to the classifier.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from llmrouter.llm.base import ChatModel
from llmrouter.prompts import CLASSIFY

# Words that almost always mean "needs several steps" in our question set.
HARD_RULE = re.compile(
    r"\b(python|sql|code|function|print|bug|complexity|why|compare|explain|solve|calculate)\b"
    r"|\d+\s*[-+*/x%]\s*\d+",  # arithmetic such as 3 * 4, 20%
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Route:
    label: str  # "EASY" or "HARD"
    role: str  # "small" or "big": which model answers
    raw: str  # what the classifier actually said ("" when a rule decided)
    rule: bool  # True when the regex decided and no model was called
    seconds: float  # time spent deciding (counts as latency)
    input_tokens: int = 0
    output_tokens: int = 0


def parse_label(text: str) -> str | None:
    """First EASY/HARD word in the reply wins. None if neither word appears.

    The brief's version was `"HARD" in reply.upper()`, which also sends "EASY (not hard)"
    to the big model; taking the first word is closer to what the model meant.
    """
    found = re.search(r"\b(EASY|HARD)\b", text.upper())
    return found.group(1) if found else None


def classify(small: ChatModel, question: str, version: str = "v1") -> Route:
    prompt = CLASSIFY[version].format(question=question)
    reply = small.chat([{"role": "user", "content": prompt}], max_tokens=8)
    label = parse_label(reply.text)
    if label is None:  # unclear reply: play safe and use the big model
        label = "HARD"
    return Route(
        label=label,
        role="big" if label == "HARD" else "small",
        raw=reply.text,
        rule=False,
        seconds=reply.seconds,  # the model call, timed by the client (a lazy load is excluded)
        input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens,
    )


def rule_route(question: str) -> Route | None:
    start = time.perf_counter()
    if HARD_RULE.search(question):
        return Route("HARD", "big", "", True, time.perf_counter() - start)
    return None

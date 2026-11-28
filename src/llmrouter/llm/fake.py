"""An offline stand-in model for tests, CI and quick demos. It never calls a network.

* As a classifier it says HARD when the question has a "hard-looking" keyword.
* As a judge it says CORRECT when the answer contains the reference's first word.
* As an answerer it returns the reference for the questions it "knows", otherwise a wrong
  answer. The factory lets fake-small know only the easy questions and fake-big know all.
* `seconds` is a fixed, made-up latency that is reported, not slept.
"""

from __future__ import annotations

import re

from llmrouter.llm.base import Reply

HARD_WORDS = re.compile(r"\b(code|python|sql|why|compare|solve|how many|average|sum)\b", re.I)


class FakeModel:
    def __init__(self, name: str, seconds: float, known: dict[str, str] | None = None) -> None:
        self.name = name
        self.seconds = seconds
        self.known = known or {}
        self.calls = 0

    def chat(self, messages: list[dict], max_tokens: int) -> Reply:
        self.calls += 1
        prompt = messages[-1]["content"]
        if "Reference answer:" in prompt:
            text = _judge(prompt)
        elif "EASY or HARD" in prompt:
            question = prompt.rsplit("Question:", 1)[-1]
            text = "HARD" if HARD_WORDS.search(question) else "EASY"
        else:
            text = self.known.get(prompt.strip(), "I am not sure, maybe 42.")
        return Reply(
            text=text,
            model=self.name,
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
            seconds=self.seconds,
        )


def _judge(prompt: str) -> str:
    ref = prompt.split("Reference answer:", 1)[1].split("\n", 1)[0]
    got = prompt.split("Model answer:", 1)[1].rsplit("\n", 1)[0]
    words = re.findall(r"\w+", ref.lower())
    return "CORRECT" if words and words[0] in re.findall(r"\w+", got.lower()) else "INCORRECT"

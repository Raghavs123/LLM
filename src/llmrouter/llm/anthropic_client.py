"""Claude via the official Anthropic SDK.   pip install -e ".[anthropic]"

Template - not run while building this repo (no API key on the build machine).
Run it yourself:  ANTHROPIC_API_KEY=...  ROUTER_PROVIDER=anthropic  llmrouter run

Choices:
* small = claude-haiku-5-5, big (and judge) = claude-opus-5-5 (see config.DEFAULT_MODELS).
* No temperature / top_p / top_k: current Claude models reject sampling parameters.
* effort "low": the classifier and the judge answer with one word, and the FAQ-style answers
  are short. Raise it (ROUTER_EFFORT is not wired; edit EFFORT) if hard answers look rushed.
* Opus 5.5 gets the server-side refusal fallback; Haiku has none, so a refusal is returned
  as text and the judge will mark it INCORRECT.
"""

from __future__ import annotations

import time

import anthropic

from llmrouter.llm.base import Reply

EFFORT = "low"


class AnthropicModel:
    def __init__(self, name: str) -> None:
        self.name = name
        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant` profile

    def chat(self, messages: list[dict], max_tokens: int) -> Reply:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        kwargs = dict(
            model=self.name,
            max_tokens=max(max_tokens, 1024),  # leave room for adaptive thinking
            output_config={"effort": EFFORT},
            messages=turns,
        )
        if system:
            kwargs["system"] = system
        start = time.perf_counter()
        if self.name.startswith("claude-opus"):
            resp = self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            resp = self._client.messages.create(**kwargs)
        seconds = time.perf_counter() - start
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return Reply(
            text=text,
            model=resp.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            seconds=seconds,
            finish="stop" if resp.stop_reason == "end_turn" else str(resp.stop_reason),
        )

"""The one interface every model client implements: chat(messages) -> Reply."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float  # wall-clock time of this one call, measured by the client
    finish: str = "stop"  # "stop" = finished; "length" = cut off by the token limit


class ChatModel(Protocol):
    name: str  # model id, e.g. "Qwen/Qwen2.5-0.5B-Instruct" or "claude-haiku-5-5"

    def chat(self, messages: list[dict], max_tokens: int) -> Reply: ...

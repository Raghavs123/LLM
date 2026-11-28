"""Any OpenAI-compatible chat server.   pip install -e ".[openai]"

Template - not run while building this repo (no keys and no Ollama on the build machine).
The same client works for many free tiers and local servers, because they all speak the
OpenAI Chat Completions format. Examples (check each provider's docs for current model names):

  Groq        ROUTER_OPENAI_BASE_URL=https://api.groq.com/openai/v1
              ROUTER_OPENAI_API_KEY_ENV=GROQ_API_KEY
  Gemini      ROUTER_OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
              ROUTER_OPENAI_API_KEY_ENV=GEMINI_API_KEY
  Ollama      ROUTER_OPENAI_BASE_URL=http://localhost:11434/v1   (any non-empty key works)
  OpenAI      leave ROUTER_OPENAI_BASE_URL empty, key in OPENAI_API_KEY

Then set ROUTER_PROVIDER=openai, ROUTER_SMALL_MODEL=... and ROUTER_BIG_MODEL=...
Free tiers limit requests per minute: set ROUTER_SLEEP_S=4 and let the result cache resume.
"""

from __future__ import annotations

import os
import time

from openai import OpenAI

from llmrouter.llm.base import Reply


class OpenAICompatModel:
    def __init__(self, name: str, base_url: str | None, api_key_env: str) -> None:
        if not name:
            raise ValueError("set ROUTER_SMALL_MODEL and ROUTER_BIG_MODEL for provider 'openai'")
        self.name = name
        self._client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "unset"))

    def chat(self, messages: list[dict], max_tokens: int) -> Reply:
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.name, messages=messages, max_tokens=max_tokens
        )
        seconds = time.perf_counter() - start
        choice = resp.choices[0]
        usage = resp.usage
        return Reply(
            text=(choice.message.content or "").strip(),
            model=self.name,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            seconds=seconds,
            finish=choice.finish_reason or "stop",
        )

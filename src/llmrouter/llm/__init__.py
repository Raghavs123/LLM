"""Model clients. build_models() returns {"small": ..., "big": ..., "judge": ...}."""

from __future__ import annotations

from collections.abc import Callable

from llmrouter.config import Settings
from llmrouter.llm.base import ChatModel, Reply

__all__ = ["ChatModel", "LazyModel", "Reply", "build_models"]


class LazyModel:
    """Loads a local model on its first chat() call, then makes one untimed warm-up call.

    So a model that a command never uses is never loaded (a re-judging run needs only the
    judge: ~6 GB less RAM), and loading/warm-up time never ends up in a measured latency
    (every client measures Reply.seconds inside its own chat()).
    """

    def __init__(self, name: str, make: Callable[[], ChatModel]) -> None:
        self.name = name
        self._make = make
        self._model: ChatModel | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> ChatModel:
        if self._model is None:
            self._model = self._make()
            self._model.chat([{"role": "user", "content": "Say OK."}], max_tokens=4)  # warm-up
        return self._model

    def chat(self, messages: list[dict], max_tokens: int) -> Reply:
        return self.load().chat(messages, max_tokens)


def build_models(settings: Settings, cases=None) -> dict[str, ChatModel]:
    names = {"small": settings.small, "big": settings.big, "judge": settings.judge}
    cache: dict[str, ChatModel] = {}  # the judge usually IS the big model: load it once

    def make(name: str) -> ChatModel:
        if name in cache:
            return cache[name]
        if settings.provider == "local":
            from llmrouter.llm.local import LocalModel

            model = LazyModel(
                name,
                lambda: LocalModel(
                    name, device=settings.device, threads=settings.threads, dtype=settings.dtype
                ),
            )
        elif settings.provider == "fake":
            from llmrouter.llm.fake import FakeModel

            easy_only = name == settings.small
            known = {
                c.question: c.reference for c in (cases or []) if c.level == "easy" or not easy_only
            }
            model = FakeModel(name, seconds=0.2 if easy_only else 1.0, known=known)
        elif settings.provider == "anthropic":
            from llmrouter.llm.anthropic_client import AnthropicModel

            model = AnthropicModel(name)
        else:
            from llmrouter.llm.openai_compat import OpenAICompatModel

            model = OpenAICompatModel(name, settings.openai_base_url, settings.openai_api_key_env)
        cache[name] = model
        return model

    return {role: make(name) for role, name in names.items()}

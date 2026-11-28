"""All settings in one place (12-factor style: environment variables or a .env file).

Every variable starts with ROUTER_, for example ROUTER_PROVIDER=anthropic or ROUTER_SLEEP_S=4.
API keys are NOT stored here: each provider SDK reads its own variable
(ANTHROPIC_API_KEY, OPENAI_API_KEY / GROQ_API_KEY ...).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["local", "fake", "anthropic", "openai"]

# (small model, big model) used when ROUTER_SMALL_MODEL / ROUTER_BIG_MODEL are empty
DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "local": ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"),
    "fake": ("fake-small", "fake-big"),
    "anthropic": ("claude-haiku-5-5", "claude-opus-5-5"),
    "openai": ("", ""),  # OpenAI-compatible servers (Groq, Gemini, Ollama ...): set both names
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ROUTER_", env_file=".env", extra="ignore")

    # --- models -----------------------------------------------------------------------------
    provider: Provider = "local"
    small_model: str | None = None  # empty = DEFAULT_MODELS[provider][0]
    big_model: str | None = None  # empty = DEFAULT_MODELS[provider][1]
    judge_model: str | None = None  # empty = the big model (as in the project brief)
    openai_base_url: str | None = None  # e.g. https://api.groq.com/openai/v1
    openai_api_key_env: str = "OPENAI_API_KEY"  # name of the variable that holds the key

    # --- generation -------------------------------------------------------------------------
    max_answer_tokens: int = Field(384, ge=16, le=4096)
    device: Literal["cpu", "cuda", "auto"] = "cpu"  # local provider only
    dtype: Literal["bfloat16", "float32", "float16"] = "bfloat16"  # local provider only
    threads: int | None = None  # local provider: torch threads (None = torch default)
    sleep_s: float = Field(0.0, ge=0.0)  # pause after each API call (free tiers: try 4)

    # --- prompts (versions are in llmrouter/prompts.py) ---------------------------------------
    judge_prompt: Literal["v1", "v2"] = "v1"

    # --- files ------------------------------------------------------------------------------
    questions_path: Path = Path("questions.jsonl")
    results_dir: Path = Path("results")
    reports_dir: Path = Path("reports")

    @field_validator("small_model", "big_model", "judge_model", "openai_base_url", mode="before")
    @classmethod
    def _empty_means_none(cls, v):
        return None if isinstance(v, str) and v.strip().lower() in ("", "none") else v

    @property
    def small(self) -> str:
        return self.small_model or DEFAULT_MODELS[self.provider][0]

    @property
    def big(self) -> str:
        return self.big_model or DEFAULT_MODELS[self.provider][1]

    @property
    def judge(self) -> str:
        return self.judge_model or self.big


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

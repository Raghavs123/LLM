"""HTTP API.   Run:  llmrouter serve   then open http://127.0.0.1:8000/docs"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from llmrouter import __version__
from llmrouter.config import Settings, get_settings
from llmrouter.prompts import ANSWER_SYSTEM
from llmrouter.routing import classify, rule_route


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["What is the capital of Peru?"])
    router: str = Field("v1", pattern=r"^(v1|v2|rules)$")


class AskResponse(BaseModel):
    label: str
    model: str
    rule: bool
    answer: str
    route_s: float
    answer_s: float
    total_s: float
    output_tokens: int


def create_app(settings: Settings | None = None, models: dict | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from llmrouter.llm import build_models

        app.state.models = models or build_models(settings or get_settings())
        yield

    app = FastAPI(title="LLM Router", version=__version__, lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models(request: Request) -> dict:
        return {role: m.name for role, m in request.app.state.models.items()}

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> dict:
        # plain `def`: FastAPI runs it in a thread pool, so blocking model calls are fine
        m = request.app.state.models
        route = (rule_route(body.question) if body.router == "rules" else None) or classify(
            m["small"], body.question, "v1" if body.router == "rules" else body.router
        )
        reply = m[route.role].chat(
            [
                {"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": body.question},
            ],
            max_tokens=(settings or get_settings()).max_answer_tokens,
        )
        return {
            "label": route.label,
            "model": m[route.role].name,
            "rule": route.rule,
            "answer": reply.text,
            "route_s": round(route.seconds, 4),
            "answer_s": round(reply.seconds, 4),
            "total_s": round(route.seconds + reply.seconds, 4),
            "output_tokens": reply.output_tokens,
        }

    return app


app = create_app()

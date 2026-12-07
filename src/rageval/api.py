from __future__ import annotations
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .service import Service, build_service
from .telemetry import Telemetry


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Source(BaseModel):
    chunk_id: str
    paper_id: str
    title: str
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    reason: str
    gate_score: float
    sources: list[Source]
    invalid_citations: list[str]
    uncited: bool
    latency_ms: float
    model: str


def create_app(factory: Callable[[], Service] = build_service) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = factory()
        app.state.telemetry = Telemetry()
        yield

    app = FastAPI(title="rag-eval", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        s: Service = request.app.state.service
        return {"status": "ok", "n_chunks": s.n_chunks, "llm_model": s.model}

    @app.get("/metrics")
    def metrics(request: Request):
        return request.app.state.telemetry.snapshot()

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest, request: Request):
        s: Service = request.app.state.service
        tel: Telemetry = request.app.state.telemetry
        try:
            r = s.rag.answer(req.question)
        except Exception:
            tel.record_error()
            raise HTTPException(status_code=502, detail="generation backend error")
        tel.record(r.latency_s, r.reason)
        sources = [
            Source(chunk_id=c, paper_id=c.rsplit("_c", 1)[0],
                   title=s.title_of.get(c.rsplit("_c", 1)[0], ""),
                   snippet=s.text_of[c][:300])
            for c in r.valid_citations
        ]
        return QueryResponse(
            answer=r.answer, abstained=r.abstained, reason=r.reason,
            gate_score=r.gate_score, sources=sources,
            invalid_citations=r.invalid_citations, uncited=r.uncited,
            latency_ms=r.latency_s * 1000, model=s.model,
        )

    return app


app = create_app()

"""
reliablerag_api.py

FastAPI backend for ReliableRAG.

    POST /query    retrieve (and optionally answer) with version-aware reliability
    GET  /health   index and component status

Run from the backend/ folder:

    pip install uvicorn
    uvicorn reliablerag_api:app --reload

Interactive docs: http://127.0.0.1:8000/docs

The retrieval modes are the same table the evaluator uses (evaluation.evaluator.SYSTEMS),
so the API and the experiments can never drift apart.
"""

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from evaluation.evaluator import SYSTEMS, _short_source

Mode = Literal["standard", "reliable", "reliable_v2", "reliable_wide"]


# ----------------------------------------------------------------------
# Request / response models
# ----------------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(5, ge=1, le=20)
    mode: Mode = "reliable"
    generate: bool = True


class SourceInfo(BaseModel):
    rank: int
    technology: str
    version: str
    source: str
    similarity: float
    reliability_score: float
    is_latest: bool
    is_versioned: bool
    snippet: str


class QueryResponse(BaseModel):
    question: str
    mode: str
    answer: Optional[str] = None
    version_warning: Optional[str] = None
    conflict: Dict[str, Any]
    latest_versions: Dict[str, str]
    sources: List[SourceInfo]
    citation_report: str


class HealthResponse(BaseModel):
    status: str
    vectors: int
    technologies: Dict[str, List[str]]
    latest_versions: Dict[str, str]
    modes: List[str]
    generation_available: bool


# ----------------------------------------------------------------------
# App factory
# ----------------------------------------------------------------------
def create_app(retriever=None, builder=None, generator=None, formatter=None) -> FastAPI:
    """
    Dependencies are injectable (used by tests). When omitted they are created
    once at startup. The generator is created lazily, so the API still serves
    retrieval-only requests when GEMINI_API_KEY is missing.
    """
    state: Dict[str, Any] = {
        "retriever": retriever,
        "builder": builder,
        "generator": generator,
        "formatter": formatter,
        "generator_error": None,
    }

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["retriever"] is None:
            from rag.retrieval.version_aware_retriever import VersionAwareRetriever

            state["retriever"] = VersionAwareRetriever()
        if state["builder"] is None:
            from rag.generation.context_builder import ContextBuilder

            state["builder"] = ContextBuilder()
        if state["formatter"] is None:
            from rag.generation.citation_formatter import CitationFormatter

            state["formatter"] = CitationFormatter()
        yield

    app = FastAPI(
        title="ReliableRAG API",
        description="Version-aware retrieval-augmented answers over versioned documentation.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

    def get_generator():
        """Create the Gemini generator on first use; remember a failure."""
        if state["generator"] is None:
            try:
                from rag.generation.answer_generator import AnswerGenerator

                state["generator"] = AnswerGenerator()
            except Exception as exc:  # missing key, missing package, ...
                state["generator_error"] = f"{type(exc).__name__}: {exc}"
                raise HTTPException(
                    status_code=503,
                    detail=f"Answer generation unavailable ({state['generator_error']}). "
                    "Use generate=false for retrieval only.",
                )
        return state["generator"]

    # ------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        r = state["retriever"]
        if r is None:
            raise HTTPException(status_code=503, detail="retriever not loaded")

        return HealthResponse(
            status="ok",
            vectors=int(r.index.ntotal),
            technologies=r.version_catalog,
            latest_versions=r.latest_versions,
            modes=list(SYSTEMS),
            generation_available=state["generator"] is not None
            or state["generator_error"] is None,
        )

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        r = state["retriever"]
        if r is None:
            raise HTTPException(status_code=503, detail="retriever not loaded")

        cfg = SYSTEMS[request.mode]

        result = r.retrieve(
            request.question,
            top_k=request.top_k,
            use_reliability=cfg["use_reliability"],
            rank_by=cfg["rank_by"],
            candidate_k=cfg.get("candidate_k"),
        )
        docs = result.documents
        builder = state["builder"]

        answer: Optional[str] = None
        warning: Optional[str] = None

        if cfg["rich_context"]:
            warning = builder.build_warning(result)

        if request.generate:
            generator = get_generator()
            context = (
                builder.build_context(docs, retrieval=result, include_reliability=True)
                if cfg["rich_context"]
                else builder.build_context(docs)
            )
            try:
                answer = generator.generate(
                    request.question, context, warning=warning
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Answer generation failed: {type(exc).__name__}: {exc}",
                )

        sources = [
            SourceInfo(
                rank=d["rank"],
                technology=str(d["metadata"].get("technology", "")),
                version=str(d["metadata"].get("version", "")),
                source=_short_source(d["metadata"].get("source", "")),
                similarity=round(d["similarity"], 4),
                reliability_score=d["reliability_score"],
                is_latest=d["is_latest"],
                is_versioned=d["is_versioned"],
                snippet=" ".join(d["text"].split())[:300],
            )
            for d in docs
        ]

        return QueryResponse(
            question=request.question,
            mode=request.mode,
            answer=answer,
            version_warning=warning,
            conflict=result.conflict,
            latest_versions=result.latest_versions,
            sources=sources,
            citation_report=state["formatter"].format(docs, result.warnings),
        )

    return app


app = create_app()
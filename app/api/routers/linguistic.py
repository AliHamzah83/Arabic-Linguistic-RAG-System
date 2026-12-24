"""Arabic letter-conditioned linguistic RAG endpoints."""

from __future__ import annotations

import logging
import sqlite3
from typing import Literal, TypeVar

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.api.dependencies.answering import get_answering_service
from app.api.dependencies.indexing import get_linguistic_corpus_indexing_service
from src.answering import (
    AnswerGenerationService,
    LinguisticGenerationError,
    LinguisticGenerationResult,
    ResearchComparisonResult,
)
from src.linguistic_corpus import LinguisticCorpusIndexingService
from src.research_evaluation import (
    DEFAULT_EVALUATION_DB,
    HumanRatings,
    get_human_evaluation_summary,
    save_human_evaluation,
)

router = APIRouter(prefix="/api/v1/linguistic", tags=["linguistic-rag"])
logger = logging.getLogger(__name__)
GenerationResultT = TypeVar(
    "GenerationResultT",
    LinguisticGenerationResult,
    ResearchComparisonResult,
)


def _ensure_corpus_indexed(service: AnswerGenerationService) -> tuple[int, int]:
    indexer = LinguisticCorpusIndexingService(
        retrieval_service=service.retrieval_service,
    )
    return indexer.ensure_indexed()


def _attach_index_status(
    result: GenerationResultT,
    corpus_counts: tuple[int, int],
) -> GenerationResultT:
    if result.retrieval_diagnostics is None:
        raise RuntimeError("Generation response is missing retrieval diagnostics")
    corpus_entry_count, indexed_corpus_entries = corpus_counts
    diagnostics = result.retrieval_diagnostics.model_copy(
        update={
            "corpus_entry_count": corpus_entry_count,
            "indexed_corpus_entries": indexed_corpus_entries,
        }
    )
    updates: dict[str, object] = {"retrieval_diagnostics": diagnostics}
    if isinstance(result, ResearchComparisonResult):
        if result.baseline_retrieval_diagnostics is not None:
            updates["baseline_retrieval_diagnostics"] = (
                result.baseline_retrieval_diagnostics.model_copy(
                    update={
                        "corpus_entry_count": corpus_entry_count,
                        "indexed_corpus_entries": indexed_corpus_entries,
                    }
                )
            )
        if result.rag_retrieval_diagnostics is not None:
            updates["rag_retrieval_diagnostics"] = (
                result.rag_retrieval_diagnostics.model_copy(
                    update={
                        "corpus_entry_count": corpus_entry_count,
                        "indexed_corpus_entries": indexed_corpus_entries,
                    }
                )
            )
    return result.model_copy(update=updates)


class LinguisticGenerationRequest(BaseModel):
    required_letters: str | list[str] = Field(
        description="Arabic letters, for example 'ر ، ي ، س' or ['ر', 'ي', 'س']"
    )
    pattern: str = Field(default="عبارة عربية فصيحة", min_length=1, max_length=120)
    top_k: int = Field(default=5, ge=1, le=20)


class CorpusIndexingResponse(BaseModel):
    status: Literal["indexed"] = "indexed"
    example_count: int
    indexed_vectors: int
    embedding_model: str


class ResearchComparisonRequest(LinguisticGenerationRequest):
    """Request both a no-RAG baseline and retrieval-augmented generation."""


class HumanEvaluationRequest(BaseModel):
    experiment_id: str = Field(min_length=1, max_length=80)
    evaluator_id: str = Field(default="anonymous", min_length=1, max_length=120)
    required_letters: list[str] = Field(min_length=1)
    baseline_sentence: str = Field(min_length=1)
    rag_sentence: str = Field(min_length=1)
    baseline_ratings: HumanRatings
    rag_ratings: HumanRatings


@router.post("/generate", response_model=LinguisticGenerationResult)
async def generate_linguistic_sentence(
    payload: LinguisticGenerationRequest,
    service: AnswerGenerationService = Depends(get_answering_service),
) -> LinguisticGenerationResult:
    """Generate a concise Arabic sentence containing every required letter."""
    try:
        corpus_counts = await run_in_threadpool(_ensure_corpus_indexed, service)
        result = await run_in_threadpool(
            service.generate_sentence,
            payload.required_letters,
            pattern=payload.pattern,
            top_k=payload.top_k,
        )
        return _attach_index_status(result, corpus_counts)
    except LinguisticGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - external LLM/vector services
        logger.exception("Linguistic generation failed")
        raise HTTPException(
            status_code=503, detail="Linguistic generation service unavailable"
        ) from exc


@router.post("/llm-only", response_model=LinguisticGenerationResult)
async def generate_llm_only_sentence(
    payload: LinguisticGenerationRequest,
    service: AnswerGenerationService = Depends(get_answering_service),
) -> LinguisticGenerationResult:
    """Generate a sentence without indexing or retrieving linguistic examples."""
    try:
        return await run_in_threadpool(
            service.generate_sentence_llm_only,
            payload.required_letters,
            pattern=payload.pattern,
        )
    except LinguisticGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - external LLM service
        logger.exception("LLM-only linguistic generation failed")
        raise HTTPException(
            status_code=503, detail="LLM-only generation service unavailable"
        ) from exc


@router.post("/research/compare", response_model=ResearchComparisonResult)
async def compare_generations(
    payload: ResearchComparisonRequest,
    service: AnswerGenerationService = Depends(get_answering_service),
) -> ResearchComparisonResult:
    """Return no-RAG and RAG generations for paired human assessment."""
    try:
        corpus_counts = await run_in_threadpool(_ensure_corpus_indexed, service)
        result = await run_in_threadpool(
            service.compare_sentences,
            payload.required_letters,
            pattern=payload.pattern,
            top_k=payload.top_k,
        )
        return _attach_index_status(result, corpus_counts)
    except LinguisticGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - external LLM/vector services
        logger.exception("Research comparison generation failed")
        raise HTTPException(
            status_code=503, detail="Research comparison service unavailable"
        ) from exc


@router.post("/research/evaluations", status_code=201)
def submit_human_evaluation(payload: HumanEvaluationRequest) -> dict[str, str]:
    """Store paired 1-5 human ratings for correctness, fluency, naturalness, and relevance."""
    try:
        save_human_evaluation(
            experiment_id=payload.experiment_id,
            evaluator_id=payload.evaluator_id,
            required_letters=payload.required_letters,
            baseline_sentence=payload.baseline_sentence,
            rag_sentence=payload.rag_sentence,
            baseline_ratings=payload.baseline_ratings,
            rag_ratings=payload.rag_ratings,
        )
    except (OSError, sqlite3.Error) as exc:
        logger.exception("Unable to persist human evaluation")
        raise HTTPException(status_code=500, detail="Unable to persist human evaluation") from exc
    return {"status": "saved", "experiment_id": payload.experiment_id}


@router.get("/research/evaluations/summary")
def human_evaluation_summary() -> dict[str, object]:
    """Aggregate human ratings, including the mean composite score, by system."""
    return {"results": get_human_evaluation_summary(DEFAULT_EVALUATION_DB)}


@router.post("/corpus/index", response_model=CorpusIndexingResponse)
async def index_linguistic_corpus(
    service: LinguisticCorpusIndexingService = Depends(get_linguistic_corpus_indexing_service),
) -> CorpusIndexingResponse:
    """Embed and persist the packaged Arabic linguistic corpus into Qdrant."""
    try:
        examples, summary = await run_in_threadpool(service.index)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail=f"Unable to index linguistic corpus: {exc}"
        ) from exc
    except Exception as exc:  # pragma: no cover - embedding/vector services
        logger.exception("Linguistic corpus indexing failed")
        raise HTTPException(
            status_code=503, detail="Linguistic corpus indexing service unavailable"
        ) from exc
    return CorpusIndexingResponse(
        example_count=len(examples),
        indexed_vectors=summary.performance.chunk_count,
        embedding_model=summary.model_name,
    )

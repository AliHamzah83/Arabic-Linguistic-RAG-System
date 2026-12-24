"""Document indexing dependency wiring for the FastAPI API."""

from __future__ import annotations

from app.api.dependencies.retrieval import (
    LINGUISTIC_COLLECTION_NAME,
    get_document_retrieval_service,
    get_retrieval_service,
)
from src.indexing import DocumentIndexingService
from src.linguistic_corpus import LinguisticCorpusIndexingService


def get_indexing_service() -> DocumentIndexingService:
    """Construct the indexing service with the shared retrieval infrastructure."""
    return DocumentIndexingService(retrieval_service=get_document_retrieval_service())


def get_linguistic_corpus_indexing_service() -> LinguisticCorpusIndexingService:
    """Construct the curated linguistic-corpus indexer on the shared RAG stack."""
    return LinguisticCorpusIndexingService(
        retrieval_service=get_retrieval_service(collection_name=LINGUISTIC_COLLECTION_NAME)
    )

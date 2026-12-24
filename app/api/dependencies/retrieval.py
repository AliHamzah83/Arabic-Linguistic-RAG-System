"""Retrieval dependency wiring for the FastAPI API."""

from __future__ import annotations

from functools import lru_cache

from src.core.settings import get_settings
from src.embeddings import EMBEDDING_DIMENSIONS, EmbeddingService
from src.storage.qdrant_store import QdrantVectorStore, RetrievalService

LINGUISTIC_COLLECTION_NAME = "arabic_linguistic_corpus_e5_small"
DOCUMENT_COLLECTION_NAME = "arabic_documents_e5_small"


@lru_cache(maxsize=4)
def get_retrieval_service(*, collection_name: str | None = None) -> RetrievalService:
    """Reuse retrieval and embedding resources for each configured collection."""
    settings = get_settings()
    vector_store = QdrantVectorStore(
        collection_name=collection_name or settings.qdrant_collection_name,
        vector_size=EMBEDDING_DIMENSIONS,
        timeout=settings.qdrant_timeout,
    )
    embedding_service = EmbeddingService(expected_dimensions=EMBEDDING_DIMENSIONS)
    return RetrievalService(embedding_service=embedding_service, vector_store=vector_store)


def get_document_retrieval_service() -> RetrievalService:
    """Keep legacy PDF retrieval isolated from the linguistic corpus collection."""
    return get_retrieval_service(collection_name=DOCUMENT_COLLECTION_NAME)

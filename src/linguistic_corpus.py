"""Loading and indexing curated Arabic linguistic examples."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.chunking import TextChunk
from src.storage.qdrant_store import IndexingSummary, RetrievalService

CorpusCategory = Literal[
    "proverb",
    "wisdom",
    "classical_expression",
    "literary_phrase",
    "high_quality_sentence",
    "educational_sentence",
    "scientific_sentence",
    "social_sentence",
    "motivational_sentence",
    "ethical_sentence",
    "historical_style",
    "formal_arabic",
    "descriptive_sentence",
    "argumentative_sentence",
    "reflective_sentence",
]

DEFAULT_CORPUS_PATH = Path("data/linguistic_corpus.json")


class LinguisticExample(BaseModel):
    """A short, sourced example in the linguistic retrieval corpus."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    category: CorpusCategory
    source: str = Field(min_length=1)


class LinguisticCorpusIndexingService:
    """Validate the curated corpus and index examples through the shared RAG stack."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        corpus_path: str | Path = DEFAULT_CORPUS_PATH,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.corpus_path = Path(corpus_path)

    def index(self) -> tuple[list[LinguisticExample], IndexingSummary]:
        examples = load_linguistic_corpus(self.corpus_path)
        document_id = hashlib.sha256(self.corpus_path.read_bytes()).hexdigest()
        chunks = [
            TextChunk(
                chunk_id=hashlib.sha256(f"{document_id}:{example.id}".encode()).hexdigest(),
                document_id=document_id,
                chunk_index=index,
                page_number=index + 1,
                strategy="recursive",
                text=example.text,
                source_text=example.text,
                estimated_token_count=max(1, len(example.text.split())),
                char_count=len(example.text),
                source_start=0,
                source_end=len(example.text),
                source_filename=self.corpus_path.name,
                page_language="arabic",
                extraction_method="curated",
                source_metadata={
                    "corpus_type": "arabic_linguistic",
                    "category": example.category,
                    "source": example.source,
                    "example_id": example.id,
                },
            )
            for index, example in enumerate(examples)
        ]
        return examples, self.retrieval_service.index_chunks(chunks)

    def ensure_indexed(self) -> tuple[int, int]:
        """Index the packaged corpus when the dedicated Qdrant collection is incomplete."""
        examples = load_linguistic_corpus(self.corpus_path)
        indexed_count = self.retrieval_service.vector_store.count_points()
        if indexed_count < len(examples):
            self.index()
            indexed_count = self.retrieval_service.vector_store.count_points()
        if indexed_count < len(examples):
            raise RuntimeError(
                f"Expected at least {len(examples)} indexed corpus entries, found {indexed_count}"
            )
        return len(examples), indexed_count


def load_linguistic_corpus(path: str | Path = DEFAULT_CORPUS_PATH) -> list[LinguisticExample]:
    """Load and validate a JSON array of Arabic linguistic examples."""
    corpus_path = Path(path)
    with corpus_path.open(encoding="utf-8") as corpus_file:
        payload = json.load(corpus_file)
    if not isinstance(payload, list):
        raise ValueError("The linguistic corpus must be a JSON array")
    examples = [LinguisticExample.model_validate(item) for item in payload]
    if not examples:
        raise ValueError("The linguistic corpus must contain at least one example")
    ids = [example.id for example in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("Linguistic corpus example IDs must be unique")
    return examples

"""Persistence and aggregation for paired human evaluations."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_EVALUATION_DB = Path("data/research_evaluations.sqlite3")


class HumanRatings(BaseModel):
    """Five-point human ratings for linguistic generation quality dimensions."""

    model_config = ConfigDict(extra="forbid")

    linguistic_correctness: int = Field(ge=1, le=5)
    fluency: int = Field(ge=1, le=5)
    naturalness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)


def save_human_evaluation(
    *,
    experiment_id: str,
    evaluator_id: str,
    required_letters: list[str],
    baseline_sentence: str,
    rag_sentence: str,
    baseline_ratings: HumanRatings,
    rag_ratings: HumanRatings,
    database_path: str | Path = DEFAULT_EVALUATION_DB,
) -> None:
    """Persist paired baseline/RAG ratings in a local SQLite research database."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(path) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS human_evaluations (
                id INTEGER PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                evaluator_id TEXT NOT NULL,
                required_letters TEXT NOT NULL,
                system TEXT NOT NULL CHECK(system IN ('baseline', 'rag')),
                sentence TEXT NOT NULL,
                linguistic_correctness INTEGER NOT NULL CHECK(linguistic_correctness BETWEEN 1 AND 5),
                fluency INTEGER NOT NULL CHECK(fluency BETWEEN 1 AND 5),
                naturalness INTEGER NOT NULL CHECK(naturalness BETWEEN 1 AND 5),
                relevance INTEGER NOT NULL CHECK(relevance BETWEEN 1 AND 5),
                created_at TEXT NOT NULL
            )"""
        )
        for system, sentence, ratings in (
            ("baseline", baseline_sentence, baseline_ratings),
            ("rag", rag_sentence, rag_ratings),
        ):
            connection.execute(
                """INSERT INTO human_evaluations (
                    experiment_id, evaluator_id, required_letters, system, sentence,
                    linguistic_correctness, fluency, naturalness, relevance, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    experiment_id,
                    evaluator_id,
                    "،".join(required_letters),
                    system,
                    sentence,
                    ratings.linguistic_correctness,
                    ratings.fluency,
                    ratings.naturalness,
                    ratings.relevance,
                    created_at,
                ),
            )


def get_human_evaluation_summary(
    database_path: str | Path = DEFAULT_EVALUATION_DB,
) -> list[dict[str, float | int | str]]:
    """Return mean ratings and sample counts for baseline and RAG generations."""
    path = Path(database_path)
    if not path.exists():
        return []
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT
                system,
                COUNT(*) AS sample_count,
                AVG(linguistic_correctness) AS linguistic_correctness,
                AVG(fluency) AS fluency,
                AVG(naturalness) AS naturalness,
                AVG(relevance) AS relevance,
                AVG(
                    (linguistic_correctness + fluency + naturalness + relevance) / 4.0
                ) AS human_evaluation_score
            FROM human_evaluations
            GROUP BY system
            ORDER BY system"""
        ).fetchall()
    return [dict(row) for row in rows]

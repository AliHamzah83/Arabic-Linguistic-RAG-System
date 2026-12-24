from __future__ import annotations

from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient
from fastapi.testclient import TestClient

from src.answering import (
    AnswerGenerationService,
    AnswerSource,
    LinguisticGenerationError,
    LinguisticGenerationResult,
    LinguisticQualityScores,
    RetrievalDiagnostics,
    _calculate_letter_coverage,
    _clean_retrieval_hits,
    _copies_example,
)
from app.api.dependencies.answering import get_answering_service
from app.main import app
from src.arabic_linguistics import missing_required_letters, parse_required_letters
from src.embeddings import EmbeddingService
from src.linguistic_corpus import (
    LinguisticCorpusIndexingService,
    load_linguistic_corpus,
)
from src.research_evaluation import (
    HumanRatings,
    get_human_evaluation_summary,
    save_human_evaluation,
)
from src.storage.qdrant_store import QdrantVectorStore, RetrievalHit, RetrievalService


class FixedEncoder:
    def encode(self, sentences, **_kwargs):
        return [[1.0, 0.0, 0.0] for _ in sentences]


class FixedChatCompletions:
    def __init__(self, answers: list[str]):
        self.answers = answers
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        answer = self.answers.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])


class FixedClient:
    def __init__(self, answers: list[str]):
        self.chat = SimpleNamespace(completions=FixedChatCompletions(answers))


def quality_response(
    *,
    linguistic_correctness: int = 4,
    naturalness: int = 4,
    semantic_meaningfulness: int = 4,
    originality: int = 4,
) -> str:
    return (
        "{"
        f'"linguistic_correctness": {linguistic_correctness}, '
        f'"naturalness": {naturalness}, '
        f'"semantic_meaningfulness": {semantic_meaningfulness}, '
        f'"originality": {originality}'
        "}"
    )


def test_required_arabic_letters_are_parsed_and_normalized():
    assert parse_required_letters("ر ، ي ، أ") == ["ر", "ي", "ا"]
    assert missing_required_letters("يسعى المرء إلى المعرفة", ["ي", "ر"]) == []
    assert missing_required_letters("يسعى إلى العلم", ["ر"]) == ["ر"]
    with pytest.raises(ValueError, match="one Arabic letter"):
        parse_required_letters("abc")
    with pytest.raises(ValueError, match="one Arabic letter"):
        parse_required_letters("r")


@pytest.mark.parametrize(
    ("sentence", "expected_coverage", "expected_missing"),
    [
        ("يرس", 100, []),
        ("يس", 200 / 3, ["ر"]),
        ("ي", 100 / 3, ["ر", "س"]),
    ],
)
def test_letter_coverage_is_calculated_from_found_required_letters(
    sentence, expected_coverage, expected_missing
):
    coverage, missing = _calculate_letter_coverage(sentence, ["ر", "ي", "س"])

    assert coverage == pytest.approx(expected_coverage)
    assert missing == expected_missing


@pytest.mark.parametrize(
    "sentence",
    [
        "يرسم الصبر الصبر الصبر الصبر طريقا نحو الأمل والعمل في الحياة.",
        "يرسم يرسم الصبر الصبر طريقا طريقا النجاح.",
    ],
)
def test_excessive_word_repetition_forces_three_quality_scores_to_one(sentence):
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=FixedClient([quality_response()]),
    )

    quality = service._evaluate_linguistic_quality(sentence, ["ر", "ي", "س"])

    assert quality is not None
    assert quality.linguistic_correctness == 1
    assert quality.naturalness == 1
    assert quality.semantic_meaningfulness == 1
    assert quality.originality == 4
    assert "تكررت الكلمات" in quality.naturalness_reasoning


def test_repetition_at_exactly_forty_percent_does_not_trigger_override():
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=FixedClient([quality_response()]),
    )

    quality = service._evaluate_linguistic_quality(
        "يرسم الصبر الصبر طريقا طريقا.",
        ["ر", "ي", "س"],
    )

    assert quality is not None
    assert quality.linguistic_correctness == 4
    assert quality.naturalness == 4
    assert quality.semantic_meaningfulness == 4


@pytest.mark.parametrize(
    "sentence",
    [
        "الحروف التي تبحث عنها هي: ر، ي، س، وتعتبر عبارة فصيحة في اللغة العربية.",
        "الحروف المطلوبة هي ر، ي، س.",
        "الجملة المطلوبة هي أن تكتب جملة عربية.",
        "أنت كاتب لغوي؛ اكتب جملة تتضمن ر، ي، س.",
        "ر، ي، س، وهي حروف جميلة.",
        "الحروف هي: ر، ي.",
    ],
)
def test_task_explanations_receive_minimum_quality_scores_without_llm_evaluation(sentence):
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=FixedClient([]),
    )

    quality = service._evaluate_linguistic_quality(sentence, ["ر", "ي", "س"])

    assert quality is not None
    assert quality.linguistic_correctness == 1
    assert quality.naturalness == 1
    assert quality.semantic_meaningfulness == 1
    assert service.client.chat.completions.requests == []


def test_generation_retries_after_task_explanation_instead_of_scoring_it_with_llm():
    client = FixedClient(
        [
            "الحروف التي تبحث عنها هي: ر، ي، س، وتعتبر عبارة فصيحة في اللغة العربية.",
            "يرسم الصبر طريق النجاح.",
            quality_response(),
        ]
    )
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence_llm_only(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريق النجاح."
    assert len(client.chat.completions.requests) == 3
    retry_prompt = client.chat.completions.requests[1]["messages"][1]["content"]
    assert "أخرج جملة عربية واحدة مباشرة" in retry_prompt
    assert "النص يشرح المهمة" not in retry_prompt


def test_packaged_corpus_covers_each_linguistic_category():
    examples = load_linguistic_corpus()

    assert len(examples) >= 1000
    assert {example.category for example in examples} == {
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
    }
    assert len({example.text for example in examples}) == len(examples)


def test_linguistic_corpus_uses_shared_embedding_and_qdrant_services(tmp_path):
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(
        '[{"id":"sample","text":"يرتقي الإنسان بالعلم والعمل.",'
        '"category":"wisdom","source":"حكمة عربية"}]',
        encoding="utf-8",
    )
    store = QdrantVectorStore(
        client=QdrantClient(location=":memory:"),
        collection_name="test_linguistic_corpus_index",
        vector_size=3,
    )
    retrieval = RetrievalService(
        embedding_service=EmbeddingService(expected_dimensions=3, encoder=FixedEncoder()),
        vector_store=store,
    )
    indexer = LinguisticCorpusIndexingService(
        retrieval_service=retrieval,
        corpus_path=corpus_path,
    )
    corpus_entry_count, indexed_entry_count = indexer.ensure_indexed()
    examples = load_linguistic_corpus(corpus_path)

    hits = retrieval.search(
        "عبارة عربية عن العلم",
        top_k=3,
        required_letters=["ر", "ي", "ض"],
    )
    assert len(examples) == 1
    assert corpus_entry_count == 1
    assert indexed_entry_count == 1
    assert store.count_points() == 1
    assert len(hits) == 1
    assert hits[0].text == "يرتقي الإنسان بالعلم والعمل."
    matching = retrieval.search(
        "عبارة عربية عن العلم",
        top_k=3,
        required_letters=["ر", "ي"],
    )
    assert len(matching) == 1
    assert matching[0].metadata["category"] == "wisdom"
    assert matching[0].metadata["source"] == "حكمة عربية"

    client = FixedClient(["يرى المرء نور العلم.", quality_response()])
    generation_service = AnswerGenerationService(
        retrieval_service=retrieval,
        model="test-model",
        client=client,
    )
    result = generation_service.generate_sentence(["ر", "ي"], top_k=3)

    assert result.supporting_examples[0].text == "يرتقي الإنسان بالعلم والعمل."
    assert result.supporting_examples[0].score > 0
    assert result.supporting_examples[0].required_letters_matched == 2
    assert result.supporting_examples[0].required_letters_total == 2
    assert result.supporting_examples[0].letter_overlap_percent == 100
    assert result.supporting_examples[0].final_score == pytest.approx(
        result.supporting_examples[0].score + 0.2
    )
    assert result.retrieval_diagnostics.retrieval_query == (
        "عبارة عربية فصيحة. أمثلة عربية فصيحة تحتوي الحروف المطلوبة: ر، ي"
    )
    generation_prompt = client.chat.completions.requests[0]["messages"][1]["content"]
    assert "يرتقي الإنسان بالعلم والعمل." in generation_prompt


def test_fallback_ranks_by_semantic_score_plus_letter_coverage_bonus():
    def hit(text: str, score: float) -> RetrievalHit:
        return RetrievalHit(
            chunk_id=text,
            document_id="corpus",
            text=text,
            score=score,
            page_number=1,
            source_filename="linguistic_corpus.json",
            source_text=text,
            source_metadata={},
            metadata={},
        )

    partial_match = hit("زهر", 0.8)
    full_match = hit("يرسم الصبر", 0.7)

    class VectorStore:
        def search(self, _vector, *, limit, required_letters=None):
            if required_letters:
                return []
            assert limit == 50
            return [partial_match, full_match]

    retrieval = RetrievalService(
        embedding_service=EmbeddingService(expected_dimensions=3, encoder=FixedEncoder()),
        vector_store=VectorStore(),
    )

    results = retrieval.search(
        "عبارة عربية فصيحة",
        top_k=2,
        required_letters=["ر", "ي", "س"],
    )

    assert [result.text for result in results] == ["يرسم الصبر", "زهر"]
    assert results[0].score == pytest.approx(0.7)
    assert results[0].final_score == pytest.approx(0.9)
    assert results[0].required_letters_matched == 3
    assert results[0].required_letters_total == 3
    assert results[0].letter_overlap_percent == 100
    assert results[1].score == pytest.approx(0.8)
    assert results[1].final_score == pytest.approx(0.8 + 0.2 / 3)
    assert results[1].required_letters_matched == 1
    assert results[1].letter_overlap_percent == pytest.approx(100 / 3)
    assert _clean_retrieval_hits(results) == results


def test_generation_retries_until_letters_are_covered_and_examples_are_not_copied():
    example = "الصديق وقت الضيق."
    generated = "يرسم الصبر طريقاً نحو النجاح."
    client = FixedClient(
        [
            "«الصديق وقت الضيق!»",
            quality_response(),
            generated,
            quality_response(),
        ]
    )

    class Retrieval:
        def search(self, _query, *, top_k=5, required_letters=None):
            assert required_letters == ["ر", "ي", "س"]
            return [
                SimpleNamespace(
                    document_id="example-1",
                    source_filename="linguistic_corpus.json",
                    page_number=1,
                    text=example,
                    score=0.9,
                    metadata={"category": "proverb", "source": "مثل عربي شائع"},
                )
            ][:top_k]

    service = AnswerGenerationService(
        retrieval_service=Retrieval(),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence("ر ، ي ، س")

    assert result.sentence == generated
    assert result.required_letters == ["ر", "ي", "س"]
    assert result.quality.letter_coverage_percent == 100
    assert result.quality.linguistic_correctness == 4
    assert result.quality.naturalness == 4
    assert result.quality.semantic_meaningfulness == 4
    assert result.quality.naturalness_reasoning == "تقدير آلي للطبيعية: 4/5."
    assert len(result.supporting_examples) == 1
    assert result.supporting_examples[0].category == "proverb"
    assert result.supporting_examples[0].text == example
    assert result.supporting_examples[0].score == 0.9
    assert len(client.chat.completions.requests) == 4
    generation_prompt = client.chat.completions.requests[0]["messages"][1]["content"]
    assert "الحروف المطلوبة: ر، ي، س" in generation_prompt
    assert "أمثلة للاستئناس دون نسخ:" in generation_prompt
    assert example in generation_prompt


@pytest.mark.parametrize(
    "leaked_output",
    [
        "اكتب جملة عربية واحدة موجزة.",
        "الحروف المطلوبة: ر، ي، س.",
        "النمط اللغوي: عبارة عربية فصيحة.",
        "اكتب عبارة عربية فصيحة.",
        "العبارة المطلوبة هي: يرسم الصبر طريقا.",
        "التعليمات: يرسم الصبر طريقا.",
        "التقييم السابق: يرسم الصبر طريقا.",
        "prompt: يرسم الصبر طريقا.",
        "instructions: يرسم الصبر طريقا.",
        "JSON: يرسم الصبر طريقا.",
        "markdown: يرسم الصبر طريقا.",
        "generated sentence: يرسم الصبر طريقا.",
        "راع النمط المطلوب واكتب عبارة موجزة.",
        "استخدم التراكيب العربية المألوفة.",
        "تجنب الترجمة الحرفية.",
        "يرسم الصبر طريقا.\nالتعليل: جملة سليمة.",
        '{"sentence": "يرسم الصبر طريقا."}',
        "Here is the generated sentence: يرسم الصبر طريقا.",
        "معايير الجودة تقيس سلامة الجملة.",
        "الحروف المعطاة هي ر، ي، س.",
        "سأكتب جملة تتضمن ر، ي، س.",
    ],
)
def test_prompt_leakage_is_retried_and_only_the_sentence_is_returned(leaked_output):
    client = FixedClient(
        [
            leaked_output,
            "يرسم الصبر طريقا.",
            quality_response(),
        ]
    )
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence_llm_only(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريقا."
    assert len(client.chat.completions.requests) == 3
    retry_prompt = client.chat.completions.requests[1]["messages"][1]["content"]
    assert leaked_output not in retry_prompt
    assert "أخرج جملة عربية واحدة مباشرة" in retry_prompt
    assert "4/5" not in retry_prompt
    assert "معايير الجودة" not in retry_prompt


def test_rag_generation_retries_prompt_leakage_and_returns_only_the_sentence():
    client = FixedClient(
        [
            "راع النمط المطلوب واستخدم التراكيب العربية المألوفة.",
            "يرسم الصبر طريقا.",
            quality_response(),
        ]
    )
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريقا."
    assert len(client.chat.completions.requests) == 3
    retry_prompt = client.chat.completions.requests[1]["messages"][1]["content"]
    assert "تجاهل المخرجات السابقة" in retry_prompt


def test_rag_generation_never_returns_leaked_candidate_after_three_retries():
    leaked_output = "راع النمط المطلوب واستخدم التراكيب العربية المألوفة."
    client = FixedClient([leaked_output] * 4)
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    with pytest.raises(LinguisticGenerationError, match="valid Arabic sentence"):
        service.generate_sentence(["ر", "ي", "س"])

    assert len(client.chat.completions.requests) == 4


def test_llm_only_does_not_return_prompt_leakage_after_retries():
    client = FixedClient(["اكتب جملة عربية واحدة موجزة."] * 4)
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    with pytest.raises(LinguisticGenerationError, match="valid Arabic sentence"):
        service.generate_sentence_llm_only(["ر", "ي", "س"])

    assert len(client.chat.completions.requests) == 4


def test_llm_only_retry_does_not_reveal_quality_evaluator_feedback():
    client = FixedClient(
        [
            "يسعى المرء نحو المجد.",
            quality_response(naturalness=2),
            "يرسم الصبر طريق النجاح.",
            quality_response(),
        ]
    )
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence_llm_only(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريق النجاح."
    retry_prompt = client.chat.completions.requests[2]["messages"][1]["content"]
    assert "ملاحظة داخلية" not in retry_prompt
    assert "4/5" not in retry_prompt
    assert "الطبيعية:" not in retry_prompt


def test_close_wording_to_retrieved_examples_is_rejected():
    example = SimpleNamespace(text="الصديق وقت الضيق.")

    assert _copies_example("الصديق وقت الشدة.", [example])
    assert not _copies_example("يرسم الصبر طريقا نحو النجاح.", [example])


def test_rag_evaluator_rejects_a_close_paraphrase_and_retries():
    example = "الصبر مفتاح الفرج."
    client = FixedClient(
        [
            "الصبر سبيل إلى الفوز.",
            quality_response(originality=2),
            "يسعى المرء إلى صناعة مستقبل مشرق.",
            quality_response(),
        ]
    )

    class Retrieval:
        def search(self, _query, *, top_k=5, required_letters=None):
            return [
                SimpleNamespace(
                    document_id="example-1",
                    source_filename="linguistic_corpus.json",
                    page_number=1,
                    text=example,
                    score=0.9,
                    metadata={"category": "wisdom", "source": "حكمة عربية"},
                )
            ]

    service = AnswerGenerationService(
        retrieval_service=Retrieval(),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence(["ر", "ي", "س"])

    assert result.sentence == "يسعى المرء إلى صناعة مستقبل مشرق."
    evaluation_prompt = client.chat.completions.requests[1]["messages"][1]["content"]
    assert example in evaluation_prompt
    retry_prompt = client.chat.completions.requests[2]["messages"][1]["content"]
    assert "تقدير آلي للأصالة: 2/5." in retry_prompt


def test_invalid_quality_json_retries_with_strict_prompt_then_returns_scores():
    client = FixedClient(
        [
            "يرسم الصبر طريقا نحو النجاح.",
            "الناتج: {invalid json}",
            "ليس JSON",
            "```json\n{invalid again}\n```",
            quality_response(),
        ]
    )
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريقا نحو النجاح."
    assert result.quality is not None
    assert result.quality.linguistic_correctness == 4
    assert len(client.chat.completions.requests) == 5
    for request in client.chat.completions.requests[1:]:
        response_format = request["response_format"]
        assert request["temperature"] == 0
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["strict"] is True
        assert set(response_format["json_schema"]["schema"]["properties"]) == {
            "linguistic_correctness",
            "naturalness",
            "semantic_meaningfulness",
            "originality",
        }
        assert "reasoning" not in str(response_format)


def test_invalid_quality_json_returns_sentence_and_logs_raw_output(caplog):
    caplog.set_level("DEBUG", logger="src.answering")
    invalid_responses = [
        "ليس JSON",
        "{invalid json}",
        "```json\n{invalid again}\n```",
        "still not JSON",
    ]
    answers = []
    for _ in range(4):
        answers.extend(["يرسم الصبر طريقا نحو النجاح.", *invalid_responses])
    client = FixedClient(answers)
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريقا نحو النجاح."
    assert result.quality is not None
    assert result.quality.linguistic_correctness == 1
    assert result.quality.naturalness == 1
    assert result.quality.semantic_meaningfulness == 1
    assert result.quality.originality == 1
    assert result.quality_warning is True
    assert result.quality_failure_reason == "invalid_json"
    assert "still not JSON" in result.quality_failure_diagnostic
    assert "raw_response='ليس JSON'" in caplog.text
    assert "raw_response='still not JSON'" in caplog.text
    assert "status=unavailable" in caplog.text
    assert "reason=invalid_json" in caplog.text
    assert len(client.chat.completions.requests) == 20


@pytest.mark.parametrize(
    "response",
    [
        f"```json\n{quality_response()}\n```",
        f"Here is the evaluation:\n{quality_response()}\nThat is all.",
    ],
)
def test_quality_json_parser_recovers_markdown_and_surrounding_text(response):
    assert AnswerGenerationService._parse_linguistic_quality_json(response).model_dump() == {
        "linguistic_correctness": 4,
        "naturalness": 4,
        "semantic_meaningfulness": 4,
        "originality": 4,
    }


def test_quality_evaluation_retries_after_timeout_and_recovers(caplog):
    caplog.set_level("WARNING", logger="src.answering")
    client = FixedClient(
        [
            "يرسم الصبر طريقا نحو النجاح.",
            quality_response(),
        ]
    )
    original_create = client.chat.completions.create
    quality_attempts = 0

    def timeout_once(**request):
        nonlocal quality_attempts
        if request["max_tokens"] == 320:
            quality_attempts += 1
            if quality_attempts == 1:
                raise TimeoutError("simulated evaluator timeout")
        return original_create(**request)

    client.chat.completions.create = timeout_once
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريقا نحو النجاح."
    assert result.quality is not None
    assert result.quality_failure_reason is None
    assert quality_attempts == 2
    assert "status=retry reason=timeout" in caplog.text
    assert "simulated evaluator timeout" in caplog.text


def test_quality_evaluation_reports_validation_error_after_retry(caplog):
    caplog.set_level("WARNING", logger="src.answering")
    client = FixedClient(["{}"] * 4)
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    quality = service._evaluate_linguistic_quality(
        "يرسم الصبر طريقا نحو النجاح.",
        ["ر", "ي", "س"],
    )

    assert quality is not None
    assert quality.linguistic_correctness == 1
    assert quality.naturalness == 1
    assert service._last_quality_failure_reason == "validation_error"
    assert len(client.chat.completions.requests) == 4
    assert "status=unavailable reason=validation_error" in caplog.text


def test_quality_evaluation_reports_model_failure_and_exposes_reason(caplog):
    caplog.set_level("WARNING", logger="src.answering")
    client = FixedClient(["يرسم الصبر طريقا نحو النجاح."])
    original_create = client.chat.completions.create
    quality_attempts = 0

    def evaluator_unavailable(**request):
        nonlocal quality_attempts
        if request["max_tokens"] == 320:
            quality_attempts += 1
            raise RuntimeError("simulated evaluator failure")
        return original_create(**request)

    client.chat.completions.create = evaluator_unavailable
    service = AnswerGenerationService(
        retrieval_service=SimpleNamespace(search=lambda *_args, **_kwargs: []),
        model="test-model",
        client=client,
    )

    quality = service._evaluate_linguistic_quality(
        "يرسم الصبر طريقا نحو النجاح.",
        ["ر", "ي", "س"],
    )

    assert quality is not None
    assert quality.linguistic_correctness == 1
    assert service._last_quality_failure_reason == "model_generation_failure"
    assert quality_attempts == 2
    assert "status=unavailable reason=model_generation_failure" in caplog.text
    assert "simulated evaluator failure" in caplog.text


def test_generation_returns_sentence_with_missing_letter_coverage():
    class Retrieval:
        def search(self, _query, *, top_k=5, required_letters=None):
            return []

    service = AnswerGenerationService(
        retrieval_service=Retrieval(),
        model="test-model",
        client=FixedClient(
            [
                "هذه جملة مفيدة.",
                quality_response(),
                "هذه جملة مفيدة.",
                quality_response(),
                "هذه جملة مفيدة.",
                quality_response(),
                "هذه جملة مفيدة.",
                quality_response(),
            ]
        ),
    )

    result = service.generate_sentence(["ر", "ي", "س"])

    assert result.sentence == "هذه جملة مفيدة."
    assert result.letter_coverage_percent == pytest.approx(100 / 3)
    assert result.missing_letters == ["ر", "س"]
    assert result.letter_coverage_warning is True
    assert len(service.client.chat.completions.requests) == 8


def test_generation_retries_until_semantic_quality_is_acceptable():
    class Retrieval:
        def search(self, _query, *, top_k=5, required_letters=None):
            return []

    service = AnswerGenerationService(
        retrieval_service=Retrieval(),
        model="test-model",
        client=FixedClient(
            [
                "يرسمن طريقا النجاح.",
                quality_response(semantic_meaningfulness=2),
                "يرسم الصبر طريق النجاح.",
                quality_response(),
            ]
        ),
    )

    result = service.generate_sentence(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريق النجاح."
    assert result.quality.semantic_meaningfulness == 4
    assert result.retrieval_diagnostics is not None
    assert result.retrieval_diagnostics.qdrant_hit_count == 0
    assert (
        result.retrieval_diagnostics.empty_reason
        == "Qdrant returned no hits for this query and required-letter filter."
    )


def test_low_originality_returns_sentence_and_quality_with_warning():
    class Retrieval:
        def search(self, _query, *, top_k=5, required_letters=None):
            return []

    client = FixedClient(
        [
            "يرسم الصبر طريقا نحو النجاح.",
            quality_response(originality=2),
        ]
        * 4
    )
    service = AnswerGenerationService(
        retrieval_service=Retrieval(),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence_llm_only(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريقا نحو النجاح."
    assert result.quality is not None
    assert result.quality.originality == 2
    assert result.quality_warning is False
    assert result.originality_warning is True
    assert len(client.chat.completions.requests) == 8


def test_generation_returns_a_low_quality_sentence_with_a_warning():
    class Retrieval:
        def search(self, _query, *, top_k=5, required_letters=None):
            return []

    service = AnswerGenerationService(
        retrieval_service=Retrieval(),
        model="test-model",
        client=FixedClient(
            [
                "يرسمن طريقا النجاح.",
                quality_response(linguistic_correctness=2),
                "يرسم الصبر طريق النجاح.",
                quality_response(
                    linguistic_correctness=3,
                ),
                "ترسم يسير نجاحا.",
                quality_response(linguistic_correctness=2),
                "يرسم نجاحا.",
                quality_response(linguistic_correctness=2),
            ]
        ),
    )

    result = service.generate_sentence(["ر", "ي", "س"])

    assert result.sentence == "يرسم نجاحا."
    assert result.quality is not None
    assert result.quality.linguistic_correctness == 2
    assert result.quality_warning is True
    assert len(service.client.chat.completions.requests) == 8


def test_generation_rejects_borderline_naturalness_using_score_feedback():
    class Retrieval:
        def search(self, _query, *, top_k=5, required_letters=None):
            return []

    client = FixedClient(
        [
            "السيد يرتدي رأسه بالسواد.",
            quality_response(naturalness=3),
            "يرسم الصبر طريقا نحو النجاح.",
            quality_response(),
        ]
    )
    service = AnswerGenerationService(
        retrieval_service=Retrieval(),
        model="test-model",
        client=client,
    )

    result = service.generate_sentence(["ر", "ي", "س"])

    assert result.sentence == "يرسم الصبر طريقا نحو النجاح."
    evaluation_prompt = client.chat.completions.requests[1]["messages"][0]["content"]
    assert "السيد يرتدي رأسه بالسواد" in evaluation_prompt
    assert "متحدث أصلي متمكن" in evaluation_prompt
    retry_prompt = client.chat.completions.requests[2]["messages"][1]["content"]
    assert "4/5" in retry_prompt
    assert "تقدير آلي للطبيعية: 3/5." in retry_prompt


def test_research_comparison_returns_baseline_rag_and_letter_coverage():
    class Retrieval:
        def search(self, _query, *, top_k=5, required_letters=None):
            return []

    service = AnswerGenerationService(
        retrieval_service=Retrieval(),
        model="test-model",
        client=FixedClient(
            [
                "يرسم الصبر طريقاً.",
                quality_response(),
                "يرسم الصبر طريقاً جديداً.",
                quality_response(naturalness=5),
            ]
        ),
    )

    result = service.compare_sentences(["ر", "ي", "س"])

    assert result.experiment_id
    assert result.baseline_sentence == "يرسم الصبر طريقاً."
    assert result.rag_sentence == "يرسم الصبر طريقاً جديداً."
    assert result.baseline_letter_coverage is True
    assert result.rag_letter_coverage is True
    assert result.baseline_letter_coverage_percent == 100
    assert result.rag_letter_coverage_percent == 100
    assert result.baseline_missing_letters == []
    assert result.rag_missing_letters == []
    assert result.baseline_quality.letter_coverage_percent == 100
    assert result.rag_quality.naturalness == 5
    assert result.baseline_supporting_examples == []
    assert result.rag_supporting_examples == []
    assert result.baseline_retrieval_diagnostics is not None
    assert result.baseline_retrieval_diagnostics.qdrant_hit_count == 0
    assert result.rag_retrieval_diagnostics is not None
    assert result.rag_retrieval_diagnostics.qdrant_hit_count == 0
    requests = service.client.chat.completions.requests
    assert requests[0]["messages"][0]["content"] != requests[2]["messages"][0]["content"]
    assert "أمثلة للاستئناس دون نسخ" not in requests[0]["messages"][1]["content"]
    assert "أمثلة للاستئناس دون نسخ" in requests[2]["messages"][1]["content"]
    assert "4/5" not in requests[0]["messages"][1]["content"]


def test_llm_only_generation_never_calls_retrieval():
    class Retrieval:
        def search(self, *_args, **_kwargs):
            raise AssertionError("LLM-only generation must not retrieve examples")

    service = AnswerGenerationService(
        retrieval_service=Retrieval(),
        model="test-model",
        client=FixedClient(["يرسم الصبر طريقاً.", quality_response()]),
    )

    result = service.generate_sentence_llm_only(["ر", "ي", "س"], pattern="مثل أو حكمة")

    assert result.sentence == "يرسم الصبر طريقاً."
    assert result.supporting_examples == []
    assert result.retrieval_diagnostics is not None
    assert result.retrieval_diagnostics.qdrant_hit_count == 0
    assert result.retrieval_diagnostics.supporting_example_count == 0
    user_prompt = service.client.chat.completions.requests[0]["messages"][1]["content"]
    assert "أمثلة للاستئناس" not in user_prompt
    assert "الأسلوب: مثل أو حكمة" in user_prompt


def test_human_evaluation_persists_paired_ratings_and_returns_averages(tmp_path):
    db_path = tmp_path / "research" / "ratings.sqlite3"
    save_human_evaluation(
        experiment_id="experiment-1",
        evaluator_id="reviewer",
        required_letters=["ر", "ي", "س"],
        baseline_sentence="يسير المسافر نحو النهر.",
        rag_sentence="يرسم الصبر طريق النجاح.",
        baseline_ratings=HumanRatings(
            linguistic_correctness=3,
            fluency=3,
            naturalness=2,
            relevance=3,
        ),
        rag_ratings=HumanRatings(
            linguistic_correctness=5,
            fluency=4,
            naturalness=5,
            relevance=4,
        ),
        database_path=db_path,
    )

    summary = get_human_evaluation_summary(db_path)

    assert len(summary) == 2
    by_system = {item["system"]: item for item in summary}
    assert by_system["baseline"]["sample_count"] == 1
    assert by_system["baseline"]["human_evaluation_score"] == 2.75
    assert by_system["rag"]["human_evaluation_score"] == 4.5


def test_linguistic_generation_api_returns_sentence_and_supporting_examples(monkeypatch):
    corpus_entry_count = len(load_linguistic_corpus())

    class FakeAnswering:
        retrieval_service = SimpleNamespace(
            vector_store=SimpleNamespace(count_points=lambda: corpus_entry_count)
        )

        def generate_sentence(self, required_letters, *, pattern, top_k):
            return LinguisticGenerationResult(
                required_letters=["ر", "ي", "س"],
                sentence="يرسم الصبر طريقاً نحو النجاح.",
                letter_coverage_percent=100,
                missing_letters=[],
                quality=LinguisticQualityScores(
                    letter_coverage_percent=100,
                    linguistic_correctness=4,
                    linguistic_correctness_reasoning="التركيب سليم نحويا وصرفيا.",
                    naturalness=4,
                    naturalness_reasoning="التعبير مألوف وسلس في الاستعمال.",
                    semantic_meaningfulness=4,
                    semantic_meaningfulness_reasoning="الجملة مترابطة وواضحة الدلالة.",
                    originality=4,
                    originality_reasoning="الصياغة مستقلة عن الأمثلة المرجعية.",
                ),
                model="test-model",
                supporting_examples=[
                    AnswerSource(
                        citation_id="[1]",
                        document_id="example-1",
                        filename="linguistic_corpus.json",
                        page_number=1,
                        text="يرتقي الإنسان بالعلم والعمل.",
                        score=0.87,
                        final_score=1.07,
                        required_letters_matched=3,
                        required_letters_total=3,
                        letter_overlap_percent=100,
                        category="wisdom",
                        source="حكمة عربية",
                    )
                ],
                retrieval_diagnostics=RetrievalDiagnostics(
                    qdrant_hit_count=1,
                    supporting_example_count=1,
                    retrieval_query=(
                        "عبارة عربية فصيحة. أمثلة عربية فصيحة تحتوي الحروف المطلوبة: ر، ي، س"
                    ),
                ),
            )

    monkeypatch.setitem(app.dependency_overrides, get_answering_service, FakeAnswering)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/linguistic/generate",
            json={"required_letters": "ر ، ي ، س"},
        )

    assert response.status_code == 200
    result = response.json()
    assert result["sentence"] == "يرسم الصبر طريقاً نحو النجاح."
    assert result["required_letters"] == ["ر", "ي", "س"]
    assert result["supporting_examples"][0]["score"] == 0.87
    assert result["supporting_examples"][0]["final_score"] == 1.07
    assert result["supporting_examples"][0]["required_letters_matched"] == 3
    assert result["supporting_examples"][0]["required_letters_total"] == 3
    assert result["supporting_examples"][0]["letter_overlap_percent"] == 100
    assert result["retrieval_diagnostics"] == {
        "corpus_entry_count": corpus_entry_count,
        "indexed_corpus_entries": corpus_entry_count,
        "qdrant_hit_count": 1,
        "supporting_example_count": 1,
        "retrieval_query": "عبارة عربية فصيحة. أمثلة عربية فصيحة تحتوي الحروف المطلوبة: ر، ي، س",
        "empty_reason": None,
    }
    app.dependency_overrides.pop(get_answering_service, None)


def test_llm_only_api_skips_corpus_indexing_and_retrieval(monkeypatch):
    class FakeAnswering:
        retrieval_service = SimpleNamespace(
            search=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("retrieval must not run")
            )
        )

        def generate_sentence_llm_only(self, required_letters, *, pattern):
            return LinguisticGenerationResult(
                required_letters=["ر", "ي", "س"],
                sentence="يرسم الصبر طريقاً.",
                letter_coverage_percent=100,
                missing_letters=[],
                quality=LinguisticQualityScores(
                    letter_coverage_percent=100,
                    linguistic_correctness=4,
                    linguistic_correctness_reasoning="التركيب سليم نحويا وصرفيا.",
                    naturalness=4,
                    naturalness_reasoning="التعبير مألوف وسلس في الاستعمال.",
                    semantic_meaningfulness=4,
                    semantic_meaningfulness_reasoning="الجملة مترابطة وواضحة الدلالة.",
                    originality=2,
                    originality_reasoning="الصياغة قريبة من الصيغ الشائعة.",
                ),
                originality_warning=True,
                model="test-model",
                supporting_examples=[],
                retrieval_diagnostics=RetrievalDiagnostics(
                    qdrant_hit_count=0,
                    supporting_example_count=0,
                    empty_reason="Retrieval skipped for LLM-only generation.",
                ),
            )

    monkeypatch.setattr(
        "app.api.routers.linguistic._ensure_corpus_indexed",
        lambda _service: (_ for _ in ()).throw(AssertionError("indexing must not run")),
    )
    monkeypatch.setitem(app.dependency_overrides, get_answering_service, FakeAnswering)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/linguistic/llm-only",
            json={"required_letters": "ر ، ي ، س"},
        )
    app.dependency_overrides.pop(get_answering_service, None)

    assert response.status_code == 200
    assert response.json()["sentence"] == "يرسم الصبر طريقاً."
    assert response.json()["originality_warning"] is True
    assert response.json()["quality"]["originality"] == 2
    assert response.json()["supporting_examples"] == []
    assert response.json()["retrieval_diagnostics"]["qdrant_hit_count"] == 0


def test_llm_only_api_does_not_report_invalid_generation_as_service_unavailable(
    monkeypatch,
):
    class FakeAnswering:
        def generate_sentence_llm_only(self, required_letters, *, pattern):
            raise LinguisticGenerationError("The LLM did not produce a valid Arabic sentence.")

    monkeypatch.setitem(app.dependency_overrides, get_answering_service, FakeAnswering)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/linguistic/llm-only",
            json={"required_letters": "ر ، ي ، س"},
        )
    app.dependency_overrides.pop(get_answering_service, None)

    assert response.status_code == 502


def test_linguistic_generation_api_returns_200_when_quality_is_unavailable(monkeypatch):
    class FakeAnswering:
        retrieval_service = SimpleNamespace()

        def generate_sentence(self, required_letters, *, pattern, top_k):
            return LinguisticGenerationResult(
                required_letters=["ر", "ي", "س"],
                sentence="هذه جملة مفيدة.",
                letter_coverage_percent=100 / 3,
                missing_letters=["ر", "س"],
                letter_coverage_warning=True,
                quality=None,
                quality_warning=True,
                model="test-model",
                supporting_examples=[],
                retrieval_diagnostics=RetrievalDiagnostics(
                    qdrant_hit_count=0,
                    supporting_example_count=0,
                ),
            )

    monkeypatch.setattr(
        "app.api.routers.linguistic._ensure_corpus_indexed",
        lambda _service: (0, 0),
    )
    monkeypatch.setitem(app.dependency_overrides, get_answering_service, FakeAnswering)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/linguistic/generate",
            json={"required_letters": "ر ، ي ، س"},
        )
    app.dependency_overrides.pop(get_answering_service, None)

    assert response.status_code == 200
    assert response.json()["sentence"] == "هذه جملة مفيدة."
    assert response.json()["letter_coverage_percent"] == pytest.approx(100 / 3)
    assert response.json()["missing_letters"] == ["ر", "س"]
    assert response.json()["letter_coverage_warning"] is True
    assert response.json()["quality"] is None
    assert response.json()["quality_warning"] is True

import json
import logging
from types import SimpleNamespace

import pytest

from app.evaluation import sprint4_checkpoint as runner
from app.evaluation.sprint4_compare import compare
from app.evaluation.sprint4_report import simple_section, summarize
from app.evaluation.sprint4_dev import materialize
from app.evaluation.sprint4_lexical_probe import probe


def test_retry_rate_limit_honours_retry_after(monkeypatch):
    sleeps = []
    monkeypatch.setattr(runner.time, "sleep", sleeps.append)

    class Limited(Exception):
        status_code = 429
        response = SimpleNamespace(headers={"retry-after": "12"})

    calls = iter([Limited(), "ok"])

    def request():
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    assert runner.retry(request) == "ok"
    assert sleeps == [12]


def test_retry_delay_honours_groq_minute_and_second_reset():
    exc = Exception("Rate limit reached. Please try again in 4m11.5s.")
    assert runner.retry_delay(exc, 0, 5) == 251.5
    assert runner.retry_delay(Exception("Please try again in 682.5ms."), 0, 0) == 0.6825


def test_retry_does_not_retry_authentication(monkeypatch):
    monkeypatch.setattr(runner.time, "sleep", lambda _: pytest.fail("should not retry"))

    class BadKey(Exception):
        status_code = 401

    def request():
        raise BadKey()

    with pytest.raises(BadKey):
        runner.retry(request)


def test_retry_does_not_repeat_oversized_request(monkeypatch):
    monkeypatch.setattr(runner.time, "sleep", lambda _: pytest.fail("should not retry"))

    class TooLarge(Exception):
        status_code = 429

    def request():
        raise TooLarge("Request too large for the output limit")

    with pytest.raises(TooLarge):
        runner.retry(request)


def test_checkpoint_save_is_valid_json(tmp_path):
    path = tmp_path / "tn-001.json"
    runner.save(path, {"answer": "الإجابة"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"answer": "الإجابة"}
    assert not path.with_suffix(".tmp").exists()


def test_report_flags_unanswerable_answers_and_counts_source_hits(tmp_path):
    record = {
        "id": "tn-001",
        "sample": {"language": "ar", "answerable": False},
        "answer": {"status": "answered"},
        "reference_sources": [],
        "retrieved_chunks": [],
        "scores": {},
    }
    runner.save(tmp_path / "tn-001.json", record)
    result = summarize(tmp_path)
    assert result["languages"]["ar"]["unanswerable_abstained"] == 0
    assert result["failed_cases"][0]["review_flags"] == ["unanswerable_answered"]


def test_report_counts_retrieved_and_cited_reference_provisions(tmp_path):
    chunk = {"chunk_id": "c1", "section": "Art. 2", "metadata": {"source": "official"}}
    record = {
        "id": "tn-002", "sample": {"language": "fr", "answerable": True},
        "answer": {"status": "answered", "citations": [{"chunk_id": "c1"}]},
        "reference_sources": [{"url": "official", "provision": "Article 2"}],
        "retrieved_chunks": [{"chunk": chunk}],
        "scores": {"faithfulness": 0.2, "answer_relevancy": 0.8, "llm_context_precision_with_reference": 0.9},
    }
    runner.save(tmp_path / "tn-002.json", record)
    result = summarize(tmp_path)
    language = result["languages"]["fr"]
    assert language["reference_url_in_retrieval"] == 1
    assert language["simple_section_in_retrieval"] == 1
    assert language["answer_cites_simple_reference_section"] == 1
    assert result["failed_cases"][0]["review_flags"] == ["low_faithfulness"]


def test_comparison_rejects_different_datasets(tmp_path):
    before = tmp_path / "before"
    after = tmp_path / "after"
    before.mkdir()
    after.mkdir()
    runner.save(before / "manifest.json", {"dataset_sha256": "one"})
    runner.save(after / "manifest.json", {"dataset_sha256": "two"})
    with pytest.raises(ValueError, match="dataset_sha256"):
        compare(before, after)


def test_simple_section_normalizes_only_unambiguous_article_labels():
    assert simple_section("Art. 2") == simple_section("Article 2")
    assert simple_section("Article premier") == "1"
    assert simple_section("Article 3, point 1") is None


def test_comparison_rejects_different_question_ids_even_if_counts_match(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    manifest = dict.fromkeys(("dataset_sha256", "corpus_sha256", "judge", "judge_max_tokens", "judge_reasoning_effort", "generator", "count"), "same")
    for directory, question_id in ((before, "tn-001"), (after, "tn-002")):
        runner.save(directory / "manifest.json", manifest)
        runner.save(directory / (question_id + ".json"), {"id": question_id})
    with pytest.raises(ValueError, match="question IDs differ"):
        compare(before, after)


def test_dev_subset_preserves_source_and_refuses_to_replace_different_output(tmp_path):
    dataset, selection, output = (tmp_path / name for name in ("dataset.jsonl", "ids.json", "dev.jsonl"))
    rows = [{"id": f"tn-{i:03d}", "question": f"question {i}"} for i in range(12)]
    original = "".join(json.dumps(row) + "\n" for row in rows)
    dataset.write_text(original, encoding="utf-8")
    selection.write_text(json.dumps({"ids": [row["id"] for row in rows[:10]]}), encoding="utf-8")
    materialize(dataset, selection, output)
    assert [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()] == rows[:10]
    assert dataset.read_text(encoding="utf-8") == original
    output.write_text("existing checkpoint data", encoding="utf-8")
    with pytest.raises(ValueError, match="Existing development dataset differs"):
        materialize(dataset, selection, output)


def test_evaluation_logging_redacts_credentials_and_exception_details(caplog):
    original = logging.getLogRecordFactory()
    secret = "example-secret-key"
    try:
        runner.redact_logging([secret])
        try:
            raise ValueError(secret)
        except ValueError:
            logging.getLogger("test.redaction").exception("credential %s", secret)
        assert secret not in caplog.text
        assert "[REDACTED]" in caplog.text
        assert "ValueError" in caplog.text
    finally:
        logging.setLogRecordFactory(original)


def test_lexical_probe_ranks_matching_french_and_arabic_text():
    chunks = [
        {"chunk_id": "fr", "text": "Le contrat de société est écrit"},
        {"chunk_id": "ar", "text": "عقد الشغل لمدة معينة"},
        {"chunk_id": "other", "text": "L'impôt est payable"},
    ]
    rows = [{"id": "one", "question": "contrat société"}, {"id": "two", "question": "عقد الشغل"}]
    assert [result["chunk_ids"][0] for result in probe(rows, chunks)] == ["fr", "ar"]

import json
from types import SimpleNamespace

import pytest

from app.evaluation import sprint4_checkpoint as runner
from app.evaluation.sprint4_compare import compare
from app.evaluation.sprint4_report import simple_section, summarize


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

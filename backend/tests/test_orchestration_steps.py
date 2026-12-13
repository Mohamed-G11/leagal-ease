"""Error-handling rules of the pipeline flow (no Prefect needed: runs in CI)."""
from pathlib import Path

import pytest

from app.core.experiment_config import ExperimentConfig
from app.orchestration import steps
from tests.test_e0 import make_pdf


class HTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


@pytest.mark.parametrize("exc,expected", [
    (ConnectionError("reset"), True), (TimeoutError(), True), (HTTPError(429), True), (HTTPError(503), True),
    (Exception("Max retries exceeded ... too many 500 error responses"), True),
    (HTTPError(401), False), (HTTPError(404), False), (ValueError("bad config"), False),
    (steps.DocumentError("broken.pdf"), False), (steps.QualityGateError("low"), False),
])
def test_only_transient_errors_are_retried(exc, expected):
    assert steps.is_transient(exc) is expected


def test_corpus_fingerprint_detects_changes(tmp_path):
    make_pdf(tmp_path / "a.pdf", ["Article 1. Texte de loi assez long pour un chunk de test."])
    state = tmp_path / "state.json"
    changed, fp = steps.corpus_changed(tmp_path, state, "c")
    assert changed
    steps.save_state(state, {"c": fp})
    assert steps.corpus_changed(tmp_path, state, "c")[0] is False
    assert steps.corpus_changed(tmp_path, state, "other_collection")[0] is True
    make_pdf(tmp_path / "b.pdf", ["Article 2. Un nouveau texte ajouté au corpus pour le test."])
    assert steps.corpus_changed(tmp_path, state, "c")[0] is True


def test_broken_and_empty_pdfs_raise_document_error(tmp_path):
    cfg, count = ExperimentConfig(), (lambda s: len(s.split()))
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"this is not a pdf")
    with pytest.raises(steps.DocumentError, match="unreadable"):
        steps.parse_document(broken, cfg, count)
    make_pdf(tmp_path / "empty.pdf", [""])
    with pytest.raises(steps.DocumentError, match="no extractable text"):
        steps.parse_document(tmp_path / "empty.pdf", cfg, count)
    make_pdf(tmp_path / "ok.pdf", ["Article 1. Un texte de loi suffisamment long pour produire un chunk."])
    assert steps.parse_document(tmp_path / "ok.pdf", cfg, count)


def test_failure_ratio_and_quality_gate():
    steps.check_failure_ratio(9, [{"file": "x.pdf"}], 0.2)  # 10 % failed: accepted
    with pytest.raises(steps.TooManyFailedDocuments):
        steps.check_failure_ratio(1, [{"file": "x.pdf"}, {"file": "y.pdf"}], 0.2)
    with pytest.raises(steps.TooManyFailedDocuments):
        steps.check_failure_ratio(0, [], 0.2)
    steps.check_quality({"recall_at_5": 0.9}, 0.5)
    with pytest.raises(steps.QualityGateError):
        steps.check_quality({"recall_at_5": 0.3}, 0.5)
    with pytest.raises(steps.QualityGateError):
        steps.check_quality({}, 0.5)


def test_state_file_survives_corruption(tmp_path: Path):
    bad = tmp_path / "s.json"
    bad.write_text("{not json", encoding="utf-8")
    assert steps.load_state(bad) == {}


def test_preflight_fails_fast_on_missing_key_or_file(tmp_path, monkeypatch):
    cfg = ExperimentConfig()
    cfg.query_transform.enabled = True
    files = [tmp_path / n for n in ("cfg.yaml", "seed.jsonl")]
    for f in files:
        f.write_text("x", encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(steps.ConfigError, match="GROQ_API_KEY"):
        steps.preflight(cfg, files[0], tmp_path, files[1], generation=False)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    steps.preflight(cfg, files[0], tmp_path, files[1], generation=False)  # ok now
    with pytest.raises(steps.ConfigError, match="dataset not found"):
        steps.preflight(cfg, files[0], tmp_path, tmp_path / "missing.jsonl", generation=False)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/x/y.mlflow")
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)
    with pytest.raises(steps.ConfigError, match="DagsHub"):
        steps.preflight(cfg, files[0], tmp_path, files[1], generation=False)
    assert not steps.is_transient(steps.ConfigError("x"))

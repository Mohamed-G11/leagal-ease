"""Full Prefect flow runs on a temporary local Prefect server (skipped when Prefect is not installed)."""
import json

import pytest

prefect = pytest.importorskip("prefect")

import mlflow  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from prefect.testing.utilities import prefect_test_harness  # noqa: E402

from app.orchestration import flow as fl  # noqa: E402
from app.orchestration import steps  # noqa: E402
from tests.test_e0 import FakeEmbedder, make_pdf  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    with prefect_test_harness():
        yield


@pytest.fixture
def project(tmp_path, monkeypatch):
    from qdrant_client import QdrantClient

    pdfs = tmp_path / "raw"
    pdfs.mkdir()
    make_pdf(pdfs / "Loi RNE.pdf", [
        "Article 1. Le registre national des entreprises est un registre public tenu par le centre.",
        "Article 5. Toute societe doit etre inscrite au registre dans un delai de dix jours.",
    ])
    make_pdf(pdfs / "Loi CNSS.pdf", ["Article 3. La pension de vieillesse est servie a partir de soixante ans."])
    (pdfs / "broken.pdf").write_bytes(b"not a pdf at all")
    dataset = tmp_path / "seed.jsonl"
    dataset.write_text("\n".join(json.dumps(x) for x in [
        {"id": "q1", "question": "delai inscription registre societe", "doc_id": "loi_rne", "pages": [2],
         "lang": "fr", "category": "factual"},
        {"id": "q2", "question": "pension de vieillesse", "doc_id": "loi_cnss", "pages": [1],
         "lang": "fr", "category": "factual"},
    ]), encoding="utf-8")
    config = tmp_path / "cfg.yaml"
    config.write_text(f"name: E1_flow_test\nretrieval: {{mode: hybrid}}\nqdrant: {{path: '{tmp_path / 'q'}', "
                      f"collection: flow_test}}\n", encoding="utf-8")

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    monkeypatch.setattr(fl, "make_embedder", lambda cfg: FakeEmbedder())
    # a new client per run, as in production: the flow must close it (local mode = one client per folder)
    monkeypatch.setattr(fl, "make_client", lambda cfg: QdrantClient(path=cfg.qdrant.path))
    # no waiting between retries in tests
    for name in ("register", "promote", "evaluate", "index", "load_embedder"):
        monkeypatch.setattr(fl, name, getattr(fl, name).with_options(retry_delay_seconds=0))
    params = {"config": str(config), "pdf_dir": str(pdfs), "dataset": str(dataset),
              "state_file": str(tmp_path / "state.json"), "max_failed_ratio": 0.5}
    yield params


def test_broken_pdf_is_skipped_model_registered_then_unchanged_corpus_skips(project):
    summary = fl.legalease_pipeline(**project)
    assert summary["status"] == "completed" and summary["failed_documents"] == 1
    assert summary["documents"] == 3 and summary["recall_at_5"] == 1.0
    assert summary["model_version"] == "1" and summary["promoted"] is True
    assert str(MlflowClient().get_model_version_by_alias("legalease-rag", "champion").version) == "1"

    again = fl.legalease_pipeline(**project)  # continuous training: nothing changed
    assert again == {"status": "skipped", "reason": "corpus unchanged"}


def test_quality_gate_blocks_registration(project):
    state = fl.legalease_pipeline(**{**project, "min_recall_at_5": 1.01}, return_state=True)
    assert state.is_failed()
    with pytest.raises(steps.QualityGateError):
        state.result()
    assert MlflowClient().search_model_versions("name='legalease-rag'") == []


def test_too_many_broken_documents_fail_the_run(project, tmp_path):
    state = fl.legalease_pipeline(**{**project, "max_failed_ratio": 0.1}, return_state=True)
    assert state.is_failed()
    with pytest.raises(steps.TooManyFailedDocuments):
        state.result()


def test_transient_registry_error_is_retried(project, monkeypatch):
    calls = {"n": 0}
    real = steps.register

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("DagsHub reset the connection")
        return real(*args, **kwargs)

    monkeypatch.setattr(steps, "register", flaky)
    summary = fl.legalease_pipeline(**project)
    assert calls["n"] == 2 and summary["model_version"] == "1"


def test_non_transient_error_is_not_retried(project, monkeypatch):
    calls = {"n": 0}

    def bad(*args, **kwargs):
        calls["n"] += 1
        raise ValueError("wrong config")

    monkeypatch.setattr(steps, "register", bad)
    state = fl.legalease_pipeline(**project, return_state=True)
    assert state.is_failed() and calls["n"] == 1


def test_missing_groq_key_fails_before_indexing(project, monkeypatch, tmp_path):
    from pathlib import Path

    cfg_path = Path(project["config"])
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8") + "query_transform: {enabled: true}\n", encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    called = {"embedder": 0}
    monkeypatch.setattr(fl, "make_embedder", lambda cfg: called.__setitem__("embedder", 1) or FakeEmbedder())
    state = fl.legalease_pipeline(**project, return_state=True)
    assert state.is_failed() and called["embedder"] == 0  # nothing heavy was started
    with pytest.raises(steps.ConfigError, match="GROQ_API_KEY"):
        state.result()

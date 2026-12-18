import json
import sys
from types import SimpleNamespace

import pytest

from app.evaluation.ragas_live import CaptureRetriever, checkpoint_path, write_json
from app.evaluation.ragas_report import main, summarize


def test_capture_and_checkpoint_summary(tmp_path):
    class Retriever:
        def retrieve(self, question, k=None, filters=None):
            return [SimpleNamespace(chunk=SimpleNamespace(text="source"))]

    capture = CaptureRetriever(Retriever())
    capture.retrieve("question")
    assert capture.contexts == ["source"]
    write_json(tmp_path / "manifest.json", {"judge": "test"})
    write_json(checkpoint_path(tmp_path, "id"), {"id": "id", "scores": {"faithfulness": 0.5}})
    manifest, metrics = summarize(tmp_path)
    assert manifest == {"judge": "test"}
    assert metrics["faithfulness"] == 0.5
    assert metrics["context_recall_count"] == 0
    assert json.loads(checkpoint_path(tmp_path, "id").read_text())["id"] == "id"


def test_mlflow_report_refuses_missing_experiment(tmp_path, monkeypatch):
    write_json(tmp_path / "manifest.json", {})
    calls = []
    client = SimpleNamespace(get_experiment_by_name=lambda name: None)
    fake_mlflow = SimpleNamespace(
        set_tracking_uri=lambda uri: None,
        tracking=SimpleNamespace(MlflowClient=lambda: client),
        start_run=lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/example/project.mlflow")
    monkeypatch.setattr(sys, "argv", ["ragas_report", str(tmp_path), "--log-mlflow"])
    with pytest.raises(SystemExit, match="MLflow logging failed"):
        main()
    assert not calls

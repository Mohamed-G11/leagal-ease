import json
from types import SimpleNamespace

from app.evaluation.ragas_live import CaptureRetriever, checkpoint_path, write_json
from app.evaluation.ragas_report import summarize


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

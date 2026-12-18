import json
from pathlib import Path

import pytest

from app.evaluation.improvement import start_if_drift


def test_drift_gate_calls_existing_flow_without_registration(tmp_path, monkeypatch):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"metrics": [{"metric_name": "DriftedColumnsCount(drift_share=0.5)",
                                            "value": {"count": 2, "share": 0.5}}]}))
    assert start_if_drift(report, Path("unused"), tmp_path, Path("unused"), min_share=0.9)["status"] == "skipped"
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    (tmp_path / "document.pdf").touch()
    data = tmp_path / "reviewed.jsonl"
    data.write_text(json.dumps({"id": "q1", "question": "Question?", "doc_id": "document", "pages": [1]}) + "\n")
    config = Path(__file__).resolve().parents[2] / "experiments/E1_hybrid_rag/hend-evaluation.yaml"
    calls = []
    result = start_if_drift(report, config, tmp_path, data, flow=lambda **kw: calls.append(kw) or {"status": "ok"})
    assert result["status"] == "flow_invoked"
    assert calls[0]["register_model"] is False
    assert calls[0]["promote_model"] is False
    assert calls[0]["recreate"] is False
    data.write_text("{}\n")
    with pytest.raises(ValueError):
        start_if_drift(report, config, tmp_path, data, flow=lambda **kw: None)

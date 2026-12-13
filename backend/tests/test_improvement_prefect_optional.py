"""Exercise the gate against the team's flow with its existing fake-model fixture."""
import json
from pathlib import Path

import pytest

pytest.importorskip("prefect")

from app.evaluation.improvement import start_if_drift  # noqa: E402
from app.orchestration import flow as team_flow  # noqa: E402
from tests.test_orchestration_flow import prefect_server, project  # noqa: E402, F401


def test_drift_gate_invokes_team_flow_without_registration(project, tmp_path, monkeypatch):  # noqa: F811
    config = Path(project["config"])
    config.write_text(config.read_text(encoding="utf-8").replace("flow_test}", "legalease_hend_test}"),
                      encoding="utf-8")
    monkeypatch.setenv("QDRANT_URL", "http://example.invalid:6333")
    report = tmp_path / "drift.json"
    report.write_text(json.dumps({"metrics": [{"metric_name": "DriftedColumnsCount(drift_share=0.5)",
                                              "value": {"count": 2, "share": 0.5}}]}))

    def invoke(**kwargs):
        return team_flow.legalease_pipeline(**kwargs, state_file=project["state_file"], max_failed_ratio=0.5)

    result = start_if_drift(report, config, Path(project["pdf_dir"]), Path(project["dataset"]), flow=invoke)
    assert result["status"] == "flow_invoked"
    assert result["flow"]["status"] == "completed"
    assert "model_version" not in result["flow"]

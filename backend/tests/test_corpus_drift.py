import json

import pytest

from app.evaluation.corpus_drift import drift_summary, features


def test_extracts_non_content_features(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps({"text": "some legal text", "lang": "fr", "section": "Article 1"}),
                    encoding="utf-8")
    assert features(path) == [{"language": "fr", "characters": 15, "words": 3, "has_section": "True"}]
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        features(path)


def test_drift_summary_fails_closed_if_report_is_missing():
    result = {"metrics": [{"metric_name": "DriftedColumnsCount(drift_share=0.5)",
                           "value": {"count": 2.0, "share": 0.5}}]}
    assert drift_summary(result) == {"drifted_features": 2, "drift_share": 0.5}
    with pytest.raises(ValueError):
        drift_summary({})

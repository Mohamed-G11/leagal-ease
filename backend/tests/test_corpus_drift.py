import json

import pytest

from app.evaluation.corpus_drift import features


def test_extracts_non_content_features(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps({"text": "some legal text", "lang": "fr", "section": "Article 1"}),
                    encoding="utf-8")
    assert features(path) == [{"language": "fr", "characters": 15, "words": 3, "has_section": "True"}]
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        features(path)

import importlib.util
from pathlib import Path

script = Path(__file__).resolve().parents[2] / "data" / "sprint4_citation_review.py"
spec = importlib.util.spec_from_file_location("sprint4_citation_review", script)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_compound_provision_selects_amended_article_and_suffix():
    assert review.key("Article premier, article 6-3 nouveau") == ("6-3", "")
    assert review.key("Article 2, article 30 quinquies") == ("30", "quinquies")
    assert review.key("الفصل 2، الفصل 30 ثالثا من مجلة الشغل") == ("30", "ثالثا")


def test_candidates_do_not_claim_subprovision_grounding():
    chunks = [{"source": "url", "section": "Art. 3", "text": "Article 3 : text", "chunk_id": "a", "page": 1}]
    rows = [{"id": "tn-003", "answerable": True, "sources": [{"url": "url", "provision": "Article 3, point 1"}]}]
    result = review.review(chunks, rows)
    assert result[0]["sources"][0]["labeled_candidates"][0]["chunk_id"] == "a"
    assert "grounded" not in result[0]

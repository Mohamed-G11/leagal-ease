import pytest

from app.evaluation.legal_mapping import map_item, reviewed_for_retrieval, valid_documents


def test_candidate_missing_and_ambiguous():
    item = {"id": "x", "question": "?", "sources": [{"url": "u", "provision": "Art. 2"}]}
    assert map_item(item, {"u": {"d"}}, {("d", "article 2"): {3}})["mapping_status"] == "candidate"
    assert map_item(item, {}, {})["mapping_status"] == "unresolved"
    assert map_item(item, {"u": {"d"}}, {("d", "article 2"): {3, 4}})["mapping_status"] == "ambiguous"


def test_review_only_accepts_extracted_candidates():
    item = {"id": "x", "question": "?", "sources": [{"url": "u", "provision": "Article 2"}]}
    row = map_item(item, {"u": {"d"}}, {("d", "article 2"): {3}})
    assert reviewed_for_retrieval([row], {}) == []
    assert reviewed_for_retrieval([row], {"x": {"doc_id": "d", "page": 3}})[0]["pages"] == [3]
    with pytest.raises(ValueError):
        reviewed_for_retrieval([row], {"x": {"doc_id": "d", "page": 4}})


def test_inventory_requires_a_matching_pdf_and_ingestion_id(tmp_path):
    (tmp_path / "Law.pdf").touch()
    inventory = [{"file_name": "Law.pdf", "doc_id": "law", "source": "u"},
                 {"file_name": "Missing.pdf", "doc_id": "missing", "source": "v"},
                 {"file_name": "Law.pdf", "doc_id": "wrong", "source": "w"}]
    assert dict(valid_documents(inventory, tmp_path)) == {"u": {"law"}}

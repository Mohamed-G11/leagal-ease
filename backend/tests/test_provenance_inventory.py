import pytest

from app.ingestion.temp_ingest import load_provenance


def test_source_inventory_and_conflicts(tmp_path):
    inventory = tmp_path / "inventory.csv"
    inventory.write_text("file_name,source,title\nlaw.pdf,https://example.test/law,Law\n", encoding="utf-8")
    assert load_provenance(inventory)["law.pdf"] == {
        "source_url": "https://example.test/law", "source_title": "Law"}
    inventory.write_text("file_name,source,title\nlaw.pdf,https://example.test/one,Law\n"
                         "law.pdf,https://example.test/two,Law\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_provenance(inventory)

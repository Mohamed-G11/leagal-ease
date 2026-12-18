import pymupdf
import pytest

from app.core.experiment_config import ExperimentConfig
from app.ingestion.temp_ingest import load_provenance, pdf_to_chunks


def test_source_inventory_and_conflicts(tmp_path):
    inventory = tmp_path / "inventory.csv"
    inventory.write_text("file_name,source,title\nlaw.pdf,https://example.test/law,Law\n", encoding="utf-8")
    assert load_provenance(inventory)["law.pdf"] == {
        "source_url": "https://example.test/law", "source_title": "Law"}
    inventory.write_text("file_name,source,title\nlaw.pdf,https://example.test/one,Law\n"
                         "law.pdf,https://example.test/two,Law\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_provenance(inventory)


def test_ingestion_retains_source_and_page(tmp_path):
    pdf = tmp_path / "law.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Article 2 : The legal text contains a long enough source passage for the parser.")
    doc.save(pdf)
    doc.close()
    cfg = ExperimentConfig(name="fixture")
    chunks = pdf_to_chunks(pdf, cfg, lambda text: len(text.split()), {"source_url": "https://example.test/law"})
    assert chunks[0].doc_id == "law"
    assert chunks[0].page == 1
    assert chunks[0].metadata == {"source_file": "law.pdf", "source_url": "https://example.test/law"}

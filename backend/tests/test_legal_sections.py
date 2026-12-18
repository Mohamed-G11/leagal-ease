from app.ingestion.temp_ingest import section_parts


def test_article_suffix_and_arabic_headings():
    text = "Article 30 quater : texte\nArticle 30 quinquies : texte\nالفصل ٢ مكرر : نص"
    sections = [name for name, _ in section_parts(text) if name]
    assert sections == ["Article 30 quater", "Article 30 quinquies", "الفصل ٢ مكرر"]


def test_unheaded_material_is_preserved():
    assert section_parts("ordinary text") == [(None, "ordinary text")]

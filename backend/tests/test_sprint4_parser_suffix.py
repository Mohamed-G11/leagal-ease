from app.ingestion.sprint4_parser import ARTICLE_PATTERN, normalize_section


def test_french_article_suffixes_are_separate_headings():
    text = "Article 30 quater : text\nArticle 30 quinquies : text\nArticle 30 sexies : text\n"
    assert [normalize_section(m.group(1)) for m in ARTICLE_PATTERN.finditer(text)] == [
        "Article 30 quater",
        "Article 30 quinquies",
        "Article 30 sexies",
    ]

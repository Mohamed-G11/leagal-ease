from app.ingestion.temp_ingest import chunk_text


def test_short_legal_articles_are_retained():
    text = "Article 2 : texte court."
    assert chunk_text(text, 500, 50, lambda value: len(value.split()), min_length=0) == [text]

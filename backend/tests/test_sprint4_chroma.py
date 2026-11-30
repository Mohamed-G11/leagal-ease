import json
from types import SimpleNamespace

import pytest

from app.retrieval import sprint4_chroma


def test_retriever_converts_chroma_results_and_keeps_source(monkeypatch):
    row = {
        "chunk_id": "a",
        "doc_id": "law",
        "doc_title": "Law",
        "page": 1,
        "section": "Art. 2",
        "lang": "ar",
        "metadata": {},
        "source": "https://example.test",
    }

    class Collection:
        metadata = {"corpus_sha256": "digest"}

        def count(self):
            return 2736

        def query(self, **kwargs):
            assert kwargs["query_embeddings"] == [[0.1, 0.2]]
            return {"documents": [["نص"]], "metadatas": [[{"payload": json.dumps(row)}]], "distances": [[0.25]]}

    monkeypatch.setattr(sprint4_chroma, "open_collection", lambda: (object(), Collection()))
    monkeypatch.setattr(
        sprint4_chroma, "model", lambda: SimpleNamespace(encode=lambda q: SimpleNamespace(tolist=lambda: [0.1, 0.2]))
    )
    monkeypatch.setattr(sprint4_chroma.hashlib, "sha256", lambda _: SimpleNamespace(hexdigest=lambda: "digest"))
    retriever = sprint4_chroma.ChromaRetriever()
    result = retriever.retrieve("سؤال")
    assert result[0].chunk.metadata["source"] == "https://example.test"
    assert result[0].chunk.text == "نص"
    assert result[0].score == 0.75
    with pytest.raises(ValueError, match="filters"):
        retriever.retrieve("question", filters={"lang": "fr"})


def test_retriever_rejects_incomplete_index(monkeypatch):
    monkeypatch.setattr(sprint4_chroma, "open_collection", lambda: (object(), SimpleNamespace(count=lambda: 10)))
    with pytest.raises(ValueError, match="incomplete"):
        sprint4_chroma.ChromaRetriever()

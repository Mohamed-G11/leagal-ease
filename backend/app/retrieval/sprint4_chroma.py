"""Dense Sprint 4 Chroma index and team retriever, using cached multilingual MiniLM."""

import argparse
import hashlib
import json
from pathlib import Path

from app.core.schemas import Chunk, ScoredChunk

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "data/sprint4-processed/legal_chunks.jsonl"
INDEX = ROOT / "data/sprint4-chroma"
COLLECTION = "sprint4_2736"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, local_files_only=True)


def open_collection(path=INDEX):
    import chromadb

    client = chromadb.PersistentClient(path=str(path))
    return client, client.get_collection(COLLECTION)


def build_index():
    import chromadb

    payload = CORPUS.read_bytes()
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != 2736 or len({row["chunk_id"] for row in rows}) != len(rows):
        raise ValueError("Expected 2,736 unique corpus chunks")
    digest = hashlib.sha256(payload).hexdigest()
    client = chromadb.PersistentClient(path=str(INDEX))
    collection = client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine", "corpus_sha256": digest, "model": MODEL}
    )
    if collection.metadata.get("corpus_sha256") != digest or collection.metadata.get("model") != MODEL:
        raise ValueError("Existing index does not match corpus or model")
    encoder = model()
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        embeddings = encoder.encode([row["text"] for row in batch], show_progress_bar=False).tolist()
        metadata = [
            {"payload": json.dumps({k: v for k, v in row.items() if k != "text"}, ensure_ascii=False)} for row in batch
        ]
        collection.upsert(
            ids=[row["chunk_id"] for row in batch],
            documents=[row["text"] for row in batch],
            embeddings=embeddings,
            metadatas=metadata,
        )
    if collection.count() != len(rows):
        raise ValueError("Index count does not match corpus")
    print(f"Indexed {collection.count()} chunks; corpus SHA256 {digest}")


class ChromaRetriever:
    def __init__(self):
        self.client, self.collection = open_collection()
        digest = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
        if self.collection.count() != 2736 or self.collection.metadata.get("corpus_sha256") != digest:
            raise ValueError("Sprint 4 index is incomplete or does not match the corpus")
        self.encoder = model()

    def retrieve(self, query, k=5, filters=None):
        if filters:
            raise ValueError("Sprint 4 Chroma retriever does not support filters")
        result = self.collection.query(
            query_embeddings=[self.encoder.encode(query).tolist()],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        output = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
        ):
            payload = json.loads(meta["payload"])
            source = payload.pop("source", "")
            payload["metadata"]["source"] = source
            output.append(ScoredChunk(chunk=Chunk(text=text, **payload), score=1 - distance))
        return output


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    build_index()

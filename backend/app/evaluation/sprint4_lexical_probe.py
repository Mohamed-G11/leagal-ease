"""Compare a cheap lexical retrieval probe with the frozen development subset.

This is a diagnostic, not a production retriever or a RAGAS evaluation.
"""
import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path


def tokens(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c)), re.UNICODE)


def probe(rows, chunks):
    documents = [Counter(tokens(chunk["text"])) for chunk in chunks]
    lengths = [sum(document.values()) for document in documents]
    average = sum(lengths) / len(lengths)
    frequencies = Counter(token for document in documents for token in document)
    results = []
    for row in rows:
        query = set(tokens(row["question"]))
        scores = []
        for i, document in enumerate(documents):
            score = sum(
                math.log(1 + (len(documents) - frequencies[t] + 0.5) / (frequencies[t] + 0.5))
                * document[t] * 2.2 / (document[t] + 1.2 * (0.25 + 0.75 * lengths[i] / average))
                for t in query if t in document
            )
            scores.append((score, i))
        top = [chunks[i] for score, i in sorted(scores, reverse=True)[:5] if score]
        results.append({"id": row["id"], "chunk_ids": [chunk["chunk_id"] for chunk in top]})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.output.exists():
        parser.error("Output already exists; preserve it and select a new path")
    args.output.write_text(json.dumps(probe(read(args.dataset), read(args.corpus)), ensure_ascii=False, indent=2), encoding="utf-8")

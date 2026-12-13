"""Conservative source/provision mapping; candidates require human review."""
import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


def norm(value):
    value = re.sub(r"\s+", " ", (value or "").strip().casefold())
    return re.sub(r"^art\.\s*", "article ", value)


def valid_documents(inventory, pdf_dir):
    """Match inventory IDs to filenames using the ingestion path's slug convention."""
    filenames = {p.name for p in pdf_dir.glob("*.pdf")}
    if not filenames:
        raise ValueError(f"No PDFs found in {pdf_dir}")
    result = defaultdict(set)
    seen = set()
    for row in inventory:
        name = row.get("file_name") or ""
        if name not in filenames:
            continue
        stem = unicodedata.normalize("NFKD", Path(name).stem).encode("ascii", "ignore").decode()
        doc_id = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower() or "doc"
        if doc_id != row.get("doc_id"):
            continue
        if doc_id in seen:
            raise ValueError(f"Duplicate inventory document ID: {doc_id}")
        seen.add(doc_id)
        if row.get("source"):
            result[row["source"]].add(doc_id)
    return result


def map_item(item, sources, sections):
    candidates = set()
    refs = item.get("sources") or []
    for ref in refs:
        for doc_id in sources.get(ref.get("url"), set()):
            for page in sections.get((doc_id, norm(ref.get("provision"))), set()):
                candidates.add((doc_id, page))
    if not item.get("answerable", True):
        status = "unanswerable"
    elif len(candidates) == 1 and len(refs) == 1:
        status = "candidate"
    elif candidates:
        status = "ambiguous"
    else:
        status = "unresolved"
    return {
        "id": item["id"], "question": item["question"],
        "reference_answer": item.get("reference_answer"), "lang": item.get("language"),
        "sources": refs, "mapping_status": status,
        "candidates": [{"doc_id": d, "page": p} for d, p in sorted(candidates)],
    }


def reviewed_for_retrieval(rows, reviews):
    """Only emit labels explicitly approved by a reviewer from the candidate list."""
    result = []
    for row in rows:
        selection = reviews.get(row["id"])
        if selection is None:
            continue
        if selection not in row["candidates"]:
            raise ValueError(f"Review for {row['id']} is not an extracted candidate")
        result.append({"id": row["id"], "question": row["question"],
                       "reference_answer": row["reference_answer"], "lang": row["lang"],
                       "category": "answerable", "doc_id": selection["doc_id"],
                       "pages": [selection["page"]]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("chunks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pdf-dir", required=True, type=Path,
                        help="Actual corpus used by the ingestion command")
    parser.add_argument("--reviews", type=Path, help="JSON object of reviewed id to candidate")
    parser.add_argument("--retrieval-output", type=Path)
    args = parser.parse_args()
    sections = defaultdict(set)
    with args.inventory.open(encoding="utf-8-sig", newline="") as f:
        sources = valid_documents(csv.DictReader(f), args.pdf_dir)
    with args.chunks.open(encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            if chunk.get("section") and isinstance(chunk.get("page"), int):
                sections[(chunk["doc_id"], norm(chunk["section"]))].add(chunk["page"])
    with args.dataset.open(encoding="utf-8") as f:
        rows = [map_item(json.loads(line), sources, sections) for line in f if line.strip()]
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if bool(args.reviews) != bool(args.retrieval_output):
        parser.error("--reviews and --retrieval-output must be supplied together")
    if args.reviews:
        reviews = json.loads(args.reviews.read_text(encoding="utf-8"))
        approved = reviewed_for_retrieval(rows, reviews)
        with args.retrieval_output.open("w", encoding="utf-8") as f:
            for row in approved:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({status: sum(r["mapping_status"] == status for r in rows)
                      for status in ("candidate", "ambiguous", "unresolved", "unanswerable")}))


if __name__ == "__main__":
    main()

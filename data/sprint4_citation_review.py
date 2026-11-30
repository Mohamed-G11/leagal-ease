"""Map unmatched citation labels to possible corpus sections, without asserting legal correctness."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTICLE = re.compile(
    r"(?:article|art\.|الفصل)\s*(premier|الأول|[0-9٠-٩]+(?:\s*-\s*[0-9٠-٩]+)?)"
    r"(?:\s+(bis|ter|quater|quinquies|sexies|septies|مكرر|ثالثا|رابعا|خامسا|سادسا))?",
    re.IGNORECASE,
)


def key(label):
    matches = list(ARTICLE.finditer(label or ""))
    if not matches:
        return None
    match = matches[-1]
    number = re.sub(r"\s+", "", match.group(1)).casefold()
    if number in ("premier", "الأول"):
        number = "1"
    number = number.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return (number, (match.group(2) or "").casefold())


def review(chunks, questions):
    by_url = defaultdict(list)
    for chunk in chunks:
        by_url[chunk["source"]].append(chunk)
    results = []
    for question in questions:
        if not question["answerable"]:
            continue
        if any(
            chunk.get("section") and chunk["section"].casefold() == source["provision"].casefold()
            for source in question["sources"]
            for chunk in by_url[source["url"]]
        ):
            continue
        sources = []
        for source in question["sources"]:
            target = key(source["provision"])
            labeled = [c for c in by_url[source["url"]] if target and key(c.get("section")) == target]
            mentions = [
                c
                for c in by_url[source["url"]]
                if target and any(key(m.group()) == target for m in ARTICLE.finditer(c["text"]))
            ]
            sources.append(
                {
                    "url": source["url"],
                    "provision": source["provision"],
                    "target_label": target,
                    "labeled_candidates": [
                        {"chunk_id": c["chunk_id"], "section": c["section"], "page": c["page"]} for c in labeled
                    ],
                    "text_mentions": [
                        {"chunk_id": c["chunk_id"], "section": c["section"], "page": c["page"]} for c in mentions
                    ],
                }
            )
        results.append({"id": question["id"], "sources": sources})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    chunks = [
        json.loads(line)
        for line in (ROOT / "sprint4-processed/legal_chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    questions = [
        json.loads(line) for line in (ROOT / "sprint4-evaluation/seed.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    result = review(chunks, questions)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Reviewed {len(result)} literal mismatches; candidate mappings require provision and answer review.")

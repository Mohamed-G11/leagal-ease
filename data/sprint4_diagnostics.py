"""Produce reproducible corpus-label and exact citation diagnostics without changing data."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
chunks = [json.loads(line) for line in (root / "sprint4-processed/legal_chunks.jsonl").read_text(encoding="utf-8").splitlines()]
rows = [json.loads(line) for line in (root / "sprint4-evaluation/seed.jsonl").read_text(encoding="utf-8").splitlines()]
by_url = defaultdict(list)
for chunk in chunks:
    by_url[chunk["source"]].append(chunk)
missing = [c for c in chunks if not c.get("section")]
print("Unlabelled chunks:", len(missing), "documents:", len({c['doc_id'] for c in missing}))
print("By document:", dict(Counter(c["doc_id"] for c in missing)))
print("By language:", dict(Counter(c["lang"] for c in missing)))
print("Continuation/heading:", dict(Counter((c["metadata"].get("continuation"), c["metadata"].get("structural_heading")) for c in missing)))
print("Unmatched answerable citations (literal case-insensitive section match):")
for row in rows:
    if not row["answerable"]:
        continue
    matches = [c for src in row["sources"] for c in by_url[src["url"]] if c.get("section") and c["section"].casefold() == src["provision"].casefold()]
    if not matches:
        details = []
        for source in row["sources"]:
            numbers = re.findall(r"\d+(?:\s*-\s*\d+)?", source["provision"])
            candidates = sorted({c["section"] for c in by_url[source["url"]] if c.get("section") and any(re.search(r"(?<!\d)" + re.escape(re.sub(r"\s+", "", n)).replace(r"\-", r"\s*-\s*") + r"(?!\d)", c["section"]) for n in numbers)})
            details.append(f"{source['provision']} ({len(by_url[source['url']])} chunks; candidate labels: {', '.join(candidates) or 'none'})")
        print(row["id"], "|", "; ".join(details))

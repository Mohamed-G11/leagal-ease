"""Summarize saved Sprint 4 checkpoints by language."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from app.evaluation.sprint4_recovered import METRICS


def simple_section(value):
    """Normalize only simple article labels; leave compound provisions for review."""
    match = re.fullmatch(r"\s*(?:article|art\.?|الفصل)\s*(premier|\d+)\s*", value or "", flags=re.IGNORECASE)
    if not match:
        return None
    number = match.group(1).casefold()
    return "1" if number == "premier" else str(int(number))


def summarize(directory):
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("tn-*.json"))]
    groups = defaultdict(list)
    failures = []
    for record in records:
        sample = record["sample"]
        groups[sample["language"]].append(record)
        missing = [m for m in METRICS if sample["answerable"] and record.get("scores", {}).get(m) is None]
        flags = []
        if sample["answerable"] and record["answer"]["status"] == "abstained":
            flags.append("answerable_abstained")
        if not sample["answerable"] and record["answer"]["status"] != "abstained":
            flags.append("unanswerable_answered")
        flags.extend("low_" + m for m, value in record.get("scores", {}).items() if value is not None and value < 0.5)
        if missing or flags:
            failures.append({"id": record["id"], "missing_metrics": missing, "review_flags": flags})
    report = {"cases": len(records), "languages": {}, "failed_cases": failures}
    for language, cases in groups.items():
        answerable = [r for r in cases if r["sample"]["answerable"]]
        unanswerable = [r for r in cases if not r["sample"]["answerable"]]
        metrics = {}
        for metric in METRICS:
            vals = [r["scores"][metric] for r in answerable if r.get("scores", {}).get(metric) is not None]
            metrics[metric] = {"mean": sum(vals) / len(vals) if vals else None, "count": len(vals)}
        source_hits = sum(
            bool(
                {s["url"] for s in r["reference_sources"]}
                & {x["chunk"]["metadata"].get("source") for x in r.get("retrieved_chunks", [])}
            )
            for r in answerable
        )
        simple_refs = [
            r for r in answerable if any(simple_section(s["provision"]) is not None for s in r["reference_sources"])
        ]
        section_hits = sum(
            any(
                chunk["chunk"]["metadata"].get("source") == source["url"]
                and simple_section(chunk["chunk"].get("section")) == simple_section(source["provision"])
                for source in r["reference_sources"]
                if simple_section(source["provision"]) is not None
                for chunk in r.get("retrieved_chunks", [])
            )
            for r in simple_refs
        )
        reference_cited = sum(
            any(
                chunk["chunk"]["chunk_id"] == citation["chunk_id"]
                and chunk["chunk"]["metadata"].get("source") in {s["url"] for s in r["reference_sources"]}
                for citation in r["answer"]["citations"]
                for chunk in r.get("retrieved_chunks", [])
            )
            for r in answerable
        )
        simple_reference_cited = sum(
            any(
                chunk["chunk"]["chunk_id"] == citation["chunk_id"]
                and chunk["chunk"]["metadata"].get("source") == source["url"]
                and simple_section(chunk["chunk"].get("section")) == simple_section(source["provision"])
                for citation in r["answer"]["citations"]
                for chunk in r.get("retrieved_chunks", [])
                for source in r["reference_sources"]
                if simple_section(source["provision"]) is not None
            )
            for r in simple_refs
        )
        report["languages"][language] = {
            "cases": len(cases),
            "answerable": len(answerable),
            "unanswerable": len(unanswerable),
            "metrics": metrics,
            "reference_url_in_retrieval": source_hits,
            "simple_section_comparable": len(simple_refs),
            "simple_section_in_retrieval": section_hits,
            "answer_cites_reference_url": reference_cited,
            "answer_cites_simple_reference_section": simple_reference_cited,
            "unanswerable_abstained": sum(r["answer"]["status"] == "abstained" for r in unanswerable),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(summarize(args.directory), ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)

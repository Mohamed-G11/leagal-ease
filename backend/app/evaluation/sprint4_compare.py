"""Compare completed Sprint 4 checkpoint directories with matching evaluation settings."""

import argparse
import json
from pathlib import Path

from app.evaluation.sprint4_recovered import METRICS
from app.evaluation.sprint4_report import summarize


def compare(before, after):
    manifests = [json.loads((path / "manifest.json").read_text(encoding="utf-8")) for path in (before, after)]
    for key in (
        "dataset_sha256",
        "corpus_sha256",
        "judge",
        "judge_max_tokens",
        "judge_reasoning_effort",
        "generator",
        "count",
    ):
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f"Evaluation settings differ: {key}")
    records = [
        {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in directory.glob("tn-*.json")}
        for directory in (before, after)
    ]
    if records[0].keys() != records[1].keys():
        raise ValueError("Checkpoint question IDs differ")
    for question_id in records[0]:
        left, right = (run[question_id] for run in records)
        if any(record.get("id") != question_id or record.get("sample", {}).get("id") != question_id for record in (left, right)):
            raise ValueError("Checkpoint question ID does not match its filename")
        for field in ("language", "answerable", "user_input", "reference"):
            if left["sample"].get(field) != right["sample"].get(field):
                raise ValueError(f"Checkpoint question differs: {question_id} {field}")
        if left.get("reference_sources") != right.get("reference_sources"):
            raise ValueError(f"Checkpoint reference sources differ: {question_id}")
    reports = [summarize(path) for path in (before, after)]
    for report in reports:
        if report["cases"] != manifests[0]["count"] or any(f["missing_metrics"] for f in report["failed_cases"]):
            raise ValueError("Evaluation is incomplete or has missing scores")
    changes = {}
    for language in reports[0]["languages"]:
        prior = reports[0]["languages"][language]["metrics"]
        current = reports[1]["languages"][language]["metrics"]
        changes[language] = {
            metric: (
                current[metric]["mean"] - prior[metric]["mean"]
                if current[metric]["mean"] is not None and prior[metric]["mean"] is not None
                else None
            )
            for metric in METRICS
        }
    return {"settings": manifests[0], "before": reports[0], "after": reports[1], "metric_deltas_by_language": changes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after), ensure_ascii=False, indent=2))

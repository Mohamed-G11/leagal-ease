"""Generate an Evidently report comparing two legal chunk snapshots."""
import argparse
import json
from pathlib import Path


def features(path):
    """Extract non-content features; output contains no legal text."""
    result = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            text = item.get("text") or ""
            result.append({"language": item.get("lang") or "unknown", "characters": len(text),
                           "words": len(text.split()), "has_section": str(bool(item.get("section")))})
    if not result:
        raise ValueError(f"No rows in {path}")
    return result


def drift_summary(report):
    for metric in report.get("metrics", []):
        if metric.get("metric_name", "").startswith("DriftedColumnsCount("):
            value = metric["value"]
            return {"drifted_features": int(value["count"]), "drift_share": value["share"]}
    raise ValueError("Evidently report did not contain a drift summary")


def run(reference, current, output):
    """Callable by the team's Prefect tasks; it never changes an index or registry."""
    import pandas as pd
    from evidently import Report
    from evidently.presets import DataDriftPreset

    reference_rows, current_rows = features(reference), features(current)
    snapshot = Report([DataDriftPreset()]).run(
        reference_data=pd.DataFrame(reference_rows), current_data=pd.DataFrame(current_rows))
    output.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output / "corpus-drift.html"))
    report = snapshot.dict()
    (output / "corpus-drift.json").write_text(json.dumps(report, default=str, indent=2),
                                               encoding="utf-8")
    return {"reference_rows": len(reference_rows), "current_rows": len(current_rows),
            "report": str(output / "corpus-drift.html"), **drift_summary(report)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--current", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.reference, args.current, args.output)))


if __name__ == "__main__":
    main()

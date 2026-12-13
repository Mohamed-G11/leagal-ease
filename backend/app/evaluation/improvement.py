"""Connect a reviewed drift result to the team's existing Prefect flow."""
import argparse
import json
import os
from pathlib import Path

from app.evaluation.corpus_drift import drift_summary


def start_if_drift(report, config, pdf_dir, dataset, min_share=0.5, flow=None):
    """Invoke Wiem's flow only for reviewed data and an isolated evaluation index."""
    if not 0 < min_share <= 1:
        raise ValueError("min_share must be in (0, 1]")
    summary = drift_summary(json.loads(report.read_text(encoding="utf-8")))
    if summary["drift_share"] < min_share:
        return {"status": "skipped", "reason": "below drift threshold", **summary}
    if not os.environ.get("QDRANT_URL"):
        raise ValueError("QDRANT_URL is required")
    from app.core.experiment_config import load_config

    cfg = load_config(config)
    if not cfg.qdrant.collection.startswith("legalease_hend_"):
        raise ValueError("Use an isolated legalease_hend_ collection")
    if not list(pdf_dir.glob("*.pdf")):
        raise ValueError("The PDF corpus is empty")
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(
        not r.get("id") or not r.get("question") or not r.get("doc_id")
        or not isinstance(r.get("pages"), list) or not r["pages"]
        or any(type(p) is not int or p < 1 for p in r["pages"])
        for r in rows
    ) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("A nonempty, reviewed document/page evaluation dataset is required")
    if flow is None:
        # This module exists after the team's Prefect PR is integrated.
        from app.orchestration.flow import legalease_pipeline

        flow = legalease_pipeline
    result = flow(config=str(config), pdf_dir=str(pdf_dir), dataset=str(dataset),
                  recreate=False, register_model=False, promote_model=False)
    return {"status": "flow_invoked", "drift": summary, "flow": result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "config", "pdf-dir", "dataset"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--min-share", type=float, default=0.5)
    args = p.parse_args()
    result = start_if_drift(args.report, args.config, args.pdf_dir, args.dataset, args.min_share)
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()

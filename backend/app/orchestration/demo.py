"""Produce, for the validation, the four kinds of runs the Prefect UI should show.

    python -m app.orchestration.demo --config ../experiments/E2_advanced_rag/fast.yaml

1. nominal run on data/raw                       -> Completed, model registered/promoted
2. corpus with a corrupted and an empty PDF      -> Completed, 2 failed parse tasks, failure table
3. same corpus, impossible quality gate          -> Failed (QualityGateError), nothing registered
4. corpus where every PDF is broken              -> Failed (TooManyFailedDocuments) before indexing
Runs 2-4 use a separate collection and never register a model, so the registry stays clean.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from app.core.experiment_config import load_config
from app.orchestration.flow import legalease_pipeline


def build_demo_corpora(raw: Path, root: Path) -> tuple[Path, Path]:
    mixed, broken = root / "raw_demo_mixed", root / "raw_demo_broken"
    for d in (mixed, broken):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for pdf in sorted(raw.glob("*.pdf"))[:4]:
        shutil.copy2(pdf, mixed / pdf.name)
    (mixed / "document_corrompu.pdf").write_bytes(b"%PDF-1.4 truncated download")
    import pymupdf

    doc = pymupdf.open()
    doc.new_page()  # a blank page: like a scanned PDF without OCR
    doc.save(mixed / "scan_sans_texte.pdf")
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        (broken / name).write_bytes(b"not a pdf")
    return mixed, broken


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--raw", default="../data/raw")
    p.add_argument("--dataset", default="../data/evaluation/seed.jsonl")
    a = p.parse_args()

    mixed, broken = build_demo_corpora(Path(a.raw), Path(a.raw).parent)
    demo_cfg = Path(a.config).with_name("_demo_" + Path(a.config).name)
    cfg = load_config(a.config)
    demo_cfg.write_text(Path(a.config).read_text(encoding="utf-8").replace(
        cfg.qdrant.collection, cfg.qdrant.collection + "_demo"), encoding="utf-8")
    common = {"dataset": a.dataset, "force": True, "state_file": "../data/.index_state_demo.json"}

    runs = [
        ("1 nominal", {"config": a.config, "pdf_dir": a.raw, **common}),
        # run 2 only shows skipped files: the demo corpus has 4 of the PDFs, so no recall gate here
        ("2 broken documents skipped", {"config": str(demo_cfg), "pdf_dir": str(mixed), "register_model": False,
                                        "max_failed_ratio": 0.5, "min_recall_at_5": 0.0, **common}),
        ("3 quality gate", {"config": str(demo_cfg), "pdf_dir": str(mixed), "register_model": False,
                            "max_failed_ratio": 0.5, "min_recall_at_5": 1.01, **common}),
        ("4 too many failures", {"config": str(demo_cfg), "pdf_dir": str(broken), "register_model": False, **common}),
    ]
    for label, params in runs:
        state = legalease_pipeline(**params, return_state=True)
        print(f"Run {label}: {state.type.value}")
    print("Open the Prefect UI (http://127.0.0.1:4200) -> Runs to show them.")


if __name__ == "__main__":
    main()

"""Materialize the fixed diagnostic subset without changing the source dataset."""

import argparse
import json
from pathlib import Path


def materialize(dataset, selection, output):
    ids = json.loads(selection.read_text(encoding="utf-8"))["ids"]
    if len(ids) != len(set(ids)) or not 10 <= len(ids) <= 20:
        raise ValueError("Development selection must contain 10–20 unique IDs")
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows) or not set(ids) <= by_id.keys():
        raise ValueError("Dataset has duplicate IDs or selection contains unknown IDs")
    if output.resolve() == dataset.resolve():
        raise ValueError("Refusing to overwrite the original dataset")
    content = "".join(json.dumps(by_id[identifier], ensure_ascii=False) + "\n" for identifier in ids)
    if output.exists() and output.read_text(encoding="utf-8") != content:
        raise ValueError("Existing development dataset differs; preserve it and choose another path")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    materialize(args.dataset, args.selection, args.output)

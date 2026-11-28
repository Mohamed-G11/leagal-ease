"""Validate the evaluation seed and enforce Sprint 4 quotas for a release."""

import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata
from urllib.parse import urlsplit


SEED = Path(__file__).resolve().parent / "sprint4-evaluation" / "seed.jsonl"


def validate(path, release):
    counts = Counter()
    ids = set()
    questions = set()

    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                identifier = row["id"]
                question = row["question"]
                language = row["language"]
                answerable = row["answerable"]
                answer = row["reference_answer"]
                sources = row["sources"]

                if not isinstance(identifier, str) or not identifier.strip():
                    raise ValueError("id must be a nonempty string")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError("question must be a nonempty string")
                if language not in ("fr", "ar", "darija"):
                    raise ValueError("unknown language")
                if type(answerable) is not bool or not isinstance(sources, list):
                    raise ValueError("expected a boolean answerable and a sources list")
                if answerable:
                    if not isinstance(answer, str) or not answer.strip() or not sources:
                        raise ValueError("answerable rows require an answer and sources")
                    for citation in sources:
                        url = urlsplit(citation["url"])
                        if url.scheme != "https" or not url.hostname or not citation["provision"].strip():
                            raise ValueError("sources require an HTTPS URL and a provision")
                elif answer is not None or sources:
                    raise ValueError("unanswerable rows require a null answer and empty sources")

                normalized = unicodedata.normalize("NFKC", question).casefold()
                key = "".join(char for char in normalized if char.isalnum())
                if not key or identifier in ids or key in questions:
                    raise ValueError("empty normalized question, duplicate id or duplicate question")
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error

            ids.add(identifier)
            questions.add(key)
            counts["total"] += 1
            counts[language] += 1
            counts["answerable" if answerable else "unanswerable"] += 1

    if not counts["total"]:
        raise ValueError("the dataset is empty")
    if release and (counts["total"] != 100 or counts["unanswerable"] != 20 or counts["darija"] < 15):
        raise ValueError(f"release requires 100 rows, 20 unanswerable and at least 15 Darija: {dict(counts)}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=SEED)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    try:
        counts = validate(args.path, args.release)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(dict(counts))


if __name__ == "__main__":
    main()


"""W2 — Temporary ingestion for E0/E1 (replaced by Hend's parser later).

Page by page -> chunks of ~max_tokens with overlap -> BGE-M3 dense + BM25 sparse -> Qdrant.
Each chunk keeps doc_id + page so answers can cite their source.

Run:
    python -m app.ingestion.temp_ingest --pdf-dir ../data/raw \
        --config ../experiments/E0_naive_rag/config.yaml
"""
import argparse
import csv
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pymupdf
from qdrant_client import models

from app.core.experiment_config import ExperimentConfig, load_config
from app.core.schemas import Chunk

ARABIC = re.compile(r"[؀-ۿ]")
FRENCH_HINTS = {" le ", " la ", " les ", " des ", " du ", " et ", " article ", " pour ", " dans "}
SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟;:])\s+|\n{2,}")
ARTICLE_HEADING = re.compile(
    r"^[ \t]*("
    r"(?:Article|Art\.)[ \t\r\n]+"
    r"(?:premier|\d+(?:er)?)"
    r"(?:[ \t]*-[ \t]*\d+)?"
    r"(?:[ \t]+(?:bis|ter|quater|quinquies|sexies|septies))?"
    r"|الفصل[ \t\r\n]*(?:الأول|[0-9٠-٩]+(?:[ \t\r\n]*-[ \t\r\n]*[0-9٠-٩]+)?)"
    r"(?:[ \t\r\n]+(?:مكرر|ثالثا|رابعا|خامسا|سادسا))?"
    r")(?=[ \t]*(?:[-–.—:ـ]|\(|\n|$|premier\s+alinéa)|[ \t\r\n]*\)[ \t\r\n]*جديد)",
    re.IGNORECASE | re.MULTILINE,
)


def section_parts(text: str):
    """Split a page on legal article headings, retaining unheaded material."""
    text = unicodedata.normalize("NFKC", text)
    matches = list(ARTICLE_HEADING.finditer(text))
    if not matches:
        return [(None, text)]
    parts = [(None, text[:matches[0].start()])]
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        parts.append((" ".join(match.group(1).split()), text[match.start():end]))
    return parts



def slugify(name: str) -> str:
    """Stable doc_id from a file name: 'Loi n° 2018-52.pdf' -> 'loi_n_2018_52'."""
    name = unicodedata.normalize("NFKD", Path(name).stem).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
    return slug or "doc"


def detect_lang(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if letters and sum(bool(ARABIC.match(c)) for c in letters) / len(letters) > 0.3:
        return "ar"
    padded = f" {text.lower()} "
    return "fr" if sum(h in padded for h in FRENCH_HINTS) >= 3 else "en"


def clean(text: str) -> str:
    text = text.replace("­", "")  # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)  # words cut at line end
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, max_tokens: int, overlap: int, count: Callable[[str], int],
               min_length: int = 50) -> list[str]:
    """Greedy sentence packing; overlap = trailing sentences carried to the next chunk."""
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(text) if s and s.strip()]
    chunks, current, current_tokens = [], [], 0
    for sent in sentences:
        n = count(sent)
        if current and current_tokens + n > max_tokens:
            chunks.append(" ".join(current))
            # keep the last sentences up to `overlap` tokens
            carry, carry_tokens = [], 0
            for s in reversed(current):
                t = count(s)
                if carry_tokens + t > overlap:
                    break
                carry.insert(0, s)
                carry_tokens += t
            current, current_tokens = carry, carry_tokens
        current.append(sent)
        current_tokens += n
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c) > min_length]


def load_provenance(path: Path) -> dict[str, dict]:
    """Read the source inventory without guessing provenance for missing files."""
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row.get("file_name")
            if not name:
                continue
            metadata = {key: row[value] for key, value in
                        (("source_url", "source"), ("source_title", "title")) if row.get(value)}
            if name in result and result[name] != metadata:
                raise ValueError(f"Conflicting provenance for {name}")
            result[name] = metadata
    return result


def pdf_to_chunks(pdf_path: Path, cfg: ExperimentConfig, count: Callable[[str], int],
                  provenance: dict | None = None) -> list[Chunk]:
    doc_id = slugify(pdf_path.name)
    chunks: list[Chunk] = []
    with pymupdf.open(pdf_path) as doc:
        for page_index, page in enumerate(doc):
            text = clean(page.get_text("text"))
            if len(text) < 50:
                continue  # empty or scanned page (OCR comes later)
            lang = detect_lang(text)
            i = 0
            for section, body in section_parts(text):
                for piece in chunk_text(body, cfg.chunking.max_tokens, cfg.chunking.overlap_tokens,
                                        count, min_length=0):
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc_id}_p{page_index + 1}_{i}",
                            doc_id=doc_id,
                            doc_title=pdf_path.stem,
                            page=page_index + 1,
                            section=section,
                            lang=lang,
                            text=piece,
                            metadata={"source_file": pdf_path.name, **(provenance or {})},
                        )
                    )
                    i += 1
    return chunks


def ingest(pdf_dir: Path, cfg: ExperimentConfig, embedder=None, recreate: bool = False,
           inventory: Path | None = None) -> int:
    """Index the PDFs of pdf_dir.

    recreate=False (default): create the collection if missing, otherwise upsert into it. Point ids
    are deterministic, so re-ingesting a document overwrites its chunks instead of duplicating them.
    recreate=True: drop the collection first (needed when the embedding model or chunking changes).
    """
    from app.retrieval.embedder import get_embedder

    embedder = embedder or get_embedder(cfg.embedding)
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {pdf_dir}")

    provenance = load_provenance(inventory) if inventory else {}
    all_chunks: list[Chunk] = []
    for pdf in pdfs:
        chunks = (pdf_to_chunks(pdf, cfg, embedder.count_tokens, provenance.get(pdf.name))
                  if inventory else pdf_to_chunks(pdf, cfg, embedder.count_tokens))
        print(f"  {pdf.name}: {len(chunks)} chunks")
        all_chunks.extend(chunks)
    n, status = index_chunks(all_chunks, cfg, embedder, recreate=recreate)
    print(f"Indexed {n} chunks from {len(pdfs)} PDFs into '{cfg.qdrant.collection}' ({status})")
    return n


def index_chunks(chunks: list[Chunk], cfg: ExperimentConfig, embedder, recreate: bool = False,
                 client=None) -> tuple[int, str]:
    """Embed (dense + BM25) and upsert chunks. Returns (n_chunks, collection status).
    Separate from ingest() so the Prefect flow can parse each PDF in its own task."""
    from app.retrieval.sparse import BM25Encoder
    from app.retrieval.store import DENSE, SPARSE, ensure_collection, get_client, point_id

    bm25 = BM25Encoder(**cfg.retrieval.bm25.model_dump())
    client = client or get_client(cfg.qdrant)
    status = ensure_collection(client, cfg.qdrant.collection, embedder.dim, recreate=recreate)
    if status == "kept":
        print(f"Collection '{cfg.qdrant.collection}' exists: upserting (use --recreate to rebuild it)")

    batch = 64
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        vectors = embedder.embed([c.text for c in part])
        client.upsert(
            collection_name=cfg.qdrant.collection,
            points=[
                models.PointStruct(
                    id=point_id(c.chunk_id),
                    vector={DENSE: v.tolist(), SPARSE: bm25.encode_document(c.text)},
                    payload=c.model_dump(),
                )
                for c, v in zip(part, vectors, strict=False)
            ],
        )
    return len(chunks), status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("../experiments/E0_naive_rag/config.yaml"))
    parser.add_argument("--inventory", type=Path, help="CSV of PDF filenames, source URLs and titles")
    parser.add_argument("--recreate", action="store_true",
                        help="drop the collection first (needed after changing the embedding model or chunking)")
    args = parser.parse_args()
    ingest(args.pdf_dir, load_config(args.config), recreate=args.recreate, inventory=args.inventory)

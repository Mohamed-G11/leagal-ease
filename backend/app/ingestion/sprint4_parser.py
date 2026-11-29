
import re
import unicodedata
from pathlib import Path

import pymupdf
import tiktoken


# ============================================================
# 1. CONFIGURATION
# ============================================================

MAX_TOKENS = 500
ENCODING = tiktoken.get_encoding("cl100k_base")


# ============================================================
# 2. ARTICLE DETECTION
# ============================================================

ARTICLE_PATTERN = re.compile(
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


# ============================================================
# 3. TABLE OF CONTENTS
# ============================================================

TOC_PATTERN = re.compile(
    r"\bSOMMAIRE\b|\bTABLE DES MATIÈRES\b",
    re.IGNORECASE,
)


# ============================================================
# 4. STRUCTURAL HEADINGS
# ============================================================

STRUCTURAL_HEADING_PATTERN = re.compile(
    r"^[ \t]*(?:"
    r"CHAPITRE\b|"
    r"TITRE\b|"
    r"LIVRE\b|"
    r"SECTION\b|"
    r"CODE DES\b|"
    r"PRESIDENCE DU GOUVERNEMENT\b|"
    r"PRÉSIDENCE DU GOUVERNEMENT\b"
    r")",
    re.IGNORECASE,
)

NEW_DOCUMENT_PATTERN = re.compile(
    r"^[ \t]*(?:"
    r"PRESIDENCE DU GOUVERNEMENT|"
    r"PRÉSIDENCE DU GOUVERNEMENT"
    r")\b",
    re.IGNORECASE,
)


# ============================================================
# 5. PAGE HEADER CLEANING
# ============================================================

PAGE_HEADER_PATTERN = re.compile(
    r"^(?:"
    r"Imprimerie Officielle de la République Tunisienne|"
    r"Journal Officiel de la République Tunisienne.*|"
    r"N°\s*\d+|"
    r"Page\s+\d+|"
    r"\d+"
    r")$",
    re.IGNORECASE,
)


def clean_page_headers(text, *, keep_number_lines=False):
    """
    Remove publication headers and page numbers.
    """

    cleaned_lines = []

    for line in text.splitlines():
        if PAGE_HEADER_PATTERN.match(line.strip()) and not (
            keep_number_lines and line.strip().isdecimal()
        ):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


# ============================================================
# 6. TEXT VALIDATION
# ============================================================

def detect_corrupted_text(text, expected_lang):
    """
    Detect empty or potentially corrupted extracted text.
    """

    if not text.strip():
        return True

    if expected_lang == "ar":
        arabic_count = len(
            re.findall(r"[\u0600-\u06FF]", text)
        )

        letter_count = sum(
            character.isalpha()
            for character in text
        )

        if letter_count == 0:
            return True

        if arabic_count / letter_count < 0.1:
            return True

    return False


def normalize_section(section):
    """
    Normalize article heading whitespace.
    """

    normalized = " ".join(section.split())
    if normalized.startswith("الفصل"):
        normalized = re.sub(r"^الفصل(?=\d)", "الفصل ", normalized)
        normalized = re.sub(r"(?<=\d)\s*-\s*(?=\d)", "-", normalized)
    return normalized


def is_structural_heading(text):
    """
    Check whether text begins with a structural heading.
    """

    return bool(STRUCTURAL_HEADING_PATTERN.match(text))


# ============================================================
# 7. TOKEN-BASED CHUNKING
# ============================================================

def split_into_token_chunks(text, max_tokens=MAX_TOKENS):
    """
    Split text into chunks of at most max_tokens.

    Prefer paragraph and sentence boundaries.
    Preserve all legal content.
    """

    if not text.strip():
        return []

    tokens = ENCODING.encode(text)

    if len(tokens) <= max_tokens:
        return [text.strip()]

    chunks = []
    remaining = tokens

    while remaining:

        if len(remaining) <= max_tokens:
            chunks.append(
                ENCODING.decode(remaining).strip()
            )
            break

        # A token boundary can fall inside a UTF-8 character.
        candidate_limit = max_tokens
        while True:
            try:
                candidate = ENCODING.decode(remaining[:candidate_limit], errors="strict")
                break
            except UnicodeDecodeError:
                candidate_limit -= 1
                if not candidate_limit:
                    raise ValueError("Token limit is too small for one Unicode character")

        # Prefer paragraph boundaries.
        split_position = candidate.rfind("\n\n")

        # Otherwise try sentence boundaries.
        if split_position < len(candidate) // 2:
            sentence_endings = [
                candidate.rfind(". "),
                candidate.rfind(".\n"),
                candidate.rfind("; "),
            ]

            split_position = max(sentence_endings)

        # Fall back to the token limit.
        if split_position < len(candidate) // 2:
            split_at = candidate_limit
        else:
            split_at = len(
                ENCODING.encode(
                    candidate[:split_position + 1]
                )
            )

        if split_at <= 0 or split_at > candidate_limit:
            split_at = candidate_limit

        while True:
            try:
                chunk_text = ENCODING.decode(remaining[:split_at], errors="strict").strip()
                break
            except UnicodeDecodeError:
                split_at -= 1
                if not split_at:
                    split_at = candidate_limit

        if chunk_text:
            chunks.append(chunk_text)

        remaining = remaining[split_at:]

    return chunks


# ============================================================
# 8. CHUNK CREATION
# ============================================================

def make_chunk(
    doc_id,
    doc_title,
    page_number,
    chunk_index,
    section,
    lang,
    text,
    metadata=None,
):
    """
    Create token-limited chunks with citation metadata.

    Returns a list of chunks.
    """

    parts = split_into_token_chunks(text)

    result = []

    for part_index, part in enumerate(parts):

        part_metadata = dict(metadata or {})

        part_metadata["part_index"] = part_index

        part_metadata["token_count"] = len(
            ENCODING.encode(part)
        )

        result.append({
            "chunk_id": (
                f"{doc_id}_p{page_number}_"
                f"{chunk_index}_{part_index}"
            ),
            "doc_id": doc_id,
            "doc_title": doc_title,
            "page": page_number,
            "section": section,
            "lang": lang,
            "text": part,
            "metadata": part_metadata,
        })

    return result


# ============================================================
# 9. PDF EXTRACTION
# ============================================================

def extract_pdf(pdf_path, doc_id, doc_title, lang, *, tessdata=None):
    """
    Extract legal text from a PDF.

    Features:
    - French and Arabic article detection
    - Hyphenated article numbers
    - bis / ter / quater / quinquies / sexies / septies suffixes
    - Table-of-contents filtering
    - Publication header removal
    - Article continuity across pages
    - Structural heading detection
    - Token-based chunking (max 500 tokens)
    - Page-aware citation metadata

    Returns:
        list[dict]: Extracted legal chunks
    """

    pdf_path = Path(pdf_path)
    chunks = []

    with pymupdf.open(pdf_path) as pdf:

        in_toc = False
        current_section = None

        for page_index, page in enumerate(pdf):

            page_number = page_index + 1

            raw_text = page.get_text("text")
            if lang == "ar":
                raw_text = unicodedata.normalize("NFKC", raw_text)
                if tessdata and detect_corrupted_text(raw_text, lang):
                    ocr = page.get_textpage_ocr(language="ara", dpi=300, full=True, tessdata=str(tessdata))
                    raw_text = unicodedata.normalize("NFKC", page.get_text("text", textpage=ocr))
            text = clean_page_headers(raw_text, keep_number_lines=lang == "ar")

            # --------------------------------------------
            # Skip pages with no legal content
            # --------------------------------------------

            if not text.strip():

                print(
                    f"Skipping page {page_number} of {doc_id}: "
                    f"no legal content after cleaning"
                )

                continue

            # --------------------------------------------
            # Detect corrupted extraction
            # --------------------------------------------

            if detect_corrupted_text(text, lang):

                print(
                    f"WARNING: Skipping page {page_number} "
                    f"of {doc_id}: "
                    f"text extraction may be corrupted"
                )

                current_section = None
                continue

            # --------------------------------------------
            # Table-of-contents filtering
            # --------------------------------------------

            if TOC_PATTERN.search(text):
                in_toc = True

            if in_toc:

                headings = list(
                    ARTICLE_PATTERN.finditer(text)
                )

                if (
                    not headings
                    or re.search(r"\.{4,}|…{2,}", text)
                ):

                    print(
                        f"Skipping table of contents "
                        f"on page {page_number}"
                    )

                    current_section = None
                    continue

                in_toc = False

            # --------------------------------------------
            # New document detection
            # --------------------------------------------

            if NEW_DOCUMENT_PATTERN.match(text):
                current_section = None

            # --------------------------------------------
            # Detect article headings
            # --------------------------------------------

            matches = list(
                ARTICLE_PATTERN.finditer(text)
            )

            chunk_index = 0

            # --------------------------------------------
            # Pages without article headings
            # --------------------------------------------

            if not matches:

                structural = is_structural_heading(text)

                if structural:
                    section = None
                    current_section = None
                else:
                    section = current_section

                chunks.extend(
                    make_chunk(
                        doc_id=doc_id,
                        doc_title=doc_title,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        section=section,
                        lang=lang,
                        text=text,
                        metadata={
                            "continuation": (
                                section is not None
                            ),
                            "structural_heading": structural,
                        },
                    )
                )

                continue

            # --------------------------------------------
            # Text before the first article
            # --------------------------------------------

            if matches[0].start() > 0:

                intro = text[
                    :matches[0].start()
                ].strip()

                if intro:

                    structural = is_structural_heading(
                        intro
                    )

                    if structural:
                        intro_section = None
                        current_section = None
                    else:
                        intro_section = current_section

                    chunks.extend(
                        make_chunk(
                            doc_id=doc_id,
                            doc_title=doc_title,
                            page_number=page_number,
                            chunk_index=chunk_index,
                            section=intro_section,
                            lang=lang,
                            text=intro,
                            metadata={
                                "continuation": (
                                    intro_section is not None
                                ),
                                "structural_heading": structural,
                            },
                        )
                    )

                    chunk_index += 1

            # --------------------------------------------
            # Extract articles
            # --------------------------------------------

            for i, match in enumerate(matches):

                start = match.start()

                end = (
                    matches[i + 1].start()
                    if i + 1 < len(matches)
                    else len(text)
                )

                article_text = text[start:end].strip()

                current_section = normalize_section(
                    match.group(1)
                )

                chunks.extend(
                    make_chunk(
                        doc_id=doc_id,
                        doc_title=doc_title,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        section=current_section,
                        lang=lang,
                        text=article_text,
                        metadata={
                            "continuation": False,
                            "structural_heading": False,
                        },
                    )
                )

                chunk_index += 1

    return chunks

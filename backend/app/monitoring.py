"""Prometheus metrics: HTTP metrics from the instrumentator, plus chat outcomes and answer quality.

CPU and memory come from prometheus_client's process collector (process_cpu_seconds_total,
process_resident_memory_bytes), which works on Linux, so inside the container.
"""
from fastapi import FastAPI
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

CHAT_OUTCOMES = ("answered", "abstained", "error")

# A label value per language of the answer. /chat/stream takes `lang` from the client: anything else is "other",
# so a caller cannot create unlimited time series.
LANGS = ("fr", "ar", "en", "darija", "other")
RATINGS = ("up", "down")

chat_requests = Counter("legalease_chat_requests_total", "Chat exchanges by outcome.", ["outcome", "lang"])
# Model quality, answered exchanges only. Drift metrics (Evidently) would be added next to these.
chat_confidence = Histogram(
    "legalease_chat_confidence", "Confidence shown with each answer (0 to 1).", ["lang"],
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
chat_citations = Counter(
    "legalease_chat_citations_total", "Citations whose quote could be checked against the cited passage.", ["lang"]
)
chat_verified_citations = Counter(
    "legalease_chat_verified_citations_total", "Citations whose quote was found in the cited passage.", ["lang"]
)
feedback = Counter("legalease_feedback_total", "Ratings sent by users. A changed rating counts again.", ["rating"])

# Export 0 before the first exchange: increase() misses the first event of a series that did not exist yet.
for _lang in LANGS:
    for _outcome in CHAT_OUTCOMES:
        chat_requests.labels(outcome=_outcome, lang=_lang)
    chat_confidence.labels(lang=_lang)
    chat_citations.labels(lang=_lang)
    chat_verified_citations.labels(lang=_lang)
for _rating in RATINGS:
    feedback.labels(rating=_rating)

chat_duration = Histogram(
    "legalease_chat_duration_seconds",
    "Time spent in the RAG pipeline per chat exchange, including failures.",
    buckets=(0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20, 30, 60),
)


def lang_label(lang: str | None) -> str:
    return lang if lang in LANGS else "other"


def record_answer(lang: str, status: str, confidence: float | None, citations: int, verified: int | None) -> None:
    """Count one exchange the pipeline completed. `verified` is None when the quotes could not be checked."""
    lang = lang_label(lang)
    chat_requests.labels(outcome=status, lang=lang).inc()
    if status != "answered":
        return
    if confidence is not None:
        chat_confidence.labels(lang=lang).observe(confidence)
    if verified is not None:
        chat_citations.labels(lang=lang).inc(citations)
        chat_verified_citations.labels(lang=lang).inc(verified)


def setup_metrics(app: FastAPI) -> None:
    """Instrument every route and serve GET /metrics (no authentication, see the README)."""
    Instrumentator(
        should_group_status_codes=False,  # 401, 429, 503... instead of 4xx / 5xx
        excluded_handlers=["^/metrics$", "^/health$"],  # frequent probes would hide real traffic
    ).instrument(app).expose(app, include_in_schema=False)

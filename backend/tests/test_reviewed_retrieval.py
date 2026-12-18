from app.core.schemas import Chunk, ScoredChunk
from app.evaluation.legal_mapping import map_item, reviewed_for_retrieval
from app.evaluation.retrieval_eval import evaluate_retrieval


def test_reviewed_mapping_works_with_team_retrieval_evaluator():
    item = {"id": "q1", "question": "Question?", "language": "fr",
            "sources": [{"url": "u", "provision": "Article 2"}]}
    candidate = map_item(item, {"u": {"law"}}, {("law", "article 2"): {3}})
    dataset = reviewed_for_retrieval([candidate], {"q1": {"doc_id": "law", "page": 3}})
    hit = ScoredChunk(chunk=Chunk(chunk_id="law_p3_0", doc_id="law", doc_title="Law",
                                  page=3, lang="fr", text="Source"), score=1.0)

    class Retriever:
        def retrieve(self, question, k):
            return [hit]

    metrics, _ = evaluate_retrieval(Retriever(), dataset)
    assert metrics["recall_at_1"] == 1.0
    assert metrics["mrr"] == 1.0

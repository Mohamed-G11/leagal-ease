from types import SimpleNamespace

from app.evaluation.sprint4_team import team_predictor


def test_team_predictor_passes_exact_retrieved_chunks_to_generator():
    chunks = [SimpleNamespace(chunk=SimpleNamespace(text="first passage")),
              SimpleNamespace(chunk=SimpleNamespace(text="second passage"))]

    class Pipeline:
        def _retrieve(self, question, filters, turns):
            assert (question, filters, turns) == ("question", None, [])
            return SimpleNamespace(chunks=chunks, lang="darija")

        def __init__(self):
            self.generator = self

        def generate(self, question, received, lang, history):
            assert received is chunks
            assert (question, lang, history) == ("question", "darija", [])
            return SimpleNamespace(answer="answer")

    prediction = team_predictor(Pipeline())({"question": "question"})
    assert prediction.answer == "answer"
    assert prediction.contexts == ["first passage", "second passage"]

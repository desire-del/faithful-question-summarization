"""BERTScore: empty predictions score 0 without reaching bert-score (it crashes on them)."""

import pytest

pytest.importorskip("bert_score")

from faithqs import metrics


class FakeScorer:
    model_type, num_layers = "roberta-large", 17

    def score(self, cands: list[str], refs: list[str], verbose: bool = False):
        assert all(c.strip() for c in cands), "empty candidates must not reach bert-score"
        f1 = [0.9] * len(cands)
        return f1, f1, f1


def test_empty_predictions_score_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(metrics._CACHE, "bertscore:None", FakeScorer())
    scores, cfg = metrics.bertscore(["", "What causes knee pain?", "  "], ["a?", "b?", "c?"])
    assert scores == [0.0, 0.9, 0.0]
    assert cfg["empty_pairs_scored_zero"] == 2


def test_all_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(metrics._CACHE, "bertscore:None", FakeScorer())
    assert metrics.bertscore(["", ""], ["a?", "b?"])[0] == [0.0, 0.0]

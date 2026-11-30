"""Error-analysis helpers: intents, openings, lost-term split, flags, loading."""

import json
from pathlib import Path

import pytest

from faithqs import analysis


def test_intents_priority_and_cooccurrence() -> None:
    q = "What are the causes and treatments for rib cage pain?"
    assert analysis.intents(q) == ("treatment", "cause")
    assert analysis.primary_intent(q) == "treatment"
    assert analysis.primary_intent("Is it safe to have an MRI with a pacemaker?") == "safety"
    assert analysis.primary_intent("Can a diuretic be taken with Allopurinol?") == "interaction"
    assert analysis.primary_intent("Where can I find information on SIDS?") == "resources"
    assert analysis.primary_intent("Does aspirin thin the blood?") == "possibility"
    assert analysis.primary_intent("What bone graft materials are used?") == "other"


def test_opening() -> None:
    assert analysis.opening("What are the treatments for X?") == "what are the treatments"
    assert analysis.opening("Can I?", n=4) == "can i"


def test_split_lost_separates_real_losses_from_expert_wording() -> None:
    reference = [
        {"text": "levothyroxine", "norm": "levothyroxine", "label": "CHEM"},
        {"text": "hypertension", "norm": "hypertension", "label": "DISEASE"},
    ]
    source = [
        {"text": "Levothyroxin", "norm": "levothyroxin", "label": "CHEM"},  # typo still matches
        {"text": "high blood pressure", "norm": "high blood pressure", "label": "DISEASE"},
    ]
    in_source, expert = analysis.split_lost(["levothyroxine", "hypertension"], reference, source)
    assert [t["text"] for t in in_source] == ["levothyroxine"]
    assert [t["text"] for t in expert] == ["hypertension"]
    # a term the extractor missed in the question still counts as present if it is in the text
    in_q, _ = analysis.split_lost(["vasectomy"], [], [], source_text="SUBJECT: Vasectomy MESSAGE")
    assert [t["text"] for t in in_q] == ["vasectomy"]


def test_hallucination_kind() -> None:
    q = "Shakiness. I have extreme internal body shaking. How long do radiation treatments act?"
    assert analysis.hallucination_kind("body shaking", q) == "in question text"
    assert analysis.hallucination_kind("shaking", q) == "in question text"
    assert analysis.hallucination_kind("radiation therapy", q) == "shares a word with the question"
    assert analysis.hallucination_kind("tremors", q) == "no lexical link"


def test_error_flags() -> None:
    flags = analysis.error_flags(
        prediction="What are the treatments for gout and what causes it and how long?",
        reference="Can a diuretic be taken with allopurinol?",
        lost_in_source=["allopurinol"],
        lost_expert=[],
        hallucinated=[],
        copy_ratio=0.1,
    )
    assert flags["jargon lost (in question)"] and not flags["jargon lost (expert wording)"]
    assert flags["focus / intent mismatch"] and flags["too long"] and not flags["copy"]
    # an unknown intent on one side is not counted as a mismatch
    assert not analysis.error_flags("What materials are used?", "Can X cause Y?", [], [], [], 0.0)[
        "focus / intent mismatch"
    ]


def test_category() -> None:
    assert analysis.category("Disease") == "disease"
    assert analysis.category("rule:pregnancy") == "context"
    assert analysis.category("") == "unknown"


def test_in_text_word_boundaries() -> None:
    assert analysis.in_text("shaking", "extreme internal body shaking.")
    assert analysis.in_text("16p", "Re: 16p-13.11 duplication")
    assert not analysis.in_text("ear", "I fear the worst")


def test_load_system_joins_predictions_and_scores(tmp_path: Path) -> None:
    run = tmp_path / "bart_lr1e-05_s1"
    (run / "predictions").mkdir(parents=True)
    (run / "scores").mkdir()
    (run / "run_manifest.json").write_text(json.dumps({"seed": 1}))
    (run / "predictions" / "dev.greedy.jsonl").write_text(
        json.dumps({"id": "a", "dataset": "meqsum", "prediction": "What is X?"}) + "\n"
    )
    (run / "scores" / "dev.greedy.scores.jsonl").write_text(
        json.dumps({"id": "a", "dataset": "meqsum", "rougeL": 0.5}) + "\n"
    )
    rows = analysis.load_system(tmp_path, "bart_*", "dev", ["greedy"])
    assert rows == [
        {
            "run": "bart_lr1e-05_s1",
            "seed": 1,
            "decoding": "greedy",
            "prediction": "What is X?",
            "id": "a",
            "dataset": "meqsum",
            "rougeL": 0.5,
        }
    ]


def test_best_mask_directions_and_groups() -> None:
    pd = pytest.importorskip("pandas")

    idx = pd.MultiIndex.from_tuples(
        [("beam4", "all"), ("greedy", "all"), ("beam4", "x"), ("greedy", "x")],
        names=["decoding", "dataset"],
    )
    t = pd.DataFrame(
        {
            "rougeL": [0.41, 0.40, 0.30, 0.31],
            "hr": [0.11, 0.12, 0.12, 0.12],
            "length_words": [8.5, 9.0, 8.0, 9.9],
            "summac": [0.1, 0.2, 0.3, 0.4],
        },
        index=idx,
    )
    m = analysis.best_mask(t, group_level="dataset", target_length=9.6)
    assert list(m.rougeL) == [True, False, False, True]
    assert list(m.hr) == [True, False, False, False]  # tie in group "x": nothing marked
    assert list(m.length_words) == [False, True, False, True]
    assert not m.summac.any()
    assert analysis.with_arrow("hr") == "hr ↓" and analysis.with_arrow("id") == "id"

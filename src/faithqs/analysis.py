"""Error analysis helpers, shared by every system (BART now, the LLMs later).

Everything works offline from prediction and per-example score files (the source of truth):
- ``load_system`` joins predictions and scores of several seeds / decodings into rows;
- ``intents`` tags what a summary asks (treatment, cause, information...), to detect focus errors;
- ``split_lost`` separates a lost reference term that was in the patient's question (a real loss)
  from one the expert introduced (lay wording normalized to jargon);
- ``error_flags`` turns a row into the automatic error taxonomy used in the notebooks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from faithqs.jargon import Term, normalize_term, terms_match

# --------------------------------------------------------------------------- term categories

CATEGORIES = {
    "DISEASE": "disease",
    "CHEM": "drug / substance",
    "ANATOMY": "anatomy",
    "DIAGNOSTIC_PROCEDURE": "test",
    "THERAPEUTIC_PROCEDURE": "procedure",
}


def category(label: str) -> str:
    """Readable category of an extractor label (NER label or context rule); "" -> unknown."""
    if not label:
        return "unknown"
    return CATEGORIES.get(label.upper(), "context")


# --------------------------------------------------------------------------- table display

# Comparison direction of each metric: higher is better, lower is better, closest to the
# expert length, or descriptive only (SummaC rewards copying on this task, see METRICS.md).
DIRECTION = {
    "rouge1": "↑",
    "rouge2": "↑",
    "rougeL": "↑",
    "bertscore": "↑",
    "jr": "↑",
    "format_ok": "↑",
    "lt": "↓",
    "hr": "↓",
    "copy_ratio": "↓",
    "rougeL_std_seeds": "↓",
    "length_words": "≈ réf.",
    "summac": "(descriptif)",
}


def with_arrow(metric: str) -> str:
    """Column label with its comparison direction, e.g. "rougeL ↑"."""
    return f"{metric} {DIRECTION[metric]}" if metric in DIRECTION else metric


def best_mask(
    table: Any, group_level: str | None = None, target_length: float | None = None
) -> Any:
    """Boolean frame: True where a value is the best of its column (within each index group).

    "↑" -> max, "↓" -> min, "≈ réf." -> closest to ``target_length``; descriptive or unknown
    metrics are never marked.
    """
    import pandas as pd

    mask = pd.DataFrame(False, index=table.index, columns=table.columns)
    groups = table.groupby(level=group_level).groups.values() if group_level else [table.index]
    for col in table.columns:
        direction = DIRECTION.get(col)
        for idx in groups:
            values = table.loc[idx, col].astype(float)
            if direction == "↑":
                best = values == values.max()
            elif direction == "↓":
                best = values == values.min()
            elif direction == "≈ réf." and target_length is not None:
                gap = (values - target_length).abs()
                best = gap == gap.min()
            else:
                continue
            if len(values) > 1 and not best.all():  # a tie everywhere marks nothing
                mask.loc[idx, col] = best
    return mask


# --------------------------------------------------------------------------- question intents

# Priority order: the first match is the primary intent. Patterns target summaries (short,
# well-formed questions); several intents can co-occur ("causes and treatments").
INTENTS: list[tuple[str, re.Pattern[str]]] = [
    ("side effects", re.compile(r"\bside[- ]effects?\b|\badverse\b", re.I)),
    (
        "interaction",
        re.compile(r"\btaken (?:together|with)\b|\binteract\w*|\bcombin\w+\b|\bmix\w*\b", re.I),
    ),
    ("dosage", re.compile(r"\bdos(?:e|es|age|ing)\b|\bhow (?:much|often)\b", re.I)),
    (
        "drug facts",
        re.compile(
            r"\bmanufactur\w*|\bapprov\w*|\bstor(?:e|ed|age)\b|\bingredients?\b|\bgeneric\b",
            re.I,
        ),
    ),
    ("safety", re.compile(r"\bsafe\w*|\bdangerous\b|\bharmful\b", re.I)),
    (
        "test / diagnosis",
        re.compile(r"\bdiagnos\w*|\btest(?:s|ing|ed)?\b|\bscreening\b|\bscans?\b", re.I),
    ),
    (
        "inheritance",
        re.compile(r"\binherit\w*|\bhereditar\w*|\bgenetic\b|\bpassed (?:on|down)\b", re.I),
    ),
    (
        "treatment",
        re.compile(
            r"\btreat\w*|\btherap\w*|\bcures?\b|\bremed\w*|\bmanag\w+|\boptions?\b|\brelie\w+"
            r"|\balternatives?\b|\bprocedures? (?:for|to)\b|\bstop\w* the progression\b|\bfoods?\b"
            r"|\bdiet\b|\bhow (?:can|do|should) (?:i|we|you) (?:improve|increase|stop|help|get rid"
            r"|reduce|lower)\b",
            re.I,
        ),
    ),
    ("cause", re.compile(r"\bcaus\w*|\bwhy\b|\brisk factors?\b|\btrigger\w*", re.I)),
    ("symptoms", re.compile(r"\bsymptoms?\b|\bsigns? of\b", re.I)),
    (
        "complications",
        re.compile(r"\blead to\b|\bdangers?\b|\blong[- ]term effects?\b|\bcomplications?\b", re.I),
    ),
    ("transmission", re.compile(r"\btransmi\w*|\bcontagious\b|\bspread\w*", re.I)),
    (
        "prognosis",
        re.compile(
            r"\bprognosis\b|\boutlook\b|\blife expectancy\b|\brecover\w*|\bresume\b"
            r"|\b(?:success|failure) rates?\b",
            re.I,
        ),
    ),
    ("prevention", re.compile(r"\bprevent\w*|\bavoid\w*", re.I)),
    (
        "resources",
        re.compile(
            r"\binformation\b|\bwhere can\b|\bfind (?:a|an|someone|doctors?|physicians?)\b"
            r"|\bsupport groups?\b|\bregistry\b|\bspeciali[sz]\w*|\bclinical trials?\b"
            r"|\b(?:doctors?|physicians?|surgeons?|clinics?|hospitals?)\b|\bresources?\b"
            r"|\bcan you tell me\b|\bresearch\b",
            re.I,
        ),
    ),
    (
        "definition",
        re.compile(
            r"^\s*what (?:is|are)\b(?!\s+the\b)|\bdifference between\b|\bstages? of\b"
            r"|\btypes? of\b",
            re.I,
        ),
    ),
    ("possibility", re.compile(r"^\s*(?:can|could|does|do|is|are|should|will|would)\b", re.I)),
]


def intents(question: str) -> tuple[str, ...]:
    """All intents of a question, in priority order (empty tuple if none matches)."""
    return tuple(name for name, pattern in INTENTS if pattern.search(question))


def primary_intent(question: str) -> str:
    found = intents(question)
    return found[0] if found else "other"


def opening(text: str, n: int = 4) -> str:
    """The first ``n`` words, lower-cased: how a summary starts (template detection)."""
    return " ".join(re.findall(r"[a-z0-9'-]+", text.lower())[:n])


# --------------------------------------------------------------------------- loading


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_system(
    results_dir: Path, run_glob: str, split: str, decodings: Sequence[str]
) -> list[dict[str, Any]]:
    """One row per (run, decoding, example): prediction + every per-example score."""
    rows: list[dict[str, Any]] = []
    for run_dir in sorted(results_dir.glob(run_glob)):
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        for decoding in decodings:
            preds = {
                p["id"]: p["prediction"]
                for p in _jsonl(run_dir / "predictions" / f"{split}.{decoding}.jsonl")
            }
            for score in _jsonl(run_dir / "scores" / f"{split}.{decoding}.scores.jsonl"):
                rows.append(
                    {
                        "run": run_dir.name,
                        "seed": manifest["seed"],
                        "decoding": decoding,
                        "prediction": preds[score["id"]],
                        **score,
                    }
                )
    return rows


# --------------------------------------------------------------------------- jargon losses


def term_record(term: Term) -> dict[str, str]:
    return {"text": term.text, "norm": term.norm, "kind": term.kind, "label": term.label}


def _find(text: str, terms: Iterable[dict[str, str]]) -> dict[str, str] | None:
    return next((t for t in terms if t["text"] == text), None)


def in_text(term: str, text: str) -> bool:
    """Whole-word presence of a term in a text, after the matcher's normalization.

    Word boundaries are regex ones: normalization keeps "." and "-" (doses, "16p-13.11"), so
    "shaking." still contains "shaking" and "16p-13.11" contains "16p".
    """
    norm = normalize_term(term)
    return (
        bool(norm)
        and re.search(rf"(?<!\w){re.escape(norm)}(?!\w)", normalize_term(text)) is not None
    )


def split_lost(
    lost_terms: Sequence[str],
    reference_terms: Sequence[dict[str, str]],
    source_terms: Sequence[dict[str, str]],
    source_text: str = "",
    threshold: float = 85.0,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Lost reference terms -> (present in the question: a real loss, absent: expert wording).

    "Present" means matched by an extracted question term, or found word for word in the
    question text (the extractor can miss a term in a long patient e-mail).
    """
    in_source, expert_only = [], []
    for text in lost_terms:
        term = _find(text, reference_terms) or {"text": text, "norm": text.lower(), "label": ""}
        found = in_text(text, source_text) or any(
            terms_match(term["norm"], s["norm"], threshold) for s in source_terms
        )
        (in_source if found else expert_only).append(term)
    return in_source, expert_only


HALLUCINATION_KINDS = ("in question text", "shares a word with the question", "no lexical link")


def hallucination_kind(term: str, source_text: str) -> str:
    """What a term counted as hallucinated (HR) really is, from the question text alone.

    - in question text: word for word in the question; the extractor missed it there, so HR
      counts a faithful term as invented (measurement artifact);
    - shares a word with the question: a variant or paraphrase ("radiation therapy" for
      "radiation treatments"), compared on 5-letter prefixes of words of 4+ letters;
    - no lexical link: a synonym the question does not contain, or a real invention.
    """
    if in_text(term, source_text):
        return HALLUCINATION_KINDS[0]
    source_words = {w[:5] for w in normalize_term(source_text).split() if len(w) >= 4}
    if any(w[:5] in source_words for w in normalize_term(term).split() if len(w) >= 4):
        return HALLUCINATION_KINDS[1]
    return HALLUCINATION_KINDS[2]


# --------------------------------------------------------------------------- error taxonomy

ERROR_FLAGS = (
    "jargon lost (in question)",
    "jargon lost (expert wording)",
    "hallucinated term",
    "focus / intent mismatch",
    "too long",
    "copy",
)


def error_flags(
    prediction: str,
    reference: str,
    lost_in_source: Sequence[Any],
    lost_expert: Sequence[Any],
    hallucinated: Sequence[Any],
    copy_ratio: float,
    length_slack: float = 1.5,
    copy_threshold: float = 0.5,
) -> dict[str, bool]:
    """Automatic error flags for one prediction (several can be true at once)."""
    pred_intents, ref_intents = set(intents(prediction)), set(intents(reference))
    return {
        "jargon lost (in question)": bool(lost_in_source),
        "jargon lost (expert wording)": bool(lost_expert),
        "hallucinated term": bool(hallucinated),
        # disjoint intent sets; unknown intents on either side are not counted as errors
        "focus / intent mismatch": bool(pred_intents and ref_intents)
        and not (pred_intents & ref_intents),
        "too long": len(prediction.split()) > length_slack * max(1, len(reference.split())),
        "copy": copy_ratio > copy_threshold,
    }

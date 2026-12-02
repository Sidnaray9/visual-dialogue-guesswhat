"""Output checking: Oracle answer normalisation, Questioner guards and selector parsing.

Small models drift: they echo the prompt, explain themselves, ask open questions or
repeat themselves. These checks turn free text into game moves, and say why a move
was rejected so the model can be re-prompted.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter

ANSWERS = ("Yes", "No", "N/A")


def normalize_answer(raw: str) -> str | None:
    """Map Oracle output to Yes / No / N/A, or None if nothing valid is found.
    Order: exact match, then prefix ("yes, because..."), then first whole-word hit."""
    text = str(raw).strip().lower()
    canon = {a.lower(): a for a in ANSWERS}
    if text in canon:
        return canon[text]
    for key, val in canon.items():
        if text.startswith(key):
            return val
    m = re.search(r"\b(yes|no|n/a)\b", text)
    return canon[m.group(1)] if m else None


def is_strict(raw: str) -> bool:
    return str(raw).strip().lower() in {"yes", "no", "n/a"}


def output_rates(raws: list) -> dict:
    """Strict-valid rate (exact label) and recoverable rate (normalisable)."""
    n = len(raws)
    return {"n": n,
            "strict_valid_rate": sum(map(is_strict, raws)) / n if n else 0.0,
            "recoverable_rate": sum(normalize_answer(r) is not None for r in raws) / n if n else 0.0}


YES_NO_OPENERS = ("is ", "are ", "do ", "does ", "did ", "can ", "could ", "has ", "have ", "had ",
                  "was ", "were ", "will ", "would ", "should ")
LEAK_PHRASES = ("candidate [", "candidate number", "which candidate", "bounding box", "bbox", "red box",
                "red outline", "annotation", "prompt", "rule", "questioner", "oracle", "of course",
                "based on the previous", "to narrow down", "i will ask", "i'll ask", "i have identified",
                "the target is")
MAX_WORDS = 28
DUPLICATE_SIMILARITY = 0.84


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower()).rstrip(" ?.!,")


def check_question(question: str | None, history: list) -> tuple[bool, str]:
    """Is this a usable new yes/no question? Returns (ok, reason)."""
    if not question or not str(question).strip():
        return False, "empty"
    q = str(question).strip()
    low = q.lower()
    if q.count("?") != 1 or not q.endswith("?"):
        return False, "not exactly one question"
    if len(q.split()) > MAX_WORDS:
        return False, "too long"
    if not low.startswith(YES_NO_OPENERS):
        return False, "not a yes/no question"
    if any(p in low for p in LEAK_PHRASES):
        return False, "meta-language or annotation leakage"
    if re.search(r"\[\s*\d+\s*\]", q):
        return False, "mentions a candidate index"
    for role, old in history:
        if role == "Q" and difflib.SequenceMatcher(None, _norm(q), _norm(old)).ratio() >= DUPLICATE_SIMILARITY:
            return False, "repeats an earlier question"
    return True, "valid"


SPATIAL_FALLBACKS = (
    "Is the target on the left half of the image?",
    "Is the target on the right half of the image?",
    "Is the target in the upper half of the image?",
    "Is the target in the lower half of the image?",
    "Is the target larger than most of the other candidate objects?",
    "Is the target near the centre of the image?",
)


def fallback_question(candidates: list, history: list) -> str:
    """Rule-based question when the model keeps failing the guard: first the
    category that best halves the candidates, then fixed spatial questions."""
    asked = {_norm(t) for r, t in history if r == "Q"}
    cats = [str(o.get("category", "")).strip().lower() for o in candidates]
    cats = [c for c in cats if c]
    if cats:
        counts = Counter(cats)
        best = min(counts, key=lambda c: abs(counts[c] - len(cats) / 2))
        q = f"Is the target a {best}?"
        if _norm(q) not in asked:
            return q
    return next((q for q in SPATIAL_FALLBACKS if _norm(q) not in asked), SPATIAL_FALLBACKS[-1])


def parse_selection(text: str | None, candidates: list) -> int | None:
    """Recover a candidate index conservatively: a bare integer; else exactly one
    in-range integer in the text; else a category named that only one candidate has."""
    if text is None:
        return None
    raw, n = str(text).strip(), len(candidates)
    if re.fullmatch(r"\d+", raw):
        return int(raw) if int(raw) < n else None
    nums = sorted({int(x) for x in re.findall(r"\b\d+\b", raw) if int(x) < n})
    if len(nums) == 1:
        return nums[0]
    by_cat: dict = {}
    for i, o in enumerate(candidates):
        c = str(o.get("category", "")).strip().lower()
        if c:
            by_cat.setdefault(c, []).append(i)
    named = sorted({idx[0] for c, idx in by_cat.items()
                    if len(idx) == 1 and re.search(rf"\b{re.escape(c)}\b", raw.lower())})
    return named[0] if len(named) == 1 else None

"""CPU tests for everything that does not need the model."""

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from guesswhat import data, prompts  # noqa: E402
from guesswhat import parsing as P  # noqa: E402

CANDS = [
    {"object_id": 1, "category": "person", "bbox": [10, 10, 50, 100]},
    {"object_id": 2, "category": "person", "bbox": [100, 10, 50, 100]},
    {"object_id": 3, "category": "tennis racket", "bbox": [60, 80, 30, 20]},
    {"object_id": 4, "category": "ball", "bbox": [150, 20, 5, 5]},
]


def test_normalize_answer():
    assert P.normalize_answer(" yes ") == "Yes"
    assert P.normalize_answer("No, it is not.") == "No"
    assert P.normalize_answer("n/a") == "N/A"
    assert P.normalize_answer("I think the answer is yes") == "Yes"
    assert P.normalize_answer("maybe") is None
    rates = P.output_rates(["Yes", "no.", "hmm"])
    assert rates["strict_valid_rate"] == 1 / 3 and abs(rates["recoverable_rate"] - 2 / 3) < 1e-9


def test_question_guard():
    hist = [("Q", "Is the target a person?"), ("A", "No")]
    assert P.check_question("Is it red?", hist) == (True, "valid")
    assert P.check_question("What colour is it?", hist)[1] == "not a yes/no question"
    assert P.check_question("Is it red? Is it big?", hist)[1] == "not exactly one question"
    assert P.check_question("Is candidate [2] the target?", hist)[0] is False
    assert P.check_question("Is the target a person ?", hist)[1] == "repeats an earlier question"
    assert P.check_question("Is the bounding box on the left?", hist)[0] is False


def test_fallback_splits_categories_then_space():
    q1 = P.fallback_question(CANDS, [])
    assert q1 == "Is the target a person?"          # 2 of 4 candidates: the best split
    q2 = P.fallback_question(CANDS, [("Q", q1), ("A", "No")])
    assert q2 == P.SPATIAL_FALLBACKS[0]


def test_parse_selection():
    assert P.parse_selection("2", CANDS) == 2
    assert P.parse_selection("7", CANDS) is None
    assert P.parse_selection("The answer is 3.", CANDS) == 3
    assert P.parse_selection("It is the tennis racket.", CANDS) == 2   # unique category
    assert P.parse_selection("It is the person.", CANDS) is None        # ambiguous category
    assert P.parse_selection("1 or 2", CANDS) is None


def test_prompts_and_split():
    img = Image.new("RGB", (200, 120), "white")
    assert '[2] tennis racket {"bbox_2d": [300, 666, 450, 832]}' in prompts.boxes_text(CANDS, img)
    oracle = prompts.oracle_instruction(img, "Is it a ball?", CANDS, 3)
    assert "candidate [3], category: ball" in oracle and "Is it a ball?" in oracle
    msgs = prompts.questioner_messages(img, CANDS, [], retry_reason="too long")
    assert msgs[0]["role"] == "system" and msgs[1]["content"][0]["type"] == "image"
    assert "bbox" not in msgs[1]["content"][1]["text"]   # Questioner sees labels, not coordinates
    g = data.Game(img, CANDS, 2)
    assert g.annotated.size == img.size and g.annotated is not img
    test, tr, va = data.split_by_image(list(range(120)))
    assert test == list(range(20)) and len(tr) == 80 and len(va) == 20 and not set(tr) & set(va)

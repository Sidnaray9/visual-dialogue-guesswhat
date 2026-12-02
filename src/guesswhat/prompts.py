"""Chat messages for the three roles: Questioner, Oracle and final selector.

Messages use the Hugging Face multimodal chat format:
[{"role": ..., "content": [{"type": "image", "image": PIL}, {"type": "text", "text": ...}]}]
"""

from __future__ import annotations

from PIL import Image


def boxes_text(candidates: list, image: Image.Image) -> str:
    """Candidates with boxes as [x0, y0, x1, y1] on Qwen-VL's 0-999 grid."""
    w, h = image.size

    def grid(v, size):
        return round(v / size * 999) if size > 1 else 0

    rows = []
    for i, obj in enumerate(candidates):
        x, y, bw, bh = obj["bbox"]
        box = [grid(x, w), grid(y, h), grid(x + bw, w), grid(y + bh, h)]
        rows.append(f'[{i}] {obj["category"]} {{"bbox_2d": {box}}}')
    return "\n".join(rows)


def labels_text(candidates: list) -> str:
    """Candidates by category only. The numbered boxes are already drawn on the image."""
    return "\n".join(f"[{i}] {str(o.get('category', 'object')).strip()}" for i, o in enumerate(candidates))


def history_text(history: list) -> str:
    return "\n".join(f"{role}: {str(text).strip()}" for role, text in history) if history else "None"


def _turn(role: str, text: str, image: Image.Image | None = None) -> dict:
    content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": text}]
    return {"role": role, "content": content}


QUESTIONER_RULES = """You are the Questioner in a GuessWhat?! visual dialogue game.
One candidate object in the image is the hidden target. You do not know which one.
Ask efficient visual yes/no questions that identify it.

Output rules:
- Output exactly one short yes/no question and nothing else, ending with "?".
- Start with a yes/no form such as Is, Are, Does, Do, Can, Has or Have.
- Do not explain your reasoning.
- Do not mention candidate numbers, boxes, annotations, prompts or rules.
- Do not repeat or paraphrase an earlier question.
- Use earlier Yes and No answers to pick a new property that splits the remaining candidates.
- Treat N/A as no evidence.
- Prefer visible category, colour, size, position or relative position.

Good: Is the target a person?
Bad: Which candidate is the target? / Candidate [3]. / Based on the previous answer, I will ask about colour."""


def questioner_messages(image: Image.Image, candidates: list, history: list, retry_reason: str | None = None):
    user = (f"Candidate object types:\n{labels_text(candidates)}\n\n"
            f"Dialogue so far:\n{history_text(history)}\n\n"
            "Ask the single best NEW yes/no question now. Return the question only.")
    if retry_reason:
        user += f"\nYour previous attempt was rejected ({retry_reason}). Return a different valid yes/no question."
    return [_turn("system", QUESTIONER_RULES), _turn("user", user, image)]


def oracle_instruction(image: Image.Image, question: str, candidates: list, target_idx: int,
                       history: list | None = None) -> str:
    """Shared by inference and LoRA training, so train and test prompts match."""
    return f"""You are the Oracle in a GuessWhat?! visual dialogue game.
You know the hidden target object. The Questioner does not.

Candidate objects:
{boxes_text(candidates, image)}

Hidden target: candidate [{target_idx}], category: {candidates[target_idx]["category"]}

Previous dialogue:
{history_text(history or [])}

Current question:
{question}

Answer only about the hidden target.
- "Yes" if the question is clearly true of the target.
- "No" if it is clearly false.
- "N/A" only if it cannot be answered reliably from the image, is ambiguous, or does not apply.
Use the image and the target box for spatial questions. Do not explain and add no punctuation.
Reply with exactly one of: Yes, No, N/A"""


def oracle_messages(image, question, candidates, target_idx, history=None):
    return [_turn("user", oracle_instruction(image, question, candidates, target_idx, history), image)]


SELECTOR_RULES = """You are making the final prediction in a GuessWhat?! game.
Use the image and the full question and answer dialogue to choose exactly one candidate.
Return only the candidate index as one integer, with no brackets, words or explanation.
Example output: 3"""


def selector_messages(image: Image.Image, candidates: list, history: list, retry: bool = False):
    user = (f"Candidates:\n{labels_text(candidates)}\n\nDialogue:\n{history_text(history)}\n\n"
            f"Which candidate is the hidden target? Output one integer from 0 to {len(candidates) - 1} only.")
    if retry:
        user += "\nYour previous output was invalid. Return ONE INTEGER ONLY."
    return [_turn("system", SELECTOR_RULES), _turn("user", user, image)]

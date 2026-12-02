"""GuessWhat?! games: streaming, parsing, annotation and an image-level split."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

HF_DATASET = "jxu124/guesswhat"  # public Hugging Face copy of GuessWhat?!


@dataclass
class Game:
    image: Image.Image            # original image
    candidates: list              # [{"object_id", "category", "bbox": [x, y, w, h]}, ...]
    target_idx: int               # index of the hidden target in candidates
    qas: list = field(default_factory=list)  # human dialogue: [{"q": ..., "a": ...}, ...]

    @property
    def annotated(self) -> Image.Image:
        return annotate(self.image, self.candidates)


def stream_games(split: str = "test", n: int | None = None):
    """Yield the first n games of a split without downloading the whole dataset."""
    from datasets import load_dataset

    stream = load_dataset(HF_DATASET, split=split, streaming=True)
    if n is not None:
        stream = stream.take(n)
    for row in stream:
        yield to_game(row)


def to_game(row: dict) -> Game:
    candidates = row["objects"]["objects_values"]
    target_idx = next(i for i, o in enumerate(candidates) if o["object_id"] == row["object_id"])
    return Game(row["image_raw"], candidates, target_idx, list(row.get("qas", [])))


def annotate(image: Image.Image, candidates: list) -> Image.Image:
    """Copy of the image with each candidate's box outlined and numbered."""
    out = image.convert("RGB").copy()
    pen = ImageDraw.Draw(out)
    for i, obj in enumerate(candidates):
        x, y, w, h = obj["bbox"]
        pen.rectangle([x, y, x + w, y + h], outline=(230, 30, 30), width=2)
        pen.text((x + 3, y + 3), str(i), fill=(230, 30, 30))
    return out


def split_by_image(games: list, n_heldout: int = 20, val_fraction: float = 0.2, seed: int = 42):
    """First n_heldout games are the test set; the rest are shuffled and split
    80/20 at image level, so no image's questions leak between train and val."""
    heldout, pool = games[:n_heldout], list(games[n_heldout:])
    random.Random(seed).shuffle(pool)
    cut = int((1 - val_fraction) * len(pool))
    return heldout, pool[:cut], pool[cut:]

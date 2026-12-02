"""Playing full games (Questioner vs Oracle, then a final guess) and scoring the Oracle alone."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch

from . import parsing as P
from . import prompts
from .model import reply


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ask(q_model, q_proc, image, candidates, history, attempts: int = 3, temperature: float = 0.25):
    """Questioner turn with the guard. Returns (question, attempts_used, used_fallback)."""
    reason = None
    for i in range(1, attempts + 1):
        msgs = prompts.questioner_messages(image, candidates, history, retry_reason=reason)
        q = reply(q_model, q_proc, msgs, max_new_tokens=24, sample=True, temperature=temperature)
        ok, reason = P.check_question(q, history)
        if ok:
            return q.strip(), i, False
    return P.fallback_question(candidates, history), attempts, True


def guess(q_model, q_proc, image, candidates, history, attempts: int = 3):
    """Final selection. Returns (index or None, raw_text, attempts_used)."""
    raw = None
    for i in range(1, attempts + 1):
        raw = reply(q_model, q_proc, prompts.selector_messages(image, candidates, history, retry=i > 1),
                    max_new_tokens=6)
        idx = P.parse_selection(raw, candidates)
        if idx is not None:
            return idx, raw, i
    return None, raw, attempts


def play(games, q_model, q_proc, o_model, o_proc, turns: int = 5, seed: int = 42, name: str = "system",
         temperature: float = 0.25, log=print):
    """Play every game. Returns (game_df, turn_df, summary dict)."""
    seed_everything(seed)
    game_rows, turn_rows, oracle_raw = [], [], []
    for gi, g in enumerate(games):
        image, history = g.annotated, []
        for t in range(turns):
            q, n_tries, fell_back = ask(q_model, q_proc, image, g.candidates, history, temperature=temperature)
            raw = reply(o_model, o_proc, prompts.oracle_messages(image, q, g.candidates, g.target_idx, history),
                        max_new_tokens=8)
            oracle_raw.append(raw)
            a = P.normalize_answer(raw) or "N/A"
            history += [("Q", q), ("A", a)]
            turn_rows.append(dict(system=name, game=gi, turn=t + 1, question=q, answer=a,
                                  attempts=n_tries, fallback=fell_back))
        pred, raw_sel, sel_tries = guess(q_model, q_proc, image, g.candidates, history)
        game_rows.append(dict(system=name, game=gi, target=g.target_idx, prediction=pred,
                              correct=pred == g.target_idx, selector_valid=pred is not None, raw_selection=raw_sel))
        if log and gi < 3:
            log(f"\n[{name}] game {gi}: target={g.target_idx} prediction={pred}")
            for role, text in history:
                log(f"  {role}: {text}")
    games_df, turns_df = pd.DataFrame(game_rows), pd.DataFrame(turn_rows)
    rates = P.output_rates(oracle_raw)
    summary = dict(system=name, games=len(games_df), game_accuracy=games_df["correct"].mean(),
                   selector_valid_rate=games_df["selector_valid"].mean(),
                   question_fallback_rate=turns_df["fallback"].mean(),
                   mean_question_attempts=turns_df["attempts"].mean(),
                   oracle_strict_valid_rate=rates["strict_valid_rate"])
    return games_df, turns_df, summary


def oracle_cases(games, questions_per_image: int = 3) -> list:
    """Held-out Oracle benchmark: the human questions and gold answers for each game."""
    cases = []
    for gi, g in enumerate(games):
        image = g.annotated
        for qi, qa in enumerate(g.qas[:questions_per_image]):
            gold = P.normalize_answer(qa["a"])
            if gold is None:
                raise ValueError(f"unexpected gold answer {qa['a']!r}")
            cases.append(dict(case=f"{gi}_{qi}", image=image, candidates=g.candidates,
                              target_idx=g.target_idx, question=qa["q"], gold=gold))
    return cases


def score_oracle(model, proc, cases) -> pd.DataFrame:
    rows = []
    for c in cases:
        raw = reply(model, proc, prompts.oracle_messages(c["image"], c["question"], c["candidates"],
                                                         c["target_idx"]), max_new_tokens=8)
        pred = P.normalize_answer(raw)
        rows.append(dict(case=c["case"], question=c["question"], gold=c["gold"], raw=raw, prediction=pred,
                         correct=pred == c["gold"], strict_valid=P.is_strict(raw)))
    return pd.DataFrame(rows)

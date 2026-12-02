"""Full experiment on a GPU: zero-shot Oracle and games, LoRA fine-tuning of the
Oracle, then the same Oracle benchmark and games with the fine-tuned Oracle.

    python scripts/run_experiment.py --config configs/default.yaml
    python scripts/run_experiment.py --skip-train   # reuse outputs/merged_oracle
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guesswhat import data, game, model, train  # noqa: E402


def oracle_summary(df):
    by_gold = df.groupby("gold")["correct"].mean().round(4).to_dict()
    return {"cases": len(df), "accuracy": round(float(df["correct"].mean()), 4), "accuracy_by_gold": by_gold}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = ROOT / cfg["output_dir"]
    out.mkdir(exist_ok=True)

    games = list(data.stream_games(cfg["split"], cfg["n_images"]))
    test, tr, va = data.split_by_image(games, cfg["n_heldout"], cfg["val_fraction"], cfg["seed"])
    cases = game.oracle_cases(test, cfg["questions_per_image"])
    print(f"held-out images {len(test)}, oracle cases {len(cases)}, train images {len(tr)}, val images {len(va)}")

    qm, qp = model.load(cfg["model_id"])
    results = {}
    zero = game.score_oracle(qm, qp, cases)
    zero.to_csv(out / "oracle_zero_shot.csv", index=False)
    results["oracle_zero_shot"] = oracle_summary(zero)
    g, t, s = game.play(test, qm, qp, qm, qp, cfg["turns"], cfg["seed"], "zero-shot Oracle",
                        cfg["question_temperature"])
    g.to_csv(out / "games_zero_shot.csv", index=False)
    t.to_csv(out / "turns_zero_shot.csv", index=False)
    results["games_zero_shot"] = s

    merged = out / "merged_oracle"
    if not a.skip_train:
        log = train.train_oracle(cfg["model_id"], tr, va, str(out / "oracle_lora"), cfg)
        results["train_log"] = [r for r in log if "eval_loss" in r or "loss" in r]
        train.merge_adapter(cfg["model_id"], str(out / "oracle_lora"), str(merged))
    om, op = model.load(str(merged))
    tuned = game.score_oracle(om, op, cases)
    tuned.to_csv(out / "oracle_lora.csv", index=False)
    results["oracle_lora"] = oracle_summary(tuned)
    g, t, s = game.play(test, qm, qp, om, op, cfg["turns"], cfg["seed"], "LoRA Oracle", cfg["question_temperature"])
    g.to_csv(out / "games_lora.csv", index=False)
    t.to_csv(out / "turns_lora.csv", index=False)
    results["games_lora"] = s

    (out / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()

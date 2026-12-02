# GuessWhat?! Visual Dialogue with Small Vision-Language Models

Two copies of a 0.8B vision-language model play GuessWhat?!: one asks yes/no questions, the other answers, until the hidden object is found. LoRA fine-tuning raised the answering model's accuracy from 62% to 72%, but games won stayed the same; a better question prompt is what doubled the win rate, from 15% to 30%.

![Oracle accuracy before and after LoRA, and games won by prompt version](assets/oracle_and_games.png)

## Why I built this
Many useful assistants must ask clarifying questions about what they see before they act. GuessWhat?! (de Vries et al., 2017) is a clean test bed for this: a *Questioner* must identify a hidden object in a photo by asking yes/no questions, and an *Oracle* that knows the target answers them. I wanted to know how far a small open model (Qwen3.5-0.8B) can get in both roles, and which role limits the team. I built this during my MSc in AI.

## What I did
- **Built the three roles as prompts over one model.**
  - The Questioner sees the image with numbered boxes and the candidate categories.
  - The Oracle also sees each box on Qwen-VL's 0-999 coordinate grid, plus the target.
  - A selector makes the final guess after 5 question turns.
- **Turned free text into valid moves.**
  - Oracle output is normalised to Yes / No / N/A. I track a strict-valid rate (exact label) and a recoverable rate (label found inside extra text).
  - Each question passes a guard: exactly one question, a yes/no opener, at most 28 words, no references to boxes, candidate numbers or the prompt, and no near-duplicates (string similarity of 0.84 or more against earlier questions).
  - A rejected question is re-prompted with the reason. After 3 failures, a rule-based fallback asks about the category that best halves the candidates, then about position.
  - The selector's output is parsed conservatively: a bare index, a single in-range number, or a category that only one candidate has.
- **Fine-tuned the Oracle with LoRA** on human answers from GuessWhat?!:
  - Adapters (r = 8, alpha = 16, dropout 0.05) on all 7 attention and MLP projections, so 3.2M trainable parameters (0.37%).
  - 2 epochs, lr 1e-4, cosine schedule with warm-up, bf16.
  - Train and validation are split **by image** (80 / 20 images, 364 / 82 questions), so questions about one image never sit on both sides.
  - The Oracle prompt is a single shared function, so the training and test prompts are identical.
- **Evaluated each part separately.** The Oracle was scored on 53 held-out human questions (first 3 questions of 20 unseen images). Full games were played on the same 20 images with the base Oracle and the fine-tuned Oracle.

## Results
**Where these numbers come from:** every number below is from the saved outputs of my original Colab run: a single run (seed 42) on 20 held-out images, recorded in `results/original_runs.json`. The code in this repository is a clean rebuild of that pipeline. Its CPU-side parts (parsing, guards, prompts, data split) are unit-tested, but the rebuilt pipeline has not yet been re-run end to end on a GPU, so it has not reproduced these numbers yet.

| Oracle | Accuracy, all 53 | Gold = Yes (23) | Gold = No (30) | Strict-valid output |
|---|---|---|---|---|
| Zero-shot Qwen3.5-0.8B | 62.3% | 95.7% | 36.7% | 100% |
| LoRA fine-tuned | **71.7%** | 60.9% | 80.0% | 100% |

| Questioner prompt (20 games, 5 questions each) | Won, zero-shot Oracle | Won, LoRA Oracle | Questions from fallback |
|---|---|---|---|
| First prompt (instructions in the user turn) | 15% | 15% | 80 to 82% (with guard) |
| Role-separated system prompt, labels only, guard | **30%** | **30%** | 61 to 64% |

What this shows:
- The zero-shot Oracle mostly says "Yes". Fine-tuning corrects that, but it overshoots towards "No".
- A better Oracle did not win more games. The bottleneck is the Questioner: even with the improved prompt, more than 60% of its questions failed the guard and were replaced by fallback questions.
- These are single runs on 20 games, so a 15-point gap is 3 games. Treat the game numbers as indicative.

## Tech stack
Python, PyTorch, Hugging Face Transformers (Qwen3.5-0.8B), PEFT (LoRA), TRL (SFTTrainer), Datasets (streaming), Pillow, pandas, pytest

## How to run
```bash
git clone https://github.com/Sidnaray9/visual-dialogue-guesswhat.git
cd visual-dialogue-guesswhat
pip install -r requirements.txt
pytest -q                                   # CPU tests: parsing, guards, prompts, split
python scripts/run_experiment.py            # needs a GPU (about 30 min of LoRA training)
```
No local GPU? Open `notebooks/colab_run_experiment.ipynb` in Google Colab with a GPU runtime.
A re-run will not necessarily match the tables above exactly: they come from the original run, not from this rebuilt code.

## Project structure
```
src/guesswhat/data.py      stream games from Hugging Face, draw numbered boxes, split by image
src/guesswhat/prompts.py   Questioner, Oracle and selector messages
src/guesswhat/parsing.py   answer normalisation, question guard, fallback questions, selection parsing
src/guesswhat/model.py     load Qwen3.5 and generate one reply
src/guesswhat/game.py      play games, build and score the Oracle benchmark
src/guesswhat/train.py     LoRA SFT of the Oracle, adapter merging
scripts/run_experiment.py  end-to-end experiment
configs/default.yaml       model, data sizes, LoRA and training settings
results/original_runs.json numbers reported above
```

## What I'd do next
- **A candidate-elimination Questioner:** keep an explicit list of candidates still consistent with the answers, and ask only questions that split that list. This targets the bottleneck directly.
- Evaluate on a few hundred games over 3 seeds and report mean ± std, so differences of a few games are not mistaken for progress.
- Balance the Oracle's training data by answer, or weight the loss, to remove the shift towards "No".

## Acknowledgements
Dataset: GuessWhat?! (de Vries, Strub, Chandar, Pietquin, Larochelle and Courville, 2017, [arXiv:1611.08481](https://arxiv.org/abs/1611.08481)), via the Hugging Face copy [`jxu124/guesswhat`](https://huggingface.co/datasets/jxu124/guesswhat); images from MS COCO. Model: [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Qwen team). Libraries: Hugging Face Transformers, PEFT, TRL and Datasets; PyTorch; Pillow. Method: LoRA (Hu et al., 2021).

## License
MIT

---
Built by Sid Narayanan · [LinkedIn](https://www.linkedin.com/in/siddharth-narayanan-19b86722a/) · [GitHub](https://github.com/Sidnaray9)

# Data

The code streams the [GuessWhat?!](https://arxiv.org/abs/1611.08481) dataset (de Vries et al., 2017) from the public Hugging Face copy [`jxu124/guesswhat`](https://huggingface.co/datasets/jxu124/guesswhat). Nothing is downloaded in full and nothing is stored in this repo.

Each game has:
- a COCO image;
- the candidate objects (category plus a COCO box `[x, y, w, h]`);
- the hidden target's `object_id`;
- the human question and answer dialogue (`qas`).

The experiment uses the first 120 games of the `test` split:
- the first 20 games are held out for the Oracle benchmark and the games;
- the remaining 100 are split by image into 80 for fine-tuning and 20 for validation.

The images come from MS COCO and follow COCO's terms of use.

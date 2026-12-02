"""LoRA fine-tuning of the Oracle on human GuessWhat?! answers (GPU required)."""

from __future__ import annotations

from . import parsing as P
from . import prompts


def oracle_sft_rows(games) -> list:
    """One chat example per human question: Oracle instruction plus image -> gold answer."""
    rows = []
    for g in games:
        image = g.annotated
        for qa in g.qas:
            gold = P.normalize_answer(qa["a"])
            if gold is None:
                continue
            instruction = prompts.oracle_instruction(image, qa["q"], g.candidates, g.target_idx, [])
            rows.append({"images": [image], "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]},
                {"role": "assistant", "content": [{"type": "text", "text": gold}]},
            ]})
    return rows


def to_hf(rows):
    from datasets import Dataset, Image, Sequence

    return Dataset.from_list(rows).cast_column("images", Sequence(Image()))


def train_oracle(model_id: str, train_games, val_games, out_dir: str, cfg: dict):
    import torch
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    from .model import load

    model, proc = load(model_id)
    if proc.tokenizer.pad_token_id is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    proc.tokenizer.padding_side = "right"
    model.config.use_cache = False
    model.enable_input_require_grads()

    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=cfg["lora_targets"], bias="none", task_type="CAUSAL_LM")
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = SFTConfig(
        output_dir=out_dir, num_train_epochs=cfg["epochs"], learning_rate=cfg["lr"], weight_decay=0.01,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg["grad_accum"], warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type="cosine", max_grad_norm=1.0, logging_steps=10,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=None,  # never truncate away image tokens
        bf16=bf16, fp16=torch.cuda.is_available() and not bf16,
        remove_unused_columns=False, report_to="none", seed=cfg["seed"], data_seed=cfg["seed"])
    trainer = SFTTrainer(model=model, args=args, processing_class=proc, peft_config=lora,
                         train_dataset=to_hf(oracle_sft_rows(train_games)),
                         eval_dataset=to_hf(oracle_sft_rows(val_games)))
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(out_dir)
    proc.save_pretrained(out_dir)
    return trainer.state.log_history


def merge_adapter(model_id: str, adapter_dir: str, out_dir: str):
    """Fold the LoRA weights into the base model for plain inference."""
    from peft import PeftModel
    from transformers import AutoProcessor

    from .model import load

    base, _ = load(model_id)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="2GB")
    AutoProcessor.from_pretrained(adapter_dir).save_pretrained(out_dir)
    return out_dir

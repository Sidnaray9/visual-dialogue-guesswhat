"""Loading Qwen3.5 vision-language models and generating one reply."""

from __future__ import annotations

import torch


def pick_dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32


def load(model_id_or_path: str):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id_or_path)
    model = AutoModelForImageTextToText.from_pretrained(model_id_or_path, dtype=pick_dtype(), device_map="auto")
    model.eval()
    return model, processor


@torch.no_grad()
def reply(model, processor, messages: list, max_new_tokens: int = 32, sample: bool = False,
          temperature: float = 0.7, top_p: float = 0.8, top_k: int = 20) -> str:
    """Generate one reply with thinking disabled. Sampling defaults follow Qwen's
    suggested non-thinking vision settings; greedy when sample=False."""
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    images = [c["image"] for m in messages for c in m["content"] if c.get("type") == "image"]
    batch = processor(text=[prompt], images=images or None, return_tensors="pt", padding=True).to(model.device)
    eos = processor.tokenizer.eos_token_id
    kwargs = dict(max_new_tokens=max_new_tokens, do_sample=sample, pad_token_id=eos, eos_token_id=eos)
    if sample:
        kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)
    out = model.generate(**batch, **kwargs)
    new_tokens = out[0, batch["input_ids"].shape[1]:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()

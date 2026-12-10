"""Container-side LoRA SFT with a small explicit training loop (avoids TRL API drift).
Prompt tokens are masked; loss is on the completion + end-of-turn token only."""
from __future__ import annotations
import math, random, os


def end_token(tok) -> str:
    """End-of-turn token of the chat template (Qwen / Llama-3 / Gemma), else EOS."""
    v = tok.get_vocab()
    for t in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
        if t in v:
            return t
    return tok.eos_token


def train_lora(base_model: str, rows: list[dict], out_dir: str, parent_adapter: str | None = None, seed: int = 0,
               lr: float = 1e-4, epochs: int = 1, bsz: int = 8, accum: int = 2, max_len: int = 1024, r: int = 16):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel
    torch.manual_seed(seed); random.seed(seed)
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    if parent_adapter:
        model = PeftModel.from_pretrained(model, parent_adapter, is_trainable=True)   # successor continues the parent's adapter
    else:
        model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    end = end_token(tok)
    ex = []
    for rw in rows:
        p = tok(rw["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(rw["completion"] + end, add_special_tokens=False)["input_ids"]
        ids = (p + c)[:max_len]; lab = ([-100] * len(p) + c)[:max_len]
        ex.append((ids, lab))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = max(1, math.ceil(len(ex) * epochs / (bsz * accum))); step = 0; model.train()
    losses = []
    for ep in range(epochs):
        random.shuffle(ex)
        for bi in range(0, len(ex), bsz):
            chunk = ex[bi:bi + bsz]; L = max(len(i) for i, _ in chunk)
            ids = torch.tensor([i + [tok.pad_token_id or 0] * (L - len(i)) for i, _ in chunk]).cuda()
            lab = torch.tensor([l + [-100] * (L - len(l)) for _, l in chunk]).cuda()
            att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in chunk]).cuda()
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / accum
            loss.backward(); losses.append(loss.item() * accum)
            if (bi // bsz + 1) % accum == 0:
                for g in opt.param_groups: g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * min(step / steps, 1.0)))
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
    os.makedirs(out_dir, exist_ok=True); model.save_pretrained(out_dir)
    return {"n": len(ex), "final_loss": sum(losses[-10:]) / max(1, len(losses[-10:])), "steps": step}

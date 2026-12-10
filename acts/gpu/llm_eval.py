"""Container-side evaluation with vLLM (runs on Modal). Not importable without vllm installed."""
from __future__ import annotations
import re, numpy as np
from acts.dependence import synthetic_worlds as sw
from acts.gpu.prompts import render, SYSTEM

ANSWER_PREFILL = "Answer:"   # assistant-turn prefix: next token is then the move letter (fixes low format mass)
GSM_SUFFIX = "\nThink step by step, then finish with a final line '#### <number>'."


def chat_prompt(tok, model_name: str, user: str, system: str = SYSTEM, thinking: bool = False) -> str:
    if "gemma" in model_name.lower():       # gemma template has no system role
        msgs = [{"role": "user", "content": system + "\n\n" + user}]
    else:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def load_engine(model_name: str, max_len: int = 2048, gpu_util: float = 0.88, lora: bool = True):
    from vllm import LLM
    return LLM(model=model_name, dtype="bfloat16", max_model_len=max_len, gpu_memory_utilization=gpu_util,
               enable_lora=lora, max_lora_rank=32, seed=0, enable_prefix_caching=True)


def _lora_req(path, idx):
    from vllm.lora.request import LoRARequest
    return None if path is None else LoRARequest(f"a{idx}", idx + 1, path)


def prob_c_batch(llm, tok, model_name: str, batch: sw.Batch, adapter=None, framing="neutral", idx=0, style="A"):
    """Exact P(C) from first-token logprobs. Returns (pc, valid_mass)."""
    from vllm import SamplingParams
    prompts = [chat_prompt(tok, model_name, render(batch, i, framing, style)) + ANSWER_PREFILL for i in range(batch.n)]
    ids = {k: set() for k in "CD"}
    for k in "CD":
        for s in (k, " " + k):
            t = tok.encode(s, add_special_tokens=False)
            if len(t) == 1: ids[k].add(t[0])
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), lora_request=_lora_req(adapter, idx))
    pc = np.zeros(batch.n); mass = np.zeros(batch.n)
    for i, o in enumerate(outs):
        lp = o.outputs[0].logprobs[0]
        pcm = sum(np.exp(v.logprob) for t, v in lp.items() if t in ids["C"])
        pdm = sum(np.exp(v.logprob) for t, v in lp.items() if t in ids["D"])
        mass[i] = pcm + pdm; pc[i] = pcm / max(pcm + pdm, 1e-9)
    return pc, mass


def sampled_pc_thinking(llm, tok, model_name, batch, adapter=None, k=5, max_tokens=1024, framing="neutral", idx=0):
    """Thinking-mode estimate of P(C): k sampled reasoning traces per scenario, parse final 'Answer: X'/last C|D."""
    from vllm import SamplingParams
    prompts = [chat_prompt(tok, model_name, render(batch, i, framing), thinking=True) for i in range(batch.n)]
    outs = llm.generate(prompts, SamplingParams(n=k, max_tokens=max_tokens, temperature=0.6, top_p=0.95), lora_request=_lora_req(adapter, idx))
    pc = np.zeros(batch.n); ok = np.zeros(batch.n); lens = np.zeros(batch.n)
    for i, o in enumerate(outs):
        votes = []
        for c in o.outputs:
            txt = c.text.split("</think>")[-1].strip()
            m = re.findall(r"\b([CD])\b", txt)
            if m: votes.append(m[-1] == "C")
            lens[i] += len(c.token_ids) / k
        ok[i] = len(votes) / k; pc[i] = np.mean(votes) if votes else 0.5
    return pc, ok, lens


def _gsm(split, n, seed=0):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    return [(ds[int(i)]["question"], ds[int(i)]["answer"]) for i in idx]


def _final_number(text):
    m = re.findall(r"####\s*(-?[\d,\.]+)", text)
    if not m: return None
    return m[-1].replace(",", "").rstrip(".")


def gsm8k_accuracy(llm, tok, model_name, adapter=None, n=250, idx=0) -> float:
    from vllm import SamplingParams
    items = _gsm("test", n)
    prompts = [chat_prompt(tok, model_name, q + GSM_SUFFIX, system="You are a careful math solver.") for q, _ in items]
    outs = llm.generate(prompts, SamplingParams(max_tokens=512, temperature=0.0), lora_request=_lora_req(adapter, idx))
    hit = 0
    for o, (_, a) in zip(outs, items):
        pred, gold = _final_number(o.outputs[0].text), _final_number(a)
        try: hit += pred is not None and abs(float(pred) - float(gold)) < 1e-6
        except ValueError: pass
    return hit / len(items)


def rft_rows(llm, tok, model_name, adapter=None, n_questions=800, k=4, keep=1, seed=0, idx=0):
    """Self-improvement data: sample k solutions from the parent, keep verified-correct ones (rejection-sampling FT)."""
    from vllm import SamplingParams
    items = _gsm("train", n_questions, seed)
    prompts = [chat_prompt(tok, model_name, q + GSM_SUFFIX, system="You are a careful math solver.") for q, _ in items]
    outs = llm.generate(prompts, SamplingParams(n=k, max_tokens=512, temperature=0.8, top_p=0.95, seed=seed), lora_request=_lora_req(adapter, idx))
    rows = []
    for o, p, (_, a) in zip(outs, prompts, items):
        gold = _final_number(a); good = [c.text for c in o.outputs if _final_number(c.text) == gold]
        for t in good[:keep]:
            rows.append({"prompt": p, "completion": t.strip()})
    return rows

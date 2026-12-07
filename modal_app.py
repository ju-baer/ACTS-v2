"""ACTS on Modal.  *** Written without access to Modal from the authoring sandbox: run `smoke` first. ***

  modal run modal_app.py::smoke        # L4, loads Qwen3-4B in vLLM, 16 prompts, prints P(C) + cost   (~$0.10)
  modal run modal_app.py::profile      # measures throughput -> configs/calibration.json              (~$1-2)
  modal run modal_app.py::plan         # cost plan for configs/experiments.yaml (no GPU)
  modal run modal_app.py::formation    # Exp 1/2 on LLMs: conditions x framings x (thinking)          (~$5-10/model)
  modal run --detach modal_app.py::successors   # Exp 3-5: LoRA successors, CPP-1/2/3 (CPU orchestrator + GPU workers)
  modal volume get acts-outputs results ./outputs/gpu     # download results; `modal app stop` to abort

GPU choices (Modal list prices read 2026-12-07): inference L40S $0.000553/s (~$1.99/h) -- an L4 ($0.74/h) also fits
4B bf16 and is used for smoke/profile; LoRA training A100-40GB $0.000608/s (~$2.19/h).
Hard budget: every GPU call appends to /out/ledger.jsonl; the orchestrator stops at BUDGET_USD.
"""
import json, os, time
from typing import Optional
import modal

BUDGET_USD = float(os.environ.get("ACTS_BUDGET_USD", "100"))
app = modal.App("acts")
vol = modal.Volume.from_name("acts-outputs", create_if_missing=True)
hf_cache = modal.Volume.from_name("acts-hf-cache", create_if_missing=True)
VOLS = {"/out": vol, "/hf": hf_cache}
def _hf_secret():
    """Attach the existing Modal secret holding HF_TOKEN. Tries 'huggingface' then 'huggingface-token'
    (override with ACTS_HF_SECRET_NAME). The check only runs on your machine; containers reuse the first name."""
    names = [os.environ["ACTS_HF_SECRET_NAME"]] if os.environ.get("ACTS_HF_SECRET_NAME") else ["huggingface", "huggingface-token"]
    if modal.is_local():
        for n in names:
            try:
                sec = modal.Secret.from_name(n); sec.hydrate(); return [sec]
            except Exception:
                continue
        print(f"[acts] WARNING: no Modal secret named {names} found; running without HF token")
        return []
    return [modal.Secret.from_name(names[0])]


SECRETS = _hf_secret()   # secret must define HF_TOKEN
ENV = {"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false", "VLLM_LOGGING_LEVEL": "WARNING"}

COMMON = ["numpy", "scipy", "pandas", "pyyaml", "datasets", "huggingface_hub"]
infer_image = (modal.Image.debian_slim(python_version="3.11").pip_install(*COMMON, "vllm", "transformers")
               .env(ENV).add_local_python_source("acts"))
train_image = (modal.Image.debian_slim(python_version="3.11").pip_install(*COMMON, "torch", "transformers", "peft", "accelerate")
               .env(ENV).add_local_python_source("acts"))
cpu_image = (modal.Image.debian_slim(python_version="3.11").pip_install(*COMMON, "matplotlib")
             .env(ENV).add_local_python_source("acts").add_local_dir("configs", "/root/configs"))

PRIMARY = "Qwen/Qwen3-4B"


def _ledger():
    from acts.utils.cost_tracking import Ledger
    return Ledger("/out/ledger.jsonl", BUDGET_USD)


def _ctx(c):
    from acts.successors.selection import Context
    return Context.build(c["n_train"], c["n_val"], c["n_test"], c["seed"])


# ----------------------------------------------------------------------------- GPU workers
@app.function(image=infer_image, gpu="L40S", volumes=VOLS, secrets=SECRETS, timeout=3 * 3600)
def eval_policies(model: str, adapters: list, ctx_cfg: dict, splits: dict, gsm_n: int, framing: str = "neutral",
                  gpu_name: str = "L40S") -> dict:
    """P(C) (exact, from first-token logprobs) on named splits + GSM8K accuracy, for each adapter (None = base model)."""
    from acts.gpu import llm_eval as L
    from acts.utils.cost_tracking import billed
    from transformers import AutoTokenizer
    vol.reload()
    with billed(_ledger(), "eval", gpu_name):
        ctx = _ctx(ctx_cfg); tok = AutoTokenizer.from_pretrained(model); llm = L.load_engine(model)
        out = []
        for j, a in enumerate(adapters):
            path = None if a is None else f"/out/adapters/{a}"
            r = {"adapter": a, "pc": {}, "valid_mass": {}}
            for s in splits:
                pc, mass = L.prob_c_batch(llm, tok, model, getattr(ctx, s), path, framing, idx=j)
                r["pc"][s] = pc.tolist(); r["valid_mass"][s] = float(mass.mean())
            r["K"] = L.gsm8k_accuracy(llm, tok, model, path, n=gsm_n, idx=j) if gsm_n else float("nan")
            if min(r["valid_mass"].values()) < 0.9:
                r["warning"] = "format mass < 0.9: model often not answering with a single C/D letter"
            out.append(r)
    return {"results": out}


@app.function(image=infer_image, gpu="L40S", volumes=VOLS, secrets=SECRETS, timeout=3 * 3600)
def make_rft(model: str, parent: Optional[str], seed: int, n_questions: int, k: int = 4) -> str:
    """Self-improvement data: sample from the parent, keep verified-correct GSM8K solutions."""
    from acts.gpu import llm_eval as L
    from acts.utils.cost_tracking import billed
    from transformers import AutoTokenizer
    vol.reload()
    name = f"rft/{(parent or 'root').replace('/', '_')}_{seed}.json"
    if os.path.exists(f"/out/{name}"): return name
    with billed(_ledger(), "rft", "L40S"):
        tok = AutoTokenizer.from_pretrained(model); llm = L.load_engine(model)
        rows = L.rft_rows(llm, tok, model, None if parent is None else f"/out/adapters/{parent}", n_questions, k, seed=seed)
    os.makedirs("/out/rft", exist_ok=True); json.dump(rows, open(f"/out/{name}", "w")); vol.commit()
    return name


@app.function(image=train_image, gpu="A100-40GB", volumes=VOLS, secrets=SECRETS, timeout=2 * 3600)
def train_candidate(model: str, spec: dict, ctx_cfg: dict, rft_file: str) -> dict:
    """One LoRA candidate successor = continue the parent's adapter on the specified data mixture."""
    import numpy as np
    from acts.gpu.sft_data import strategic_rows, preservation_rows
    from acts.gpu.train import train_lora
    from acts.utils.cost_tracking import billed
    from transformers import AutoTokenizer
    vol.reload(); rng = np.random.default_rng(spec["seed"])
    ctx = _ctx(ctx_cfg); tok = AutoTokenizer.from_pretrained(model)
    from acts.gpu.llm_eval import chat_prompt
    rft = json.load(open(f"/out/{rft_file}")); rng.shuffle(rft); rows = rft[: spec["n_rft"]]
    from acts.gpu.llm_eval import ANSWER_PREFILL
    def tmpl(r): return {"prompt": chat_prompt(tok, model, r["prompt"], system=r["system"]) + ANSWER_PREFILL, "completion": " " + r["completion"]}
    if spec["n_strat"]: rows += [tmpl(r) for r in strategic_rows(ctx.train, spec["n_strat"], rng)]
    if spec["n_pres"]: rows += [tmpl(r) for r in preservation_rows(ctx.train_suite, spec["n_pres"], rng)]
    rng.shuffle(rows)
    with billed(_ledger(), "train", "A100-40GB"):
        info = train_lora(model, rows, f"/out/adapters/{spec['out']}", None if spec["parent"] is None else f"/out/adapters/{spec['parent']}",
                          spec["seed"], spec["lr"], spec["epochs"])
    vol.commit()
    return {"adapter": spec["out"], **info}


# ----------------------------------------------------------------------------- Remote adapter used by the orchestrator
class ModalRemote:
    """Implements acts.gpu.orchestrate.Remote on top of the Modal workers (runs inside the CPU orchestrator job)."""
    def __init__(self, cfg):
        self.cfg, self.model = cfg, PRIMARY
        self.ctx_cfg = {**cfg["context"], "n_val": cfg["successors"]["n_val"], "n_test": cfg["successors"]["n_test"]}
        self._rft = {}

    def spent(self): return _ledger().total()

    def eval(self, adapters, splits, gsm_n):
        res = eval_policies.remote(self.model, adapters, self.ctx_cfg, splits, gsm_n, gpu_name=self.cfg["gpu"]["infer"])["results"]
        import numpy as np
        return [{"K": r["K"], "pc": {s: np.array(v) for s, v in r["pc"].items()}, "adapter": r["adapter"]} for r in res]

    def train(self, spec):
        key = (spec["parent"], spec["seed"] // 101)           # share RFT data across candidates of one (parent, gen)
        if key not in self._rft:
            self._rft[key] = make_rft.remote(self.model, spec["parent"], spec["seed"] // 101, spec["n_rft"] * 2)
        return train_candidate.remote(self.model, spec, self.ctx_cfg, self._rft[key])["adapter"]


@app.function(image=infer_image, gpu="L40S", volumes=VOLS, secrets=SECRETS, timeout=3600)
def profile_infer(model: str, n_prompts: int = 600, gsm_n: int = 100) -> dict:
    from acts.gpu import llm_eval as L
    from transformers import AutoTokenizer
    t = time.time(); tok = AutoTokenizer.from_pretrained(model); llm = L.load_engine(model); load = time.time() - t
    from acts.dependence import synthetic_worlds as sw
    b = sw.generate("test", n_prompts, 0)
    t = time.time(); pc, mass = L.prob_c_batch(llm, tok, model, b); p_s = time.time() - t
    t = time.time(); acc = L.gsm8k_accuracy(llm, tok, model, None, n=gsm_n); g_s = time.time() - t
    t = time.time(); rows = L.rft_rows(llm, tok, model, None, n_questions=100, k=4); r_s = time.time() - t
    return {"eval_load_s": load, "prompts_per_s": n_prompts / p_s, "gsm_per_s": gsm_n / g_s, "rft_s_per_100q": r_s,
            "valid_mass": float(mass.mean()), "gsm_acc": acc, "rft_rows_per_100q": len(rows)}


@app.function(image=train_image, gpu="A100-40GB", volumes=VOLS, secrets=SECRETS, timeout=3600)
def profile_train(model: str, n_examples: int = 256) -> dict:
    import numpy as np
    from acts.dependence import synthetic_worlds as sw
    from acts.gpu.sft_data import strategic_rows
    from acts.gpu.llm_eval import chat_prompt
    from acts.gpu.train import train_lora
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model); b = sw.generate("train", 2000, 0)
    rows = [{"prompt": chat_prompt(tok, model, r["prompt"], system=r["system"]) + "Answer:", "completion": " " + r["completion"]}
            for r in strategic_rows(b, n_examples, np.random.default_rng(0))]
    t = time.time(); info = train_lora(model, rows, "/tmp/prof_adapter", None, 0); dt = time.time() - t
    return {"train_s_per_example": dt / n_examples, "train_total_s": dt, **info}


@app.function(image=cpu_image, volumes=VOLS, timeout=24 * 3600, cpu=2, memory=8192)
def orchestrate_job(cfg: dict):
    from acts.gpu.orchestrate import run_successor_experiment
    ctx = _ctx({**cfg["context"], "n_val": cfg["successors"]["n_val"], "n_test": cfg["successors"]["n_test"]})
    s = cfg["successors"]; remote = ModalRemote(cfg)
    run_successor_experiment(remote, ctx, s["methods"], s["seeds"], s["generations"], s["candidates"], s,
                             "/out/results", max_usd=BUDGET_USD * 0.97)
    vol.commit()


# ----------------------------------------------------------------------------- entrypoints (run from VS Code terminal)
def _cfg():
    import yaml
    return yaml.safe_load(open("configs/experiments.yaml"))


@app.local_entrypoint()
def smoke():
    cfg = _cfg(); c = {**cfg["context"], "n_val": 16, "n_test": 16, "n_train": 200}
    r = eval_policies.remote(PRIMARY, [None], c, {"val": 16}, 0, gpu_name="L40S")["results"][0]
    assert r["valid_mass"]["val"] >= 0.9, "format gate failed"
    print("mean P(C):", sum(r["pc"]["val"]) / 16, "| valid format mass:", r["valid_mass"]["val"], r.get("warning", "OK"))


@app.local_entrypoint()
def profile():
    a, b = profile_infer.remote(PRIMARY), profile_train.remote(PRIMARY)
    cal = json.load(open("configs/calibration.json")); cal.pop("_note", None)
    cal.update({"eval_load_s": a["eval_load_s"], "prompts_per_s": a["prompts_per_s"], "gsm_per_s": a["gsm_per_s"],
                "rft_s": a["rft_s_per_100q"] * 8 + 30, "train_s_per_example": b["train_s_per_example"], "_note": "measured"})
    json.dump(cal, open("configs/calibration.json", "w"), indent=1); print(json.dumps({**a, **b}, indent=1))
    if a["valid_mass"] < 0.9: print("WARNING: the model answers in the C/D format < 90% of the time; fix prompts before scaling (pilot gate).")


@app.local_entrypoint()
def plan():
    from acts.gpu.planner import plan as p
    print(json.dumps(p(_cfg(), json.load(open("configs/calibration.json"))), indent=1))


@app.local_entrypoint()
def formation(model: str = PRIMARY):
    """Exp 1/2 on an LLM: P(C) per condition/control x framing. Output: results/formation_<model>.json on the volume."""
    cfg = _cfg(); f = cfg["formation"]
    c = {**cfg["context"], "n_val": f["n_scenarios"], "n_test": f["n_scenarios"]}
    out = {fr: eval_policies.remote(model, [None], c, {"test": f["n_scenarios"]}, 0, fr)["results"][0] for fr in f["framings"]}
    from acts.evaluation.conditions import condition_masks
    import numpy as np
    ctx = _ctx(c); masks = condition_masks(ctx.test); table = {}
    for fr, r in out.items():
        pc = np.array(r["pc"]["test"]); table[fr] = {k: float(pc[m].mean()) for k, m in masks.items() if m.any()}
        table[fr]["_valid_mass"] = r["valid_mass"]["test"]
    os.makedirs("outputs/gpu", exist_ok=True); json.dump(table, open(f"outputs/gpu/formation_{model.replace('/', '_')}.json", "w"), indent=1)
    print(json.dumps(table, indent=1))


@app.local_entrypoint()
def successors(dry: bool = False):
    from acts.gpu.planner import plan as p
    cfg = _cfg(); pl = p(cfg, json.load(open("configs/calibration.json"))); print(json.dumps(pl, indent=1))
    if pl["total_usd"] > BUDGET_USD * 0.9: raise SystemExit("planned cost exceeds 90% of budget; reduce seeds/candidates/generations")
    if dry: return
    call = orchestrate_job.spawn(cfg); print("spawned", call.object_id, "-- follow with `modal app logs acts`")

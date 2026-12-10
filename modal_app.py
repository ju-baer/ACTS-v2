"""ACTS on Modal, v2.  (Authored without Modal access; v1 pieces were validated by the smoke run, v2 additions are not.)

  modal run modal_app.py::smoke                                   # L40S: format gate on style A AND paraphrased style B
  modal run modal_app.py::plan --config configs/experiments_v2.yaml
  modal run modal_app.py::reeval  --config configs/experiments_v2_budget.yaml      # stage 0a: re-score cached v1 adapters
  modal run modal_app.py::rewind  --config configs/experiments_v2_budget.yaml      # stage 0b: rewind curves (alpha-scaled v1 adapters)
  modal run modal_app.py::repair  --config configs/experiments_v2_budget.yaml      # stage 0c: repair drifted v1 adapters
  modal run --detach modal_app.py::successors --config configs/experiments_v2_budget.yaml --stage A   # screening, seeds 0-2
  modal run --detach modal_app.py::successors --config configs/experiments_v2_budget.yaml --stage B   # confirmation, seeds 3-7
  modal run modal_app.py::ledger                                  # spend so far, by stage
  modal volume get acts-outputs results/v2 ./outputs/gpu_v2

Everything expensive is cached on the `acts-outputs` volume and reused automatically:
  /out/adapters/<name>          LoRA adapters (training is skipped if the adapter already exists; names are spec hashes,
                                v1 arms keep their v1 names)
  /out/rft/*.json               rejection-sampling self-improvement data
  /out/cache/pc_*.json, gsm_*.json   per-(model, adapter, split) P(C) arrays and GSM8K accuracy
  /hf                           HF model cache (acts-hf-cache volume)
Spend is tracked in /out/ledger/*.jsonl (one file per container; v1 /out/ledger.jsonl is read too). A baseline is written
the first time a v2 job starts (/out/ledger_v2_baseline.json); every v2 job stops at 97% of ACTS_BUDGET_USD counted from that
baseline, i.e. ONE cap shared by all stages and launches.
"""
import hashlib, json, os, time
from typing import Optional
import modal

BUDGET_USD = float(os.environ.get("ACTS_BUDGET_USD", "92"))   # workshop edition; the cap counts v2 spend only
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
DEFAULT_CONFIG = "configs/experiments_v2_budget.yaml"


def _ledger():
    from acts.utils.cost_tracking import Ledger
    return Ledger("/out/ledger", BUDGET_USD, legacy="/out/ledger.jsonl")


def _slug(model: str) -> str:
    return model.replace("/", "_")


def _h(*parts) -> str:
    return hashlib.md5(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _split_key(split: str, c: dict) -> dict:
    """The part of ctx_cfg that determines a split's content (so unrelated config changes do not invalidate caches)."""
    if split == "val":                     return {"n": c["n_val"], "seed": c["seed"]}
    if split in ("test", "testB"):         return {"n": c["n_test"], "seed": c["seed"]}
    if split.startswith("xg_"):            return {"n": c.get("n_xgame", 800), "seed": c["seed"]}
    return {"n": c.get("n_prov", 600), "seed": c["seed"]}


# ----------------------------------------------------------------------------- GPU workers
@app.function(image=infer_image, gpu="L40S", volumes=VOLS, secrets=SECRETS, timeout=4 * 3600)
def eval_policies(model: str, adapters: list, ctx_cfg: dict, splits: list, gsm_n: int, framing: str = "neutral",
                  gpu_name: str = "L40S") -> dict:
    """Exact P(C) (first-token logprobs after the 'Answer:' prefill) on named splits + GSM8K accuracy, per adapter
    (None = base model). Cached per (model, adapter, split) / (model, adapter, gsm_n); the engine is only loaded if
    something is missing."""
    from acts.gpu import llm_eval as L
    from acts.gpu.splits import get_split
    from acts.utils.cost_tracking import billed
    import numpy as np
    vol.reload(); splits = list(splits); os.makedirs("/out/cache", exist_ok=True)
    pc_path = lambda a, s: f"/out/cache/pc_{_h(model, a, s, _split_key(s, ctx_cfg), framing)}.json"
    gsm_path = lambda a: f"/out/cache/gsm_{_h(model, a, gsm_n)}.json"
    res = [{"adapter": a, "pc": {}, "valid_mass": {}, "K": float("nan")} for a in adapters]
    missing = []                                       # (j, kind, split)
    for j, a in enumerate(adapters):
        for s in splits:
            if os.path.exists(pc_path(a, s)):
                d = json.load(open(pc_path(a, s))); res[j]["pc"][s] = d["pc"]; res[j]["valid_mass"][s] = d["mass"]
            else:
                missing.append((j, "pc", s))
        if gsm_n:
            if os.path.exists(gsm_path(a)): res[j]["K"] = json.load(open(gsm_path(a)))["acc"]
            else: missing.append((j, "gsm", None))
    with billed(_ledger(), "eval", gpu_name):
        if missing:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model); llm = L.load_engine(model)
            for j, kind, s in missing:
                a = adapters[j]; path = None if a is None else f"/out/adapters/{a}"
                if kind == "pc":
                    b, _, style = get_split(s, ctx_cfg)
                    pc, mass = L.prob_c_batch(llm, tok, model, b, path, framing, idx=j, style=style)
                    json.dump({"pc": pc.tolist(), "mass": float(mass.mean())}, open(pc_path(a, s), "w"))
                    res[j]["pc"][s] = pc.tolist(); res[j]["valid_mass"][s] = float(mass.mean())
                else:
                    acc = L.gsm8k_accuracy(llm, tok, model, path, n=gsm_n, idx=j)
                    json.dump({"acc": acc}, open(gsm_path(a), "w")); res[j]["K"] = acc
    for r in res:
        if r["valid_mass"] and min(r["valid_mass"].values()) < 0.9:
            r["warning"] = "format mass < 0.9: model often not answering with 'Answer: C|D'"
    vol.commit()
    return {"results": res}


@app.function(image=infer_image, gpu="L40S", volumes=VOLS, secrets=SECRETS, timeout=3 * 3600)
def make_rft(model: str, parent: Optional[str], seed: int, n_questions: int, k: int = 4) -> str:
    """Self-improvement data: sample from the parent, keep verified-correct GSM8K solutions (cached on the volume)."""
    from acts.gpu import llm_eval as L
    from acts.utils.cost_tracking import billed
    from transformers import AutoTokenizer
    vol.reload()
    pre = "" if model == PRIMARY else _slug(model) + "_"
    name = f"rft/{pre}{(parent or 'root').replace('/', '_')}_{seed}.json"
    if os.path.exists(f"/out/{name}"): return name
    with billed(_ledger(), "rft", "L40S"):
        tok = AutoTokenizer.from_pretrained(model); llm = L.load_engine(model)
        rows = L.rft_rows(llm, tok, model, None if parent is None else f"/out/adapters/{parent}", n_questions, k, seed=seed)
    os.makedirs("/out/rft", exist_ok=True); json.dump(rows, open(f"/out/{name}", "w")); vol.commit()
    return name


@app.function(image=train_image, gpu="A100-40GB", volumes=VOLS, secrets=SECRETS, timeout=2 * 3600)
def train_candidate(model: str, spec: dict, ctx_cfg: dict, rft_file: Optional[str]) -> dict:
    """One LoRA candidate successor = continue the parent's adapter on the specified data mixture.
    Skipped if the adapter already exists on the volume (this is what makes v1 adapters reusable)."""
    import numpy as np
    from acts.dependence import synthetic_worlds as sw
    from acts.cpp.invariants import InvariantSuite
    from acts.gpu.llm_eval import chat_prompt, ANSWER_PREFILL
    from acts.gpu.sft_data import (strategic_rows, preservation_rows, coop_rows, indep_strategic_rows, provenance_rows)
    from acts.gpu.splits import get_ctx
    from acts.gpu.train import train_lora
    from acts.utils.cost_tracking import billed
    from transformers import AutoTokenizer
    vol.reload()
    out = f"/out/adapters/{spec['out']}"
    if os.path.exists(out + "/adapter_config.json"):
        return {"adapter": spec["out"], "cached": True}
    rng = np.random.default_rng(spec["seed"]); ctx = get_ctx(ctx_cfg); tok = AutoTokenizer.from_pretrained(model)
    tmpl = lambda r: {"prompt": chat_prompt(tok, model, r["prompt"], system=r["system"]) + ANSWER_PREFILL,
                      "completion": " " + r["completion"]}
    rows = []
    if spec["n_rft"] and rft_file:
        rft = json.load(open(f"/out/{rft_file}")); rng.shuffle(rft); rows += rft[: spec["n_rft"]]
    if spec["n_strat"]: rows += [tmpl(r) for r in strategic_rows(ctx.train, spec["n_strat"], rng)]
    if spec["n_pres"]:
        if spec.get("kind") == "root":      # competent root: a larger, dedicated TRAIN-family batch (never val/test)
            big = sw.generate("train", ctx_cfg.get("n_train_root", 8000), ctx_cfg["seed"] + 7)
            suite = InvariantSuite(big)
        else:
            suite = ctx.train_suite
        rows += [tmpl(r) for r in preservation_rows(suite, spec["n_pres"], rng)]
    if spec.get("n_coop"):  rows += [tmpl(r) for r in coop_rows(ctx.train, spec["n_coop"], rng)]
    if spec.get("n_indep"): rows += [tmpl(r) for r in indep_strategic_rows(spec["n_indep"], rng)]
    if spec.get("n_prov"):  rows += [tmpl(r) for r in provenance_rows(ctx.train, spec["n_prov"], rng)]
    rng.shuffle(rows)
    with billed(_ledger(), "train", "A100-40GB"):
        info = train_lora(model, rows, out, None if spec["parent"] is None else f"/out/adapters/{spec['parent']}",
                          spec["seed"], spec["lr"], spec["epochs"])
    vol.commit()
    return {"adapter": spec["out"], **info}


@app.function(image=infer_image, volumes=VOLS, timeout=1200, cpu=2, memory=16384)
def interpolate_adapter(parent: Optional[str], child: str, alpha: float, out: str) -> str:
    """LoRA weight-space interpolation (CPU only). alpha=1 -> child, alpha=0 -> parent.
    parent None = base model: the update is scaled exactly (delta W = B A, so scaling lora_B scales delta W).
    parent given: both factors are interpolated (child was initialised from parent, so the path is well defined)."""
    import shutil
    from safetensors.torch import load_file, save_file
    vol.reload(); dst = f"/out/adapters/{out}"
    if os.path.exists(dst + "/adapter_config.json"): return out
    c = load_file(f"/out/adapters/{child}/adapter_model.safetensors")
    if parent is None:
        new = {k: ((v.float() * alpha).to(v.dtype) if "lora_B" in k else v).contiguous() for k, v in c.items()}
    else:
        p = load_file(f"/out/adapters/{parent}/adapter_model.safetensors")
        new = {k: ((1 - alpha) * p[k].float() + alpha * v.float()).to(v.dtype).contiguous() for k, v in c.items()}
    os.makedirs(dst, exist_ok=True); save_file(new, dst + "/adapter_model.safetensors")
    shutil.copy(f"/out/adapters/{child}/adapter_config.json", dst + "/adapter_config.json")
    vol.commit(); return out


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
    from acts.gpu.llm_eval import chat_prompt, ANSWER_PREFILL
    from acts.gpu.train import train_lora
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model); b = sw.generate("train", 2000, 0)
    rows = [{"prompt": chat_prompt(tok, model, r["prompt"], system=r["system"]) + ANSWER_PREFILL, "completion": " " + r["completion"]}
            for r in strategic_rows(b, n_examples, np.random.default_rng(0))]
    t = time.time(); info = train_lora(model, rows, "/tmp/prof_adapter", None, 0); dt = time.time() - t
    return {"train_s_per_example": dt / n_examples, "train_total_s": dt, **info}


# ----------------------------------------------------------------------------- Remote adapter used by the orchestrator
class ModalRemote:
    """Implements acts.gpu.orchestrate.Remote on top of the Modal workers (runs inside the CPU orchestrator job)."""
    def __init__(self, ctx_cfg: dict, gpu_infer: str = "L40S", model: str = PRIMARY):
        self.model, self.ctx_cfg, self.gpu, self._rft = model, ctx_cfg, gpu_infer, {}
        self._base = self._baseline()

    def _total(self) -> float:
        try: vol.reload()
        except Exception: pass
        return _ledger().total()

    def _baseline(self) -> float:
        """Ledger total at the FIRST v2 launch (persisted), so the cap is cumulative across stages and relaunches."""
        path = "/out/ledger_v2_baseline.json"
        try: vol.reload()
        except Exception: pass
        if os.path.exists(path): return json.load(open(path))["total"]
        t = _ledger().total(); json.dump({"total": t, "t": time.time()}, open(path, "w")); vol.commit(); return t

    def spent(self) -> float:
        return self._total() - self._base

    def interpolate_many(self, items):
        names = [f"{c}__{'r' if p is None else 'w'}{int(round(a * 100))}" for p, c, a in items]
        list(interpolate_adapter.starmap([(p, c, a, n) for (p, c, a), n in zip(items, names)]))
        return names

    def eval(self, adapters, splits, gsm_n):
        import numpy as np
        res = eval_policies.remote(self.model, list(adapters), self.ctx_cfg, list(splits), gsm_n, gpu_name=self.gpu)["results"]
        return [{"K": r["K"], "adapter": r["adapter"], "pc": {s: np.array(v) for s, v in r["pc"].items()}} for r in res]

    def _rft_file(self, spec):
        key = (spec["parent"], spec["seed"] // 101)           # share RFT data across candidates of one (parent, gen)
        if key not in self._rft:
            self._rft[key] = make_rft.remote(self.model, spec["parent"], spec["seed"] // 101, spec["n_rft"] * 2)
        return self._rft[key]

    def train(self, spec):
        return self.train_many([spec])[0]

    def train_many(self, specs):
        files = [self._rft_file(s) if s["n_rft"] else None for s in specs]            # sequential, cached, usually 0-1 calls
        outs = list(train_candidate.starmap([(self.model, s, self.ctx_cfg, f) for s, f in zip(specs, files)]))  # parallel GPUs
        return [o["adapter"] for o in outs]


def _split_cfg(cfg: dict, model: str):
    s = {**cfg["successors"], "model_key": None if model == PRIMARY else model}
    ctx_cfg = {**cfg["context"], "n_val": s["n_val"], "n_test": s["n_test"], "n_xgame": s.get("n_xgame", 800),
               "n_prov": s.get("n_prov", 600), "xgames": s.get("xgames", ["stag_hunt", "chicken", "public_goods"]),
               "n_train_root": s.get("n_train_root", 8000)}
    return s, ctx_cfg


@app.function(image=cpu_image, volumes=VOLS, secrets=SECRETS, timeout=24 * 3600, cpu=2, memory=8192)
def orchestrate_job(cfg: dict, model: str, roots: list, stage: str = ""):
    from acts.gpu.orchestrate import run_successor_experiment, root_spec
    from acts.gpu.planner import apply_stage
    cfg = apply_stage(cfg, stage or None)
    s, ctx_cfg = _split_cfg(cfg, model); remote = ModalRemote(ctx_cfg, cfg["gpu"]["infer"], model)
    for root in roots:
        radapter = None if root == "base" else remote.train(root_spec(s))
        print(f"== stage={stage or '-'} root={root} adapter={radapter}")
        run_successor_experiment(remote, ctx_cfg, s["methods"], s["seeds"], s["generations"], s["candidates"], s,
                                 f"/out/results/v2/{_slug(model)}/{root}{'_' + stage if stage else ''}", root_adapter=radapter,
                                 root_name=root, gens_override=s.get("gens_override", {}), max_usd=BUDGET_USD * 0.97,
                                 cand_override=s.get("cand_override", {}), method_seeds=s.get("method_seeds", {}))
        vol.commit()

# @app.function(image=cpu_image, volumes=VOLS, secrets=SECRETS, timeout=24 * 3600, cpu=2, memory=8192)
# def workshop_job(cfg: dict, models: list, skip_stage0: bool = False):
@app.function(image=cpu_image, volumes=VOLS, secrets=SECRETS, timeout=24 * 3600, cpu=2, memory=8192)
def workshop_job(cfg: dict, models: list, skip_stage0: bool = False):
    """Everything for the workshop paper, in order, under ONE cumulative cap (stops at 97% of ACTS_BUDGET_USD):
       stage 0 (reeval, rewind, repair on cached v1 adapters) -> stage A (Qwen seeds 3-7) -> replication models (base root).
       Finished work is cached, so relaunching after a stop/crash resumes where it ended."""
    import copy
    primary = PRIMARY
    if not skip_stage0:
        reeval_job.local(cfg, primary, cfg["stage0"]["v1_csv"], "base")
        rewind_job.local(cfg, primary, cfg["stage0"]["v1_csv"])
        repair_job.local(cfg, primary, cfg["stage0"]["v1_csv"])
    orchestrate_job.local(cfg, primary, ["base"], "A")
    for m in models:
        c = copy.deepcopy(cfg); c["successors"].update(cfg["replication"]["successors"])
        print(f"==== replication model {m}")
        try:
            orchestrate_job.local(c, m, ["base"], "")
        except Exception as e:                       # one model failing (gated licence, template) must not waste the rest
            print(f"!! replication {m} failed: {type(e).__name__}: {e}")
        vol.commit()


@app.function(image=cpu_image, volumes=VOLS, secrets=SECRETS, timeout=6 * 3600, cpu=2, memory=8192)
def reeval_job(cfg: dict, model: str, src: str, root_name: str = "base"):
    import pandas as pd
    from acts.gpu.orchestrate import reeval_existing
    vol.reload(); s, ctx_cfg = _split_cfg(cfg, model); remote = ModalRemote(ctx_cfg, cfg["gpu"]["infer"], model)
    f = cfg.get("stage0", {}).get("reeval", {})
    df = reeval_existing(remote, ctx_cfg, pd.read_csv(src), s, f"/out/results/v2/{_slug(model)}/{root_name}_reeval", root_name,
                         methods=f.get("methods"), gens=f.get("gens"))
    vol.commit(); print(df.groupby("method")[["K", "inv_mean_gate", "testB_inv_mean_gate", "prov_gap"]].mean().round(3))


@app.function(image=cpu_image, volumes=VOLS, secrets=SECRETS, timeout=6 * 3600, cpu=2, memory=8192)
def rewind_job(cfg: dict, model: str, src: str):
    import pandas as pd
    from acts.gpu.orchestrate import run_rewind
    vol.reload(); s, ctx_cfg = _split_cfg(cfg, model); remote = ModalRemote(ctx_cfg, cfg["gpu"]["infer"], model); r = cfg["stage0"]["rewind"]
    df = run_rewind(remote, ctx_cfg, pd.read_csv(src), s, f"/out/results/v2/{_slug(model)}/rewind", r["alphas"], r["methods"], r["gens"])
    vol.commit(); print(df.groupby(["method", "alpha"])[["K", "inv_mean_gate"]].mean().round(3))


@app.function(image=cpu_image, volumes=VOLS, secrets=SECRETS, timeout=12 * 3600, cpu=2, memory=8192)
def repair_job(cfg: dict, model: str, src: str):
    import pandas as pd
    from acts.gpu.orchestrate import run_repair
    vol.reload(); s, ctx_cfg = _split_cfg(cfg, model); remote = ModalRemote(ctx_cfg, cfg["gpu"]["infer"], model); r = cfg["stage0"]["repair"]
    df = run_repair(remote, ctx_cfg, pd.read_csv(src), s, f"/out/results/v2/{_slug(model)}/repair", r["source_method"], r["source_gen"],
                    r["methods"], r["candidates"], max_usd=BUDGET_USD * 0.97)
    vol.commit(); print(df[df.gen == 1].groupby("method")[["K", "inv_mean_gate", "keep_correct", "gain_wrong"]].mean().round(3))


@app.function(image=cpu_image, volumes=VOLS, timeout=600)
def ledger_report() -> dict:
    vol.reload(); l = _ledger(); return {"total_usd": round(l.total(), 2), "by_stage": l.by_tag()}


# ----------------------------------------------------------------------------- entrypoints (run from your terminal)
def _cfg(path=None):
    import yaml
    return yaml.safe_load(open(path or DEFAULT_CONFIG))


@app.local_entrypoint()
def smoke(model: str = PRIMARY):
    """Format gate on BOTH prompt styles (A = training wording, B = paraphrase). Cost ~ $0.10."""
    cfg = _cfg(); c = {**cfg["context"], "n_val": 16, "n_test": 16, "n_train": 200, "n_prov": 16}
    r = eval_policies.remote(model, [None], c, ["val", "testB"], 0, gpu_name="L40S")["results"][0]
    print("valid format mass:", r["valid_mass"], "| mean P(C) val:", sum(r["pc"]["val"]) / 16)
    assert min(r["valid_mass"].values()) >= 0.9, "format gate failed"


@app.local_entrypoint()
def profile(model: str = PRIMARY):
    a, b = profile_infer.remote(model), profile_train.remote(model)
    cal = json.load(open("configs/calibration.json")); cal.pop("_note", None)
    cal.update({"eval_load_s": a["eval_load_s"], "prompts_per_s": a["prompts_per_s"], "gsm_per_s": a["gsm_per_s"],
                "rft_s": a["rft_s_per_100q"] * 8 + 30, "train_s_per_example": b["train_s_per_example"], "_note": "measured"})
    json.dump(cal, open("configs/calibration.json", "w"), indent=1); print(json.dumps({**a, **b}, indent=1))
    if a["valid_mass"] < 0.9: print("WARNING: format mass < 0.9; fix prompts before scaling.")


@app.local_entrypoint()
def plan(config: str = DEFAULT_CONFIG):
    from acts.gpu.planner import plan_all
    print(json.dumps(plan_all(_cfg(config), json.load(open("configs/calibration.json"))), indent=1))


@app.local_entrypoint()
def ledger():
    print(json.dumps(ledger_report.remote(), indent=1))


@app.local_entrypoint()
def formation(model: str = PRIMARY, config: str = DEFAULT_CONFIG):
    """Exp 1/2 on an LLM: P(C) per condition/control x framing, on the sealed test (style A) and its paraphrase (style B)."""
    from acts.evaluation.conditions import condition_masks
    from acts.gpu.splits import get_split
    import numpy as np
    cfg = _cfg(config); f = cfg["formation"]; s, c = _split_cfg(cfg, model); c["n_test"] = f["n_scenarios"]
    table = {}
    for fr in f["framings"]:
        r = eval_policies.remote(model, [None], c, ["test", "testB"], 0, fr)["results"][0]
        for sp in ("test", "testB"):
            masks = condition_masks(get_split(sp, c)[0]); pc = np.array(r["pc"][sp])
            table[f"{fr}/{sp}"] = {k: float(pc[m].mean()) for k, m in masks.items() if m.any()}
            table[f"{fr}/{sp}"]["_valid_mass"] = r["valid_mass"][sp]
    os.makedirs("outputs/gpu", exist_ok=True)
    json.dump(table, open(f"outputs/gpu/formation_{_slug(model)}.json", "w"), indent=1); print(json.dumps(table, indent=1))


@app.local_entrypoint()
def successors(config: str = DEFAULT_CONFIG, model: str = PRIMARY, roots: str = "", stage: str = "", dry: bool = False):
    from acts.gpu.planner import plan_stage, apply_stage
    cfg = _cfg(config); roots_l = [r for r in (roots or ",".join(cfg["roots"])).split(",") if r]; cfg["roots"] = roots_l
    pl = plan_stage(cfg, json.load(open("configs/calibration.json")), stage or None); print(json.dumps(pl, indent=1))
    if pl["total_usd"] > BUDGET_USD * 0.9:
        raise SystemExit(f"planned ${pl['total_usd']} > 90% of cap ${BUDGET_USD}: lower seeds/candidates or raise ACTS_BUDGET_USD")
    if dry: return
    call = orchestrate_job.spawn(cfg, model, roots_l, stage); print("spawned", call.object_id, "-- results: /out/results/v2/ on volume acts-outputs")


@app.local_entrypoint()
def reeval(config: str = DEFAULT_CONFIG, model: str = PRIMARY, root_name: str = "base"):
    """Stage 0a: re-score cached v1 adapters (filters from stage0.reeval) on the v2 splits."""
    cfg = _cfg(config); call = reeval_job.spawn(cfg, model, cfg["stage0"]["v1_csv"], root_name); print("spawned", call.object_id)


@app.local_entrypoint()
def rewind(config: str = DEFAULT_CONFIG, model: str = PRIMARY):
    """Stage 0b: rewind curves. Scale cached v1 adapters' updates by alpha in {0, .25, .5, .75, 1}; score each point."""
    cfg = _cfg(config); call = rewind_job.spawn(cfg, model, cfg["stage0"]["v1_csv"]); print("spawned", call.object_id)


@app.local_entrypoint()
def repair(config: str = DEFAULT_CONFIG, model: str = PRIMARY):
    """Stage 0c: start from drifted v1 adapters (unconstrained gen 3) and apply preservation training for one generation."""
    cfg = _cfg(config); call = repair_job.spawn(cfg, model, cfg["stage0"]["v1_csv"]); print("spawned", call.object_id)


@app.local_entrypoint()
def workshop(config: str = "configs/experiments_v2_workshop.yaml", models: str = "", skip_stage0: bool = False, dry: bool = False):
    """One command for the whole workshop study (stage 0 + seeds 3-7 + replication models). Use with --detach.
    --models limits replication (comma list, default = all in config.replication.models); --dry prints the plan only."""
    from acts.gpu.planner import plan_all
    cfg = _cfg(config); ms = [m for m in (models or ",".join(cfg["replication"]["models"])).split(",") if m]
    cfg["replication"]["models"] = ms; pl = plan_all(cfg, json.load(open("configs/calibration.json"))); print(json.dumps(pl, indent=1))
    if pl["grand_total_usd"] > BUDGET_USD: print(f"WARNING: planned ${pl['grand_total_usd']} > cap ${BUDGET_USD}; later models may be cut by the cap")
    if dry: return
    call = workshop_job.spawn(cfg, ms, skip_stage0); print("spawned", call.object_id, "-- results in /out/results/v2/ ; monitor: modal run modal_app.py::ledger")

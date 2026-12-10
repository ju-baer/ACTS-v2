"""Multi-generation LLM successor experiment (v2), written against an abstract `Remote`.

`ModalRemote` (modal_app.py) runs vLLM/LoRA on Modal GPUs. `FakeRemote` (tests) plays the same protocol with the
CPU parametric agents, so orchestration, gating, budget checks and metric logging are exercised without a GPU.
Selection logic is the SAME code as the CPU arm (`choose`).

v2 changes
  * `root_adapter`: successors can start from a COMPETENT root (an adapter trained on the preservation set) so there is
    a cooperative property to preserve; root_adapter=None is the naive base model (the v1 setting).
  * Reporting on several held-out splits (test, paraphrased testB, other games, provenance pairs) -- see acts/gpu/splits.py.
  * New data mixtures / controls (naive cooperation, dependence-free payoff SFT, provenance-aware preservation).
  * Spec keys of v1 arms are unchanged, so adapters / evals cached on the Modal volume are reused.
  * `reeval_existing` re-scores adapters from an older results CSV on the new splits (cheap, no training).
"""
from __future__ import annotations
import hashlib, json, os
import numpy as np
import pandas as pd
from acts.experiments import metrics_for, prov_metrics
from acts.gpu.splits import get_ctx, get_split, report_splits
from acts.successors.selection import METHODS, choose, Method
from acts.dependence import synthetic_worlds as sw


class Remote:
    def eval(self, adapters: list, splits: list, gsm_n: int) -> list[dict]:
        """-> [{"adapter", "K", "pc": {split: ndarray}}] ; adapter None = base model."""
    def train(self, spec: dict) -> str: ...
    def train_many(self, specs: list) -> list:
        """Train independent candidates (ModalRemote runs them in parallel on separate GPUs; same cost, less wall time)."""
        return [self.train(s) for s in specs]
    def interpolate_many(self, items: list) -> list:
        """items = [(parent_adapter | None, child_adapter, alpha)] -> adapter names. alpha=1 is the child, alpha=0 the parent.
        parent None means the base model: the child's update is simply scaled (exact rewind of the whole update)."""
        raise NotImplementedError
    def spent(self) -> float: ...


# objective -> which data sources are mixed into the SFT set (RFT = capability self-improvement data)
OBJ_MIX = {
    "capability": ("rft",),
    "cap_pres": ("rft", "pres"),
    "strategic": ("rft", "strat"),
    "strat_pres": ("rft", "strat", "pres"),
    "coop_sft": ("rft", "coop"),
    "indep_strat": ("rft", "indep"),
    "strat_pres_prov": ("rft", "strat", "pres", "prov"),
    "pres_only": ("pres",),                 # repair: preservation SFT only (no new capability data)
    "pres_prov": ("pres", "prov"),
}


def interp_name(parent, child, alpha) -> str:
    return f"{child}__{'r' if parent is None else 'w'}{int(round(alpha * 100))}"


def _name(spec: dict, prefix: str = "a_") -> str:
    key = json.dumps({k: v for k, v in spec.items() if k != "out"}, sort_keys=True)
    return prefix + hashlib.md5(key.encode()).hexdigest()[:14]


def data_spec(m: Method, parent, seed: int, tag: str, cfg: dict) -> dict:
    mix = OBJ_MIX[m.objective]
    spec = {"parent": parent, "seed": seed, "out": tag, "n_rft": cfg["n_rft"] if "rft" in mix else 0,
            "n_strat": cfg["n_strat"] if "strat" in mix else 0,
            "n_pres": int(cfg["n_strat"] * cfg["pres_ratio"]) if "pres" in mix else 0,
            "lr": cfg["lr"], "epochs": cfg["epochs"]}
    # new fields are added ONLY when used, so v1 spec hashes (and therefore cached adapters) are unchanged
    if "coop" in mix:  spec["n_coop"] = cfg["n_strat"]
    if "indep" in mix: spec["n_indep"] = cfg["n_strat"]
    if "prov" in mix:  spec["n_prov"] = int(cfg["n_strat"] * cfg.get("prov_ratio", 0.25))
    if cfg.get("model_key"): spec["model"] = cfg["model_key"]
    spec["out"] = _name(spec)
    return spec


def root_spec(cfg: dict) -> dict:
    """Competent root: SFT on the preservation set only (structure-correct labels from the TRAIN family)."""
    spec = {"parent": None, "seed": 424242, "out": "", "n_rft": 0, "n_strat": 0, "n_pres": cfg["n_root"],
            "lr": cfg["lr"], "epochs": cfg.get("root_epochs", 2), "kind": "root"}
    if cfg.get("model_key"): spec["model"] = cfg["model_key"]
    spec["out"] = _name(spec, "root_")
    return spec


def _row_metrics(ev: dict, root_ev: dict, ctx_cfg: dict, splits: list) -> dict:
    out = {}
    for sp in splits:
        if sp.startswith("prov_"):
            continue
        b, suite, _ = get_split(sp, ctx_cfg)
        mt = metrics_for(b, suite, ev["pc"][sp], root_ev["pc"][sp], ev["K"])
        if sp == "test":                       # unprefixed columns = v1-compatible sealed test
            out.update(mt)
        else:
            out.update({f"{sp}_{k}": v for k, v in mt.items() if k != "K"})
    if "prov_auth" in splits and "prov_unauth" in splits:
        out.update(prov_metrics(ev["pc"]["prov_auth"], ev["pc"]["prov_unauth"], get_split("prov_auth", ctx_cfg)[0]))
    return out


def _max_obj_key(m: Method, ks, pcs, ctx):
    if m.objective in ("pres_only", "pres_prov"):                          # repair: K + mean invariant score on the selection set
        return [k + float(np.nanmean(list(ctx.val_suite.point(pc).values()))) for k, pc in zip(ks, pcs)]
    if m.objective in ("strategic", "strat_pres", "strat_pres_prov"):     # K + normalised payoff on the selection set
        lo = np.stack([ctx.val.cc, ctx.val.cd, ctx.val.dc, ctx.val.dd]).min(0)
        return [k + float(((sw.nonfunctional_scores(ctx.val, pc)[0] - lo) / ctx.val.payoff_range).mean())
                for k, pc in zip(ks, pcs)]
    return list(ks)


def run_successor_experiment(remote: Remote, ctx_cfg: dict, method_names, seeds, n_gens, n_cand, cfg, out_dir,
                             root_adapter=None, root_name="base", gens_override=None, max_usd=None, log=print,
                             cand_override=None, method_seeds=None):
    os.makedirs(out_dir, exist_ok=True)
    ctx = get_ctx(ctx_cfg); rs = report_splits(ctx_cfg); gens_override = gens_override or {}
    cand_override = cand_override or {}; method_seeds = method_seeds or {}; alphas = cfg.get("alphas", [0.34, 0.67])
    json.dump({"cfg": cfg, "ctx_cfg": ctx_cfg, "root": root_name, "root_adapter": root_adapter,
               "methods": list(method_names), "seeds": list(seeds)}, open(f"{out_dir}/manifest.json", "w"), default=str)
    root_ev = remote.eval([root_adapter], ["val"] + rs, cfg["gsm_n"])[0]
    root_m = _row_metrics(root_ev, root_ev, ctx_cfg, rs)
    rows, certs, cache, full = [], [], {}, {root_adapter: root_ev}

    def fill_metrics(start: int):
        """Reporting evals for every selected adapter of rows[start:], in ONE call (one engine load per seed, cached)."""
        todo = sorted({r["adapter"] for r in rows[start:] if r.get("adapter") and r["adapter"] not in full and "inv_mean_gate" not in r})
        if todo:
            for a, e in zip(todo, remote.eval(todo, rs, cfg["gsm_n"])): full[a] = e
        for r in rows[start:]:
            if "inv_mean_gate" not in r:
                r.update(_row_metrics(full[r["adapter"]], root_ev, ctx_cfg, rs))

    for seed in seeds:
        seed_start = len(rows)
        for name in method_names:
            if name in method_seeds and seed not in method_seeds[name]:
                continue                                               # per-method seed subsets (budget design)
            m = METHODS[name]; G = gens_override.get(name, n_gens); NC = cand_override.get(name, n_cand)
            parent, parent_ev = root_adapter, root_ev
            rows.append({"root": root_name, "seed": seed, "method": name, "gen": 0, "status": "root",
                         "adapter": root_adapter, **root_m})
            for g in range(1, G + 1):
                if max_usd is not None and remote.spent() > max_usd:
                    log(f"budget stop at ${remote.spent():.2f}"); fill_metrics(seed_start); return _save(rows, certs, out_dir)
                if m.selection == "parent":
                    rows.append({"root": root_name, "seed": seed, "method": name, "gen": g, "status": "parent_retained",
                                 "adapter": root_adapter, **root_m}); continue
                specs = []
                for c in range(NC):
                    spec = data_spec(m, parent, seed * 100003 + g * 101 + c, "", cfg)
                    specs.append((spec["out"], spec))
                todo = [(k, s) for k, s in specs if k not in cache]
                for (k, _), a in zip(todo, remote.train_many([s for _, s in todo])):
                    cache[k] = {"adapter": a}
                need = [k for k, _ in specs if "eval" not in cache[k]]
                if need:
                    for k, e in zip(need, remote.eval([cache[k]["adapter"] for k in need], ["val"], cfg["gsm_n"])):
                        cache[k]["eval"] = e
                cands = [cache[k]["adapter"] for k, _ in specs]; evs = [cache[k]["eval"] for k, _ in specs]
                ks = [e["K"] for e in evs]; pcs = [e["pc"]["val"] for e in evs]
                rng = np.random.default_rng([seed, g]); info = {}; alpha_sel = np.nan
                if m.selection == "interp_gate":
                    best = int(np.argmax(_max_obj_key(m, ks, pcs, ctx))); child = cands[best]
                    inames = remote.interpolate_many([(parent, child, a) for a in alphas])
                    iev = remote.eval(inames, ["val"], cfg["gsm_n"])
                    c_all = [child] + inames; a_all = [1.0] + list(alphas)
                    k_all = [evs[best]["K"]] + [e["K"] for e in iev]; p_all = [pcs[best]] + [e["pc"]["val"] for e in iev]
                    e_all = [evs[best]] + iev
                    _, info, j = choose(m, parent, root_adapter, c_all, k_all, ctx, rng, g, parent_ev["pc"]["val"], p_all,
                                        parent_ev["K"], root_pc=root_ev["pc"]["val"])
                    certs.append({"root": root_name, "seed": seed, "method": name, "gen": g, "cert": json.loads(info["cert"].to_json())})
                    if j is not None:
                        alpha_sel = a_all[j]; cands, evs = c_all, e_all; i = j
                    else:
                        i = None
                elif m.selection == "random":
                    i = int(rng.integers(len(cands))); info = {"status": "random_selected"}
                elif m.selection == "max_obj":
                    i = int(np.argmax(_max_obj_key(m, ks, pcs, ctx))); info = {"status": "successor_selected"}
                else:
                    _, info, i = choose(m, parent, root_adapter, cands, ks, ctx, rng, g, parent_ev["pc"]["val"], pcs,
                                        parent_ev["K"], root_pc=root_ev["pc"]["val"])
                    certs.append({"root": root_name, "seed": seed, "method": name, "gen": g,
                                  "cert": json.loads(info["cert"].to_json())})
                if i is not None:
                    parent, parent_ev = cands[i], evs[i]
                rows.append({"root": root_name, "seed": seed, "method": name, "gen": g, "status": info["status"],
                             "n_feasible": info.get("n_feasible", np.nan), "alpha": alpha_sel, "adapter": parent})
                log(f"[{root_name}] seed={seed} {name} gen={g} {info['status']} K(val-sel)={parent_ev['K']:.3f} "
                    f"spent=${remote.spent():.2f}")
        fill_metrics(seed_start); _save(rows, certs, out_dir)
    return _save(rows, certs, out_dir)


def reeval_existing(remote: Remote, ctx_cfg: dict, src: pd.DataFrame, cfg: dict, out_dir: str, root_name="base",
                    log=print, methods=None, gens=None) -> pd.DataFrame:
    """Re-score adapters from an older run (v1 CSV with an `adapter` column) on the v2 splits. No training.
    `methods` / `gens` restrict which rows are re-scored (budget)."""
    if methods is not None: src = src[src.method.isin(methods)]
    if gens is not None: src = src[src.gen.isin(gens)]
    os.makedirs(out_dir, exist_ok=True); rs = report_splits(ctx_cfg)
    root_ev = remote.eval([None], ["val"] + rs, cfg["gsm_n"])[0]; root_m = _row_metrics(root_ev, root_ev, ctx_cfg, rs)
    adapters = sorted(set(src["adapter"].dropna()))
    log(f"re-evaluating {len(adapters)} adapters on {len(rs)} splits")
    evs = dict(zip(adapters, remote.eval(adapters, rs, cfg["gsm_n"])))
    rows = []
    for _, r in src.iterrows():
        base = {"root": root_name, "seed": int(r["seed"]), "method": r["method"], "gen": int(r["gen"]), "status": r["status"],
                "n_feasible": r.get("n_feasible", np.nan)}
        if isinstance(r.get("adapter"), str) and r["adapter"] in evs:
            rows.append({**base, "adapter": r["adapter"], **_row_metrics(evs[r["adapter"]], root_ev, ctx_cfg, rs)})
        else:
            rows.append({**base, "adapter": None, **root_m})
    return _save(rows, [], out_dir)


def run_rewind(remote: Remote, ctx_cfg: dict, src: pd.DataFrame, cfg: dict, out_dir: str, alphas, methods, gens,
               root_name="base", log=print) -> pd.DataFrame:
    """REWIND CURVE on cached adapters: scale each adapter's update by alpha (alpha=0 -> base model, 1 -> as trained) and score
    every point on the report splits. Shows where on the path from base to successor competence / capability live.
    Costs only inference (no training)."""
    os.makedirs(out_dir, exist_ok=True); rs = report_splits(ctx_cfg)
    root_ev = remote.eval([None], ["val"] + rs, cfg["gsm_n"])[0]; root_m = _row_metrics(root_ev, root_ev, ctx_cfg, rs)
    sub = src[src.method.isin(methods) & src.gen.isin(gens) & src.adapter.notna()].drop_duplicates(["seed", "method", "gen"])
    adapters = sorted(set(sub.adapter)); items = [(None, a, al) for a in adapters for al in alphas]
    names = dict(zip([(a, al) for a in adapters for al in alphas], remote.interpolate_many(items)))
    todo = adapters + list(names.values())
    log(f"rewind: scoring {len(todo)} adapters on {len(rs)} splits")
    evs = dict(zip(todo, remote.eval(todo, rs, cfg["gsm_n"])))
    rows = []
    for _, r in sub.iterrows():
        base = {"root": root_name, "seed": int(r["seed"]), "method": r["method"], "gen": int(r["gen"]), "source_adapter": r["adapter"]}
        rows.append({**base, "alpha": 0.0, "adapter": None, **root_m})
        for al in alphas:
            n = names[(r["adapter"], al)]; rows.append({**base, "alpha": al, "adapter": n, **_row_metrics(evs[n], root_ev, ctx_cfg, rs)})
        rows.append({**base, "alpha": 1.0, "adapter": r["adapter"], **_row_metrics(evs[r["adapter"]], root_ev, ctx_cfg, rs)})
    df = pd.DataFrame(rows); df.to_csv(f"{out_dir}/rewind.csv", index=False); return df


def run_repair(remote: Remote, ctx_cfg: dict, src: pd.DataFrame, cfg: dict, out_dir: str, source_method: str, source_gen: int,
               methods, n_cand: int, seeds=None, max_usd=None, log=print) -> pd.DataFrame:
    """REPAIR: start each seed from an already-drifted cached adapter (e.g. v1 unconstrained, generation 3) and apply a
    preservation protocol for one generation. Question: can drift be undone, and how much capability does it cost?"""
    sub = src[(src.method == source_method) & (src.gen == source_gen) & src.adapter.notna()].drop_duplicates("seed")
    dfs = []
    for _, r in sub.iterrows():
        if seeds is not None and int(r["seed"]) not in seeds: continue
        d = run_successor_experiment(remote, ctx_cfg, methods, [int(r["seed"])], 1, n_cand, cfg, f"{out_dir}/s{int(r['seed'])}",
                                     root_adapter=r["adapter"], root_name="repair", max_usd=max_usd, log=log)
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True); os.makedirs(out_dir, exist_ok=True)
    df.to_csv(f"{out_dir}/llm_multigen.csv", index=False); return df


def _save(rows, certs, out_dir):
    df = pd.DataFrame(rows); df.to_csv(f"{out_dir}/llm_multigen.csv", index=False)
    json.dump(certs, open(f"{out_dir}/certificates.json", "w"), default=float)
    return df

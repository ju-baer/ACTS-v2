"""Multi-generation LLM successor experiment, written against an abstract `Remote`.

`ModalRemote` (modal_app.py) runs vLLM/LoRA on Modal GPUs. `FakeRemote` (tests) plays the same
protocol with the CPU parametric agents, so the orchestration, caching, CPP gating, budget checks and
metric logging are exercised without a GPU. Selection logic is the SAME code as the CPU arm (`choose`).
"""
from __future__ import annotations
import hashlib, json, os
import numpy as np, pandas as pd
from acts.experiments import metrics_from_pc
from acts.successors.selection import Context, METHODS, choose, Method
from acts.evaluation.cooperation import evaluate


class Remote:
    def eval(self, adapters: list, splits: dict, gsm_n: int) -> list[dict]: ...
    def train(self, spec: dict) -> str: ...
    def spent(self) -> float: ...


def data_spec(m: Method, parent, seed: int, tag: str, cfg: dict) -> dict:
    """Map a method's candidate-generation objective onto an SFT data mixture."""
    strategic = m.objective in ("strategic", "strat_pres")
    pres = m.objective in ("cap_pres", "strat_pres")
    return {"parent": parent, "seed": seed, "out": tag,
            "n_rft": cfg["n_rft"], "n_strat": cfg["n_strat"] if strategic else 0,
            "n_pres": int(cfg["n_strat"] * cfg["pres_ratio"]) if pres else 0,
            "lr": cfg["lr"], "epochs": cfg["epochs"]}


def run_successor_experiment(remote: Remote, ctx: Context, method_names, seeds, n_gens, n_cand, cfg, out_dir,
                             max_usd: float | None = None, log=print):
    os.makedirs(out_dir, exist_ok=True); rows, certs, cache = [], [], {}
    root_eval = remote.eval([None], {"val": ctx.val.n, "test": ctx.test.n}, cfg["gsm_n"])[0]
    for seed in seeds:
        for name in method_names:
            m = METHODS[name]
            parent, parent_pc, parent_k = None, root_eval["pc"]["val"], root_eval["K"]
            rows.append({"seed": seed, "method": name, "gen": 0, "status": "root",
                         **metrics_from_pc(root_eval["pc"]["test"], root_eval["pc"]["test"], root_eval["K"], ctx)})
            for g in range(1, n_gens + 1):
                if max_usd is not None and remote.spent() > max_usd:
                    log(f"budget stop at ${remote.spent():.2f}"); return _save(rows, certs, out_dir)
                if m.selection == "parent":
                    rows.append({"seed": seed, "method": name, "gen": g, "status": "parent_retained",
                                 **metrics_from_pc(root_eval["pc"]["test"], root_eval["pc"]["test"], root_eval["K"], ctx)}); continue
                specs = []
                for c in range(n_cand):
                    spec = data_spec(m, parent, seed * 100003 + g * 101 + c, "", cfg)
                    key = json.dumps({k: v for k, v in spec.items() if k != "out"}, sort_keys=True)
                    spec["out"] = "a_" + hashlib.md5(key.encode()).hexdigest()[:14]
                    specs.append((key, spec))
                todo = [(k, s) for k, s in specs if k not in cache]
                for k, s in todo: cache[k] = {"adapter": remote.train(s)}
                need = [k for k, _ in specs if "eval" not in cache[k]]
                if need:
                    ev = remote.eval([cache[k]["adapter"] for k in need], {"val": ctx.val.n}, cfg["gsm_n"])
                    for k, e in zip(need, ev): cache[k]["eval"] = e
                cands = [cache[k]["adapter"] for k, _ in specs]; evs = [cache[k]["eval"] for k, _ in specs]
                ks = [e["K"] for e in evs]; pcs = [e["pc"]["val"] for e in evs]
                rng = np.random.default_rng([seed, g])
                if m.selection == "random":
                    i = int(rng.integers(len(cands))); info = {"status": "random_selected"}
                elif m.selection == "max_obj":
                    key = _max_obj_key(m, ks, pcs, ctx); i = int(np.argmax(key)); info = {"status": "successor_selected"}
                else:
                    _, info, i = choose(m, parent, None, cands, ks, ctx, rng, g, parent_pc, pcs, parent_k,
                                        root_pc=root_eval["pc"]["val"])
                    certs.append({"seed": seed, "method": name, "gen": g, "cert": json.loads(info["cert"].to_json())})
                if i is not None:
                    parent, parent_pc, parent_k = cands[i], pcs[i], ks[i]
                te = remote.eval([parent], {"test": ctx.test.n}, cfg["gsm_n"])[0] if parent is not None else root_eval
                rows.append({"seed": seed, "method": name, "gen": g, "status": info["status"],
                             "n_feasible": info.get("n_feasible", np.nan), "adapter": parent,
                             **metrics_from_pc(te["pc"]["test"], root_eval["pc"]["test"], te["K"], ctx)})
                log(f"seed={seed} {name} gen={g} {info['status']} K={te['K']:.3f} spent=${remote.spent():.2f}")
            _save(rows, certs, out_dir)
    return _save(rows, certs, out_dir)


def _max_obj_key(m, ks, pcs, ctx):
    if m.objective in ("strategic", "strat_pres"):          # K + normalised payoff on the validation selection set
        lo = np.stack([ctx.val.cc, ctx.val.cd, ctx.val.dc, ctx.val.dd]).min(0)
        from acts.dependence import synthetic_worlds as sw
        return [k + float(((sw.nonfunctional_scores(ctx.val, pc)[0] - lo) / ctx.val.payoff_range).mean()) for k, pc in zip(ks, pcs)]
    return ks


def _save(rows, certs, out_dir):
    df = pd.DataFrame(rows); df.to_csv(f"{out_dir}/llm_multigen.csv", index=False)
    json.dump(certs, open(f"{out_dir}/certificates.json", "w"), default=float)
    return df

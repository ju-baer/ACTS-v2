"""Pre-flight cost planner (v2 budget edition). Simulates exactly which training pools / evaluations a stage will need,
including per-method seeds, generations and candidate counts, shared generation-1 pools and the interpolation dial.
Numbers in configs/calibration.json are ESTIMATES until `modal run modal_app.py::profile` overwrites them; the plan is an
UPPER BOUND for new work (adapters/evals/RFT already on the volume are free)."""
import copy, json
from acts.utils.cost_tracking import cost_usd
from acts.successors.selection import METHODS
from acts.gpu.orchestrate import OBJ_MIX

SAFETY = 1.25   # cold starts, volume commits, retries, image pulls


def apply_stage(cfg: dict, stage: str | None) -> dict:
    """Return cfg whose `successors` section carries the stage's overrides (methods, seeds, generations, ...)."""
    c = copy.deepcopy(cfg)
    if stage:
        c["successors"].update(cfg["stages"][stage])
    return c


def _ex(objective, s):
    n = {"rft": s["n_rft"], "strat": s["n_strat"], "pres": int(s["n_strat"] * s["pres_ratio"]), "coop": s["n_strat"],
         "indep": s["n_strat"], "prov": int(s["n_strat"] * s.get("prov_ratio", 0.25))}
    return sum(n[k] for k in OBJ_MIX[objective])


def _n_report(s):
    return 2 * s["n_test"] + s.get("n_xgame", 800) * len(s.get("xgames", [1, 2, 3])) + 2 * s.get("n_prov", 600)


def _gpu(cfg):
    return cfg["gpu"]["train"], cfg["gpu"]["infer"]


def plan_stage(cfg: dict, cal: dict, stage: str | None = None) -> dict:
    cfg = apply_stage(cfg, stage); s = cfg["successors"]; roots = cfg.get("roots", ["competent"]); nr = len(roots)
    ms, go, co = s.get("method_seeds", {}), s.get("gens_override", {}), s.get("cand_override", {})
    G = lambda n: go.get(n, s["generations"]); NC = lambda n: co.get(n, s["candidates"])
    pools, pobj, rft_keys, sel_rows, interp = {}, {}, set(), {}, 0
    for seed in s["seeds"]:
        for n in s["methods"]:
            m = METHODS[n]
            if m.selection == "parent" or (n in ms and seed not in ms[n]): continue
            for g in range(1, G(n) + 1):
                key = (seed, "g1", m.objective) if g == 1 else (seed, n, g)
                pools[key] = max(pools.get(key, 0), NC(n)); pobj[key] = m.objective
                if "rft" in OBJ_MIX[m.objective]: rft_keys.add((seed, 1) if g == 1 else (seed, n, g))
                sel_rows[(seed, n, g)] = 1
                if m.selection == "interp_gate": interp += len(s.get("alphas", [0.34, 0.67])) + 0
    tr, inf = _gpu(cfg); e = cal
    train_s = sum(c * (e["train_load_s"] + _ex(pobj[k], s) * e["train_s_per_example"] * s["epochs"]) for k, c in pools.items())
    pool_calls = len(pools)
    eval_s = pool_calls * e["eval_load_s"] + sum(c * (s["n_val"] / e["prompts_per_s"] + s["gsm_n"] / e["gsm_per_s"]) for c in pools.values())
    eval_s += interp * (s["n_val"] / e["prompts_per_s"] + s["gsm_n"] / e["gsm_per_s"]) + (len([1 for (sd, n, g) in sel_rows if METHODS[n].selection == "interp_gate"]) * e["eval_load_s"])
    n_sel_adapters = len(sel_rows)
    rep_calls = len(s["seeds"]) * nr
    rep_s = rep_calls * e["eval_load_s"] + n_sel_adapters * (_n_report(s) / e["prompts_per_s"] + s["gsm_n"] / e["gsm_per_s"] * 0.0)
    rep_s += nr * (e["eval_load_s"] + (_n_report(s) + s["n_val"]) / e["prompts_per_s"])
    rft_s = len(rft_keys) * (e["eval_load_s"] + e["rft_s"])
    train_root = (e["train_load_s"] + s["n_root"] * e["train_s_per_example"] * s.get("root_epochs", 2)) if "competent" in roots else 0
    usd = {"lora_training": cost_usd(tr, (train_s + train_root) * nr if False else train_s * nr + train_root),
           "candidate_eval": cost_usd(inf, eval_s * nr), "selected_report_eval": cost_usd(inf, rep_s * 1.0),
           "rft_sampling": cost_usd(inf, rft_s * nr)}
    usd = {k: round(v * SAFETY, 2) for k, v in usd.items()}
    return {"stage": stage or "-", "seeds": len(s["seeds"]), "candidates_trained": sum(pools.values()) * nr,
            "selected_adapters": n_sel_adapters, "usd": usd, "total_usd": round(sum(usd.values()), 2)}


def plan_stage0(cfg: dict, cal: dict) -> dict:
    """Cache-reuse stage: re-score v1 adapters, rewind curves, repair from drifted v1 adapters."""
    z = cfg.get("stage0")
    if not z: return {"stage": "0", "total_usd": 0.0, "usd": {}}
    s = cfg["successors"]; tr, inf = _gpu(cfg); e = cal; nrep = _n_report(s)
    n_v1 = z.get("n_v1_adapters", 36)
    rw = z["rewind"]; n_rw_src = z.get("n_rewind_sources", 14); n_rw = n_rw_src * len(rw["alphas"])
    rp = z["repair"]; n_rp_seeds = z.get("n_repair_seeds", 3); n_rp_c = n_rp_seeds * (len(rp["methods"]) - 1) * rp["candidates"]
    per_full = nrep / e["prompts_per_s"] + s["gsm_n"] / e["gsm_per_s"]
    reeval_s = e["eval_load_s"] + (n_v1 + 1) * per_full
    rewind_s = e["eval_load_s"] + n_rw * per_full
    repair_train_s = n_rp_c * (e["train_load_s"] + int(s["n_strat"] * s["pres_ratio"]) * e["train_s_per_example"])
    repair_eval_s = n_rp_seeds * (e["eval_load_s"] * 2) + n_rp_c * (s["n_val"] / e["prompts_per_s"] + s["gsm_n"] / e["gsm_per_s"]) + n_rp_c / rp["candidates"] * per_full
    usd = {"reeval_v1_adapters": cost_usd(inf, reeval_s), "rewind_curves": cost_usd(inf, rewind_s),
           "repair_training": cost_usd(tr, repair_train_s), "repair_eval": cost_usd(inf, repair_eval_s)}
    usd = {k: round(v * SAFETY, 2) for k, v in usd.items()}
    return {"stage": "0", "usd": usd, "total_usd": round(sum(usd.values()), 2)}


def plan_replication(cfg: dict, cal: dict) -> list:
    """One entry per replication model: base root, the replication `successors` overrides, no cached adapters (all new)."""
    r = cfg.get("replication")
    if not r: return []
    out = []
    for m in r["models"]:
        c = copy.deepcopy(cfg); c["successors"].update(r["successors"]); c["roots"] = ["base"]; c.pop("stages", None)
        p = plan_stage(c, cal, None); p["stage"] = f"replication:{m}"; p["usd"]["smoke"] = 0.15; p["total_usd"] = round(p["total_usd"] + 0.15, 2); out.append(p)
    return out


def plan_all(cfg: dict, cal: dict) -> dict:
    parts = [plan_stage0(cfg, cal)] + [plan_stage(cfg, cal, st) for st in cfg.get("stages", {})]
    if not cfg.get("stages"): parts = [plan_stage0(cfg, cal), plan_stage(cfg, cal, None)]
    parts += plan_replication(cfg, cal)
    tot = round(sum(p["total_usd"] for p in parts), 2)
    return {"stages": parts, "grand_total_usd": tot, "budget_usd": cfg["budget_usd"],
            "fits_budget": tot <= cfg["budget_usd"],
            "note": "upper bound for NEW work; smoke/profile (~$2) not included; cached adapters/evals/RFT are free"}


if __name__ == "__main__":
    import sys, yaml
    path = sys.argv[1] if len(sys.argv) > 1 else "configs/experiments_v2_budget.yaml"
    cfg = yaml.safe_load(open(path)); cal = json.load(open("configs/calibration.json"))
    print(json.dumps(plan_all(cfg, cal), indent=1))

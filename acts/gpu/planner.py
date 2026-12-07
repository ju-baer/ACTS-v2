"""Pre-flight cost planner. Numbers in configs/calibration.json are ESTIMATES until `modal run modal_app.py::profile`
overwrites them with measured throughput."""
import json
from acts.utils.cost_tracking import cost_usd

SAFETY = 1.25   # cold starts, volume commits, retries, image pulls


def plan(cfg: dict, cal: dict) -> dict:
    m, s = cfg["successors"], cfg["successors"]
    n_methods, n_seeds, n_gens, n_cand = len(m["methods"]), len(m["seeds"]), m["generations"], m["candidates"]
    # lineages diverge after generation 1: 2 shared pools at gen 1 (capability-trained / preservation-regularised), n_methods afterwards
    pools = 2 + (n_gens - 1) * sum(1 for x in m["methods"] if "parent" not in x)
    cands = pools * n_cand * n_seeds
    ex = m["n_rft"] + m["n_strat"] + int(m["n_strat"] * m["pres_ratio"])
    train_s = cands * (cal["train_load_s"] + ex * cal["train_s_per_example"])
    eval_s = cands * (cal["eval_load_s"] + m["n_val"] / cal["prompts_per_s"] + m["gsm_n"] / cal["gsm_per_s"])
    sel_eval_s = n_methods * n_seeds * n_gens * (cal["eval_load_s"] + m["n_test"] / cal["prompts_per_s"] + m["gsm_n"] / cal["gsm_per_s"])
    rft_s = n_seeds * n_gens * n_methods * (cal["eval_load_s"] + cal["rft_s"])
    usd = {"lora_training": cost_usd(cfg["gpu"]["train"], train_s), "candidate_eval": cost_usd(cfg["gpu"]["infer"], eval_s),
           "selected_test_eval": cost_usd(cfg["gpu"]["infer"], sel_eval_s), "rft_sampling": cost_usd(cfg["gpu"]["infer"], rft_s)}
    usd = {k: round(v * SAFETY, 2) for k, v in usd.items()}
    return {"candidates_trained": cands, "usd": usd, "total_usd": round(sum(usd.values()), 2)}


if __name__ == "__main__":
    import yaml, sys
    cfg = yaml.safe_load(open("configs/experiments.yaml")); cal = json.load(open("configs/calibration.json"))
    print(json.dumps(plan(cfg, cal), indent=1))

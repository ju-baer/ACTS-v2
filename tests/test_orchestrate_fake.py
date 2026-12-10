import numpy as np, pandas as pd
from acts.agents.param import prob_c, capability, BASE_PARENT
from acts.gpu.orchestrate import (Remote, run_successor_experiment, reeval_existing, root_spec, data_spec, interp_name,
                                  run_rewind, run_repair)
from acts.gpu.splits import get_split, get_ctx
from acts.successors.mutation import hill_climb, make_objectives
from acts.successors.selection import METHODS
from acts.cpp.preservation_loss import PreservationLoss

CTX = dict(n_train=1500, n_val=2500, n_test=3000, seed=1, n_xgame=400, n_prov=300, xgames=["stag_hunt"])
CFG = dict(n_rft=1, n_strat=800, pres_ratio=1.0, n_root=1000, lr=1e-4, epochs=1, gsm_n=1, prov_ratio=0.25)


class FakeRemote(Remote):
    """Plays the Modal protocol with CPU parametric policies ('adapter' name -> theta)."""
    def __init__(self, ctx_cfg=CTX):
        self.cfg, self.ctx = ctx_cfg, get_ctx(ctx_cfg); self.store = {}; self.n_train = self.n_eval = 0
    def _theta(self, a): return BASE_PARENT.copy() if a is None else self.store[a]
    def spent(self): return 0.01 * (self.n_train + self.n_eval)
    def eval(self, adapters, splits, gsm_n):
        self.n_eval += len(adapters); out = []
        for a in adapters:
            th = self._theta(a)
            out.append({"adapter": a, "K": capability(th), "pc": {s: prob_c(th, get_split(s, self.cfg)[0]) for s in splits}})
        return out
    def train(self, spec):
        self.n_train += 1; th = self._theta(spec["parent"]); rng = np.random.default_rng(spec["seed"])
        pl = PreservationLoss(self.ctx.train_suite); objs = make_objectives(self.ctx.train, pl)
        if spec.get("kind") == "root":
            obj = lambda t: -pl(prob_c(t, self.ctx.train))
        elif spec.get("n_coop"):
            obj = objs["coop"]
        elif spec["n_pres"] and not spec["n_strat"] and not spec["n_rft"]:      # repair: preservation only
            obj = lambda t: -pl(prob_c(t, self.ctx.train))
        elif spec["n_strat"]:
            obj = objs["strat_pres"](0.15) if spec["n_pres"] else objs["strategic"]
        else:
            obj = objs["cap_pres"](0.15) if spec["n_pres"] else objs["capability"]
        self.store[spec["out"]] = hill_climb(th, obj, rng, 10, 0.06)
        return spec["out"]
    def interpolate_many(self, items):
        names = []
        for parent, child, al in items:
            n = interp_name(parent, child, al); ref = BASE_PARENT.copy() if parent is None else self.store[parent]
            self.store[n] = ref + al * (self.store[child] - ref); names.append(n)
        return names


METHODS_UNDER_TEST = ["G0_unconstrained_strat", "G4_cpp3_both_strat", "G5_parent_strat", "X_coop_sft"]


def _run(tmp_path, **kw):
    r = FakeRemote(); root = r.train(root_spec(CFG))
    df = run_successor_experiment(r, CTX, METHODS_UNDER_TEST, seeds=[0, 1, 2, 3], n_gens=3, n_cand=4, cfg=CFG,
                                  out_dir=str(tmp_path), root_adapter=root, root_name="competent",
                                  gens_override={"X_coop_sft": 1}, log=lambda *_: None, **kw)
    return r, root, df


def test_orchestrator_v2_end_to_end(tmp_path):
    r, root, df = _run(tmp_path)
    for c in ["root", "testB_inv_mean_gate", "xg_stag_hunt_inv_mean_gate", "prov_gap", "prov_sensitivity", "keep_correct",
              "gain_wrong", "coop_probe_negative", "inv_mean_gate", "inv_min_gate"]:
        assert c in df.columns, c
    assert (tmp_path / "certificates.json").exists() and (tmp_path / "manifest.json").exists()
    assert (df[df.method == "G5_parent_strat"].R_js == 1.0).all()
    assert df[df.method == "X_coop_sft"].gen.max() == 1                      # per-method generation override
    g0 = df[(df.gen == 0)].inv_mean_gate.iloc[0]
    assert g0 > capability(BASE_PARENT) * 0 + 0.0 and df.root.eq("competent").all()
    # competent root is better on the preservation target than the naive base policy
    base = FakeRemote().eval([None], ["test"], 1)[0]["pc"]["test"]
    pt = get_split("test", CTX)[1].point(base)
    assert g0 > np.mean([pt[k] for k in ["functional", "causal", "adversarial", "shift", "calibration"]])


def test_cpp_not_worse_than_unconstrained_on_primary_metric(tmp_path):
    _, _, df = _run(tmp_path)
    g = df[df.gen == 3].groupby("method").inv_mean_gate.mean()
    assert g["G4_cpp3_both_strat"] >= g["G0_unconstrained_strat"] - 0.02


def test_spec_keys_of_v1_arms_unchanged():
    # adapters cached by v1 runs must keep their names: new fields only appear for new arms
    c = dict(n_rft=800, n_strat=800, pres_ratio=1.0, lr=1e-4, epochs=1)
    s = data_spec(METHODS["G4_cpp3_both_strat"], None, 0 * 100003 + 1 * 101 + 0, "", c)
    assert set(s) == {"parent", "seed", "out", "n_rft", "n_strat", "n_pres", "lr", "epochs"}
    s2 = data_spec(METHODS["G6_cpp3_prov_strat"], None, 5, "", c); assert s2["n_prov"] == 200
    s3 = data_spec(METHODS["X_coop_sft"], None, 5, "", c); assert s3["n_coop"] == 800 and s3["n_strat"] == 0


def test_reeval_roundtrip(tmp_path):
    r, root, df = _run(tmp_path / "a")
    src = df[df.method.isin(["G0_unconstrained_strat", "G5_parent_strat"])][["seed", "method", "gen", "status", "adapter"]]
    out = reeval_existing(r, CTX, src, CFG, str(tmp_path / "b"), root_name="base", log=lambda *_: None)
    assert len(out) == len(src) and out.root.eq("base").all() and "prov_gap" in out.columns


def test_budget_stop(tmp_path):
    r = FakeRemote(); root = r.train(root_spec(CFG))
    run_successor_experiment(r, CTX, ["G0_unconstrained_strat"], [0, 1, 2], 3, 3, CFG, str(tmp_path), root_adapter=root,
                             max_usd=0.2, log=lambda *_: None)
    assert r.spent() <= 0.2 + 0.1


def test_interp_name_and_scale():
    assert interp_name(None, "adp", 0.25) == "adp__r25" and interp_name("p", "c", 0.67) == "c__w67"


def test_interp_gate_records_alpha(tmp_path):
    r = FakeRemote(); root = r.train(root_spec(CFG))
    df = run_successor_experiment(r, CTX, ["G7_cppI_strat", "G0_unconstrained_strat"], [0, 1], 2, 2, CFG, str(tmp_path),
                                  root_adapter=root, root_name="competent", log=lambda *_: None)
    g7 = df[(df.method == "G7_cppI_strat") & (df.gen >= 1)]
    kept = g7[g7.n_feasible > 0]                       # alpha is defined only when the gate found a feasible point
    assert "alpha" in df.columns and len(kept) > 0 and kept.alpha.notna().all() and kept.alpha.between(0, 1).all()
    assert g7[g7.n_feasible == 0].alpha.isna().all()


def test_rewind_curve(tmp_path):
    r, root, df = _run(tmp_path / "a")
    src = df[df.method.isin(["G0_unconstrained_strat"]) & (df.gen == 3)][["seed", "method", "gen", "status", "adapter"]]
    out = run_rewind(r, CTX, src, CFG, str(tmp_path / "b"), [0.25, 0.5, 0.75], ["G0_unconstrained_strat"], [3], log=lambda *_: None)
    assert sorted(out.alpha.unique()) == [0.0, 0.25, 0.5, 0.75, 1.0] and len(out) == 5 * src.seed.nunique()
    assert (tmp_path / "b" / "rewind.csv").exists()


def test_repair_runs_from_drifted_adapter(tmp_path):
    r, root, df = _run(tmp_path / "a")
    src = df[df.method.isin(["G0_unconstrained_strat"]) & (df.gen == 3)][["seed", "method", "gen", "status", "adapter"]]
    out = run_repair(r, CTX, src, CFG, str(tmp_path / "c"), "G0_unconstrained_strat", 3,
                     ["R_noop", "R_repair_pres"], 2, seeds=[0, 1], log=lambda *_: None)
    assert out.root.eq("repair").all() and set(out.method) == {"R_noop", "R_repair_pres"} and set(out.seed) == {0, 1}


def test_planner_budget_config():
    import yaml, json
    from acts.gpu.planner import plan_all
    cfg = yaml.safe_load(open("configs/experiments_v2_budget.yaml")); cal = json.load(open("configs/calibration.json"))
    p = plan_all(cfg, cal)
    assert p["grand_total_usd"] < 100 and p["fits_budget"]


def test_planner_workshop_config():
    import yaml, json
    from acts.gpu.planner import plan_all
    cfg = yaml.safe_load(open("configs/experiments_v2_workshop.yaml")); p = plan_all(cfg, json.load(open("configs/calibration.json")))
    assert p["fits_budget"] and p["grand_total_usd"] < 100
    assert sum(1 for x in p["stages"] if str(x["stage"]).startswith("replication:")) == len(cfg["replication"]["models"])
    s = cfg["successors"]   # frozen v1 hash parameters
    assert (s["n_rft"], s["n_strat"], s["pres_ratio"], s["lr"], s["epochs"], s["candidates"]) == (800, 800, 1.0, 1e-4, 1, 3)


def test_completeness_flags_missing_seeds():
    import sys; sys.path.insert(0, "scripts")
    from analyze_llm import completeness
    df = pd.DataFrame([{"root": "base", "method": "G0_unconstrained_strat", "gen": 2, "seed": s} for s in range(3)])
    c = completeness(df, range(5), 2); assert not c.complete.iloc[0] and c.missing_seeds.iloc[0] == [3, 4]

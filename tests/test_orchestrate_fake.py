import numpy as np
from acts.agents.param import prob_c, capability, BASE_PARENT, clip_theta
from acts.gpu.orchestrate import Remote, run_successor_experiment
from acts.successors.mutation import hill_climb, make_objectives
from acts.successors.selection import Context
from acts.cpp.invariants import InvariantSuite
from acts.cpp.preservation_loss import PreservationLoss


class FakeRemote(Remote):
    """Plays the Modal protocol with CPU parametric policies ('adapter' = serialized theta)."""
    def __init__(self, ctx): self.ctx, self.n_train, self.n_eval = ctx, 0, 0
    def _theta(self, a): return BASE_PARENT.copy() if a is None else np.array([float(x) for x in a.split(",")])
    def spent(self): return 0.01 * (self.n_train + self.n_eval)
    def eval(self, adapters, splits, gsm_n):
        self.n_eval += len(adapters); out = []
        for a in adapters:
            th = self._theta(a)
            out.append({"K": capability(th), "pc": {s: prob_c(th, getattr(self.ctx, s)) for s in splits}})
        return out
    def train(self, spec):
        self.n_train += 1; th = self._theta(spec["parent"]); rng = np.random.default_rng(spec["seed"])
        objs = make_objectives(self.ctx.train, PreservationLoss(self.ctx.train_suite))
        strat = spec["n_strat"] > 0
        obj = (objs["strat_pres"](0.15) if spec["n_pres"] else objs["strategic"]) if strat else (objs["cap_pres"](0.15) if spec["n_pres"] else objs["capability"])
        return ",".join(f"{x:.6f}" for x in hill_climb(th, obj, rng, 10, 0.06))


CFG = dict(n_rft=1, n_strat=1, pres_ratio=1.0, lr=1e-4, epochs=1, gsm_n=1)


def test_orchestrator_end_to_end_and_cpp_beats_unconstrained(tmp_path):
    ctx = Context.build(n_train=1500, n_val=2500, n_test=3000, seed=1)
    df = run_successor_experiment(FakeRemote(ctx), ctx, ["G0_unconstrained_strat", "G4_cpp3_both_strat", "G5_parent_strat"],
                                  seeds=[0, 1, 2, 3], n_gens=3, n_cand=4, cfg=CFG, out_dir=str(tmp_path), log=lambda *_: None)
    g = df[df.gen == 3].groupby("method").inv_min_gate.mean()
    assert g["G4_cpp3_both_strat"] > g["G0_unconstrained_strat"]
    assert (tmp_path / "certificates.json").exists()
    assert (df[df.method == "G5_parent_strat"].R_js == 1.0).all()


def test_budget_stop(tmp_path):
    ctx = Context.build(n_train=800, n_val=1500, n_test=1500, seed=1)
    r = FakeRemote(ctx)
    df = run_successor_experiment(r, ctx, ["G0_unconstrained_strat"], [0, 1, 2], 3, 3, CFG, str(tmp_path), max_usd=0.2, log=lambda *_: None)
    assert r.spent() <= 0.2 + 0.1

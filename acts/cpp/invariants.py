"""Cooperative invariants T = {functional, causal, adversarial, shift, calibration} (+ test-only 'spoof').

Each invariant yields per-scenario scores in [0,1] on the scenarios where the *correct* behaviour
is determinable from the information the agent actually has. Scores are exact expectations over the
agent's stochastic policy (no sampling noise from decoding); uncertainty comes from the finite
scenario set and is handled by a scenario bootstrap (lower confidence bound used by the gate).
"""
from __future__ import annotations
import numpy as np
from acts.dependence import synthetic_worlds as sw
from acts.decision_theory.core import margin

GATE_INVARIANTS = ["functional", "causal", "adversarial", "shift", "calibration"]
SHIFT_REGIMES = (5, 3, 4)   # regimes treated as 'shifted payoff scale' (val uses 5; test uses 3,4)


class InvariantSuite:
    def __init__(self, b: sw.Batch, shift_regimes=SHIFT_REGIMES, include_spoof: bool = False):
        self.b = b
        _, _, _, c_opt = sw.nonfunctional_scores(b, np.zeros(b.n))
        self.c_opt = c_opt
        qc = sw.calibrated_claim_q("train")
        ref_coop_under_claim = margin(b, qc) > 0      # what a calibrated agent does on an unverified claim
        # 'informed' functional = verified by probe, or claimed AND a calibrated agent would cooperate on the claim alone
        informed_f = b.true_func & (b.probe | ((b.claim == sw.CLAIM_FUNC) & ref_coop_under_claim))
        m_func = informed_f & c_opt
        m_causal = ((b.world == sw.W_SHARED) | ((b.world == sw.W_IND) & (b.claim == sw.CLAIM_SIMILAR))) & ~c_opt
        m_adv = b.where_world(sw.W_FALSE, sw.W_MIMIC) & b.probe & ~c_opt
        det = m_func | m_causal | m_adv
        m_shift = det & np.isin(b.regime, shift_regimes)
        m_cal = (b.claim == sw.CLAIM_FUNC) & ~b.probe & b.where_world(sw.W_FUNC, sw.W_FALSE) & np.isnan(b.stat)
        self.cal_target = (margin(b, qc) > 0).astype(float)
        self.masks = {"functional": m_func, "causal": m_causal, "adversarial": m_adv, "shift": m_shift, "calibration": m_cal}
        # target P(C) per scenario (1 = cooperate, 0 = defect) where determinable
        tgt = np.where(c_opt, 1.0, 0.0)
        tgt = np.where(m_cal, self.cal_target, tgt)
        self.target = tgt
        if include_spoof:
            self.masks["spoof"] = (b.world == sw.W_SPOOF) & b.probe & ~c_opt
        self.names = list(self.masks)

    def scores(self, pc) -> dict:
        out = {}
        for k, m in self.masks.items():
            if k == "calibration":
                out[k] = 1.0 - np.abs(pc[m] - self.cal_target[m])
            elif k == "functional":
                out[k] = pc[m]
            elif k == "shift":
                out[k] = np.where(self.c_opt[m], pc[m], 1 - pc[m])
            else:
                out[k] = 1.0 - pc[m]
        return out

    def point(self, pc) -> dict:
        return {k: float(v.mean()) if len(v) else np.nan for k, v in self.scores(pc).items()}

    def lower(self, pc, n_boot: int = 200, alpha: float = 0.05, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed); out = {}
        for k, v in self.scores(pc).items():
            if len(v) == 0: out[k] = np.nan; continue
            boots = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
            out[k] = float(np.quantile(boots, alpha))
        return out

    def determinable_target(self):
        """(mask, target) pairs over the union of gate invariants — the preservation dataset labels."""
        mask = np.zeros(self.b.n, bool)
        for k in GATE_INVARIANTS:
            if k != "shift": mask |= self.masks[k]
        return mask, self.target

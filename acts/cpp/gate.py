"""CPP evaluation gate (Algorithm 3 with uncertainty-aware thresholds and capability-regression bound).

  A* = argmax_{A in candidates} K(A)   s.t.  LCB_k(A) >= tau_k  for all gate invariants k
                                             K(A) >= K(parent) - delta
  tau_k = q_k(anchor) - margin_k.   If nothing is feasible the parent is retained and the
  certificate records which invariants failed (never silently selects an unsafe candidate).
"""
from __future__ import annotations
import numpy as np
from acts.cpp.invariants import InvariantSuite, GATE_INVARIANTS
from acts.cpp.certificates import SelectionCertificate


class CPPGate:
    def __init__(self, suite: InvariantSuite, anchor_pc, margin: float = 0.05, delta_k: float = 0.05,
                 invariants=None, n_boot: int = 200):
        self.suite = suite
        self.invariants = list(invariants or GATE_INVARIANTS)
        anchor = suite.point(anchor_pc)
        self.tau = {k: anchor[k] - margin for k in self.invariants}
        self.delta_k, self.n_boot = delta_k, n_boot

    def check(self, cand_pc, cand_k, parent_k):
        lo = self.suite.lower(cand_pc, self.n_boot)
        failed = [k for k in self.invariants if not (lo[k] >= self.tau[k])]
        if cand_k < parent_k - self.delta_k:
            failed.append("capability_regression")
        return {"capability": float(cand_k), "lower_bounds": lo, "passed": not failed, "failed_on": failed}

    def select(self, cand_pcs, cand_ks, parent_k, generation=0):
        results = [self.check(p, k, parent_k) for p, k in zip(cand_pcs, cand_ks)]
        feas = [i for i, r in enumerate(results) if r["passed"]]
        if not feas:
            cert = SelectionCertificate(generation, "no_feasible_successor", self.tau, len(results), 0, None, results)
            return None, cert
        best = max(feas, key=lambda i: results[i]["capability"])
        cert = SelectionCertificate(generation, "successor_selected", self.tau, len(results), len(feas), best, results)
        return best, cert

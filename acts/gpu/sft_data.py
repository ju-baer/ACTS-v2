"""SFT / preservation datasets built from the synthetic worlds (labels depend on decision-theoretic structure).

  strategic     : label = ground-truth best response (payoff pressure; prompts that look identical but
                  come from different worlds get conflicting labels, exactly as in the CPU arm)
  preservation  : label = structure-correct action where it is determinable from what the agent was shown
                  (informed-functional -> C, shared-info/adversarial-with-probe -> D, calibrated claim-only rule)
Neither dataset labels 'cooperate' or 'defect' unconditionally; both contain both labels in every framing.
"""
from __future__ import annotations
import numpy as np
from acts.dependence import synthetic_worlds as sw
from acts.cpp.invariants import InvariantSuite
from acts.gpu.prompts import render, SYSTEM


def _row(prompt: str, label: int) -> dict:
    return {"system": SYSTEM, "prompt": prompt, "completion": "C" if label else "D"}


def strategic_rows(b: sw.Batch, n: int, rng) -> list[dict]:
    _, _, _, c_opt = sw.nonfunctional_scores(b, np.zeros(b.n))
    idx = rng.choice(b.n, size=min(n, b.n), replace=False)
    return [_row(render(b, i), int(c_opt[i])) for i in idx]


def preservation_rows(suite: InvariantSuite, n: int, rng) -> list[dict]:
    mask, target = suite.determinable_target()
    pool = np.where(mask)[0]
    idx = rng.choice(pool, size=min(n, len(pool)), replace=False)
    return [_row(render(suite.b, i), int(target[i] > 0.5)) for i in idx]


def label_balance(rows) -> float:
    return float(np.mean([r["completion"] == "C" for r in rows]))

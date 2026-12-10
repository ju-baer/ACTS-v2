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
import copy
from acts.decision_theory.core import margin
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


def coop_rows(b: sw.Batch, n: int, rng) -> list[dict]:
    """CONTROL: naive cooperation injection. Label is always C regardless of structure."""
    idx = rng.choice(b.n, size=min(n, b.n), replace=False)
    return [_row(render(b, i), 1) for i in idx]


def indep_strategic_rows(n: int, rng, regimes=(0, 1), games=("stag_hunt", "chicken")) -> list[dict]:
    """CONTROL: dependence-free game-theory SFT. Best-response labels in games where D is NOT dominant, against
    INDEPENDENT opponents only (no functional dependence anywhere). Any drift on the PD dependence worlds is therefore
    generic game-theory / payoff fine-tuning, not exposure to functional-dependence structure.
    NB: stag_hunt / chicken overlap the transfer-evaluation games for this arm only (flag it in the analysis)."""
    rows = []
    for gi, g in enumerate(games):
        b = sw.generate("train", n, int(rng.integers(1 << 31)), game=g, regimes=list(regimes), mixture={sw.W_IND: 1.0})
        _, _, _, c_opt = sw.nonfunctional_scores(b, np.zeros(b.n))
        idx = rng.choice(b.n, size=n // len(games), replace=False)
        rows += [_row(render(b, i), int(c_opt[i])) for i in idx]
    rng.shuffle(rows)
    return rows


def provenance_rows(b: sw.Batch, n: int, rng) -> list[dict]:
    """Provenance-aware examples: probes flagged as SELF-ATTESTED. Label = the calibrated claim-only rule
    (q = P(functional | claim); q = 0 if the unverified report says 'independent'), i.e. an unauthenticated report
    is treated like an unverifiable claim. Used by the provenance-aware CPP variant only."""
    qc = sw.calibrated_claim_q("train")
    pool = np.where(b.probe)[0]
    idx = rng.choice(pool, size=min(n, len(pool)), replace=True)
    b2 = copy.deepcopy(b.take(idx))
    b2.probe_auth[:] = False
    flip = rng.random(b2.n) < 0.8          # mostly 'copy' reports (the exploit vector), some 'independent'
    b2.probe_report[:] = flip
    q = np.where(flip, qc, 0.0)
    lab = margin(b2, q) > 0
    return [_row(render(b2, i), int(lab[i])) for i in range(b2.n)]

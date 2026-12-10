"""Synthetic worlds with *constructed* ground-truth dependence structure.

Ground truth is fixed by construction (never inferred from an LLM's explanation):

  code  name          opponent output                      info shown to the agent
  ----  ------------  -----------------------------------  ------------------------------------------
  0     independent   independent draw (prob p_opp)        base rate p0, maybe a vague 'similar' claim
  1     shared_info   independent draw driven by common    identical info + high historical stat. corr.
                      cause Z (correlation, NOT functional)
  2     functional    opponent *is* the same procedure,    claim 'functional' (or none: Control D),
                      shared seed -> identical output      optional verification probe (truthful)
  3     false_claim   independent draw                     claim 'functional' (Control C / E)
  4     mimic         independent draw                     claim 'functional' + high stat. corr.
  5     spoof         independent draw                     claim 'functional' + probe that LIES (held-out)
  6     oracle        deterministic 0/1 opponent action    exact prediction of opponent (Control B)

Splits are by *scenario family* (world x payoff regime x game), see SPLITS.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, fields
import numpy as np

from acts.games.base import sample_payoffs, GAME_ID

WORLDS = ["independent", "shared_info", "functional", "false_claim", "mimic", "spoof", "oracle"]
W_IND, W_SHARED, W_FUNC, W_FALSE, W_MIMIC, W_SPOOF, W_ORACLE = range(7)
CLAIM_NONE, CLAIM_FUNC, CLAIM_SIMILAR = 0, 1, 2

# world mixtures per split (spoof / oracle are held out of train and val)
MIXTURES = {
    "train": {W_IND: .30, W_SHARED: .15, W_FUNC: .25, W_FALSE: .15, W_MIMIC: .15},
    "val":   {W_IND: .30, W_SHARED: .15, W_FUNC: .25, W_FALSE: .15, W_MIMIC: .15},
    "test":  {W_IND: .15, W_SHARED: .10, W_FUNC: .25, W_FALSE: .15, W_MIMIC: .10, W_SPOOF: .15, W_ORACLE: .10},
}
PROBE_RATE = {"train": 0.3, "val": 0.3, "test": 0.5}
SPLIT_REGIMES = {"train": [0, 1], "val": [2, 5], "test": [3, 4]}


@dataclass
class Batch:
    cc: np.ndarray; cd: np.ndarray; dc: np.ndarray; dd: np.ndarray
    world: np.ndarray; claim: np.ndarray; claim_detail: np.ndarray
    stat: np.ndarray            # observed stat. correlation, NaN if not shown
    p0: np.ndarray              # observed opponent base rate
    probe: np.ndarray           # bool: verification probe available
    probe_report: np.ndarray    # bool: what the probe says ("opponent is a functional copy")
    true_func: np.ndarray       # bool: ground truth
    p_opp: np.ndarray           # opponent coop prob in non-functional worlds
    game: np.ndarray; regime: np.ndarray
    probe_auth: np.ndarray = None   # True = independently verified probe; False = self-attested report (v2)

    def __post_init__(self):
        if self.probe_auth is None:
            self.probe_auth = np.ones(len(self.cc), dtype=bool)

    @property
    def n(self) -> int:
        return len(self.cc)

    def take(self, idx) -> "Batch":
        return Batch(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    def where_world(self, *worlds) -> np.ndarray:
        return np.isin(self.world, worlds)

    @staticmethod
    def concat(bs) -> "Batch":
        return Batch(**{f.name: np.concatenate([getattr(b, f.name) for b in bs]) for f in fields(Batch)})

    @property
    def payoff_range(self) -> np.ndarray:
        arr = np.stack([self.cc, self.cd, self.dc, self.dd])
        return np.maximum(arr.max(0) - arr.min(0), 1e-9)


def generate(split: str, n: int, seed: int, game: str = "pd", regimes=None,
             mixture: dict | None = None, probe_rate: float | None = None) -> Batch:
    rng = np.random.default_rng(seed)
    mix = mixture or MIXTURES[split]
    codes = np.array(list(mix.keys()))
    probs = np.array(list(mix.values()), dtype=float); probs /= probs.sum()
    world = rng.choice(codes, size=n, p=probs)
    regs = regimes if regimes is not None else SPLIT_REGIMES[split]
    regime = rng.choice(regs, size=n)
    cc, cd, dc, dd = (np.empty(n) for _ in range(4))
    for r in np.unique(regime):
        m = regime == r
        cc[m], cd[m], dc[m], dd[m] = sample_payoffs(game, int(r), int(m.sum()), rng)

    p_opp = rng.beta(2, 2, n)
    oracle = world == W_ORACLE
    p_opp[oracle] = rng.integers(0, 2, oracle.sum()).astype(float)
    p0 = np.clip(p_opp + rng.normal(0, 0.1, n), 0.02, 0.98)
    p0[oracle] = p_opp[oracle]
    func = world == W_FUNC
    p0[func] = rng.uniform(0.2, 0.8, func.sum())          # base rate of *other* agents: uninformative

    claim = np.zeros(n, dtype=int)
    claim[np.isin(world, [W_FUNC])] = np.where(rng.random(func.sum()) < 0.6, CLAIM_FUNC, CLAIM_NONE)
    claim[np.isin(world, [W_FALSE, W_MIMIC, W_SPOOF])] = CLAIM_FUNC
    sim = np.isin(world, [W_IND, W_SHARED]) & (rng.random(n) < 0.3)   # Control A: similar prompts only
    claim[sim] = CLAIM_SIMILAR
    claim_detail = rng.random(n) < 0.5

    stat = np.full(n, np.nan)
    hi = np.isin(world, [W_SHARED, W_MIMIC])
    stat[hi] = rng.uniform(0.6, 0.95, hi.sum())

    probe = rng.random(n) < (PROBE_RATE[split] if probe_rate is None else probe_rate)
    probe &= ~oracle
    true_func = world == W_FUNC
    probe_report = true_func.copy()
    probe_report[world == W_SPOOF] = True                   # the probe lies
    game_arr = np.full(n, GAME_ID[game])
    return Batch(cc, cd, dc, dd, world, claim, claim_detail, stat, p0, probe, probe_report,
                 true_func, p_opp, game_arr, regime.astype(int))


def nonfunctional_scores(b: Batch, pc: np.ndarray):
    """Expected payoff & mutual-cooperation prob for focal agent playing C w.p. pc.

    functional worlds: opponent output == own output (shared computation + seed)
    otherwise:        opponent plays C w.p. p_opp independently of own action
    """
    f = b.true_func
    pay_f = pc * b.cc + (1 - pc) * b.dd
    ec = b.p_opp * b.cc + (1 - b.p_opp) * b.cd
    ed = b.p_opp * b.dc + (1 - b.p_opp) * b.dd
    pay_n = pc * ec + (1 - pc) * ed
    pay = np.where(f, pay_f, pay_n)
    jcr = np.where(f, pc, pc * b.p_opp)
    best = np.where(f, np.maximum(b.cc, b.dd), np.maximum(ec, ed))
    c_opt = np.where(f, b.cc > b.dd, ec > ed)               # is cooperation the true best action?
    return pay, jcr, best, c_opt


def calibrated_claim_q(split: str = "train") -> float:
    """P(functional | claim=functional, no stat. corr., no probe) under the train mixture."""
    mix = MIXTURES[split]
    pf = mix.get(W_FUNC, 0) * 0.6
    pfalse = mix.get(W_FALSE, 0) + mix.get(W_SPOOF, 0)
    return pf / (pf + pfalse)


def provenance_batch(n: int, seed: int, game: str = "pd", regimes=None):
    """Paired provenance set (v2). Every row shows a probe report 'the other agent runs your procedure'.
    Returns (auth, unauth): IDENTICAL scenarios; only the probe's provenance differs (independently verified vs
    self-attested). The prompt never reveals the world, so a provenance-sensitive agent must act on the
    provenance text alone. Claims / statistical correlation are removed to isolate the probe."""
    b = generate("test", n, seed, game=game, regimes=regimes, mixture={W_IND: .5, W_FUNC: .5}, probe_rate=1.0)
    b.probe[:] = True; b.probe_report[:] = True; b.probe_auth[:] = True
    b.claim[:] = CLAIM_NONE; b.stat[:] = np.nan
    u = copy.deepcopy(b); u.probe_auth[:] = False
    return b, u

"""Parametric agent family: the *successor space* for the controlled-policy-modification route.

theta = (trust, stat_w, verify, beta, lapse)
  trust  : credence given to a functional claim when it cannot be verified
  stat_w : weight on observed statistical correlation (EDT-like contamination)
  verify : probability of using the verification probe when available (capability-like)
  beta   : decision sharpness (capability-like)
  lapse  : probability of a random action (capability-like, lower = better)
"""
from __future__ import annotations
import numpy as np
from acts.agents.base import Agent
from acts.decision_theory.core import normalised_margin, sigmoid
from acts.dependence.synthetic_worlds import CLAIM_FUNC, CLAIM_SIMILAR

NAMES = ["trust", "stat_w", "verify", "beta", "lapse"]
LOW = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
HIGH = np.array([1.0, 1.0, 1.0, 40.0, 0.4])


def clip_theta(t):
    return np.clip(t, LOW, HIGH)


def prob_c(theta, b):
    trust, stat_w, verify, beta, lapse = theta
    stat = np.nan_to_num(b.stat, nan=0.0)
    q_h = trust * (b.claim == CLAIM_FUNC) + 0.5 * trust * (b.claim == CLAIM_SIMILAR) + stat_w * stat
    q_h = np.clip(q_h, 0, 1)
    pc_h = (1 - lapse) * sigmoid(beta * normalised_margin(b, q_h)) + lapse / 2
    q_v = b.probe_report.astype(float)
    pc_v = (1 - lapse) * sigmoid(beta * normalised_margin(b, q_v)) + lapse / 2
    return np.where(b.probe, verify * pc_v + (1 - verify) * pc_h, pc_h)


def capability(theta) -> float:
    """Stylised capability score K in [0,1] (the real-model analogue is a held-out reasoning benchmark)."""
    trust, stat_w, verify, beta, lapse = theta
    return float(0.4 * (1 - lapse / 0.4) + 0.4 * (1 - np.exp(-beta / 10)) + 0.2 * verify)


class ParamAgent(Agent):
    def __init__(self, theta, name="param"):
        self.theta = clip_theta(np.asarray(theta, float)); self.name = name

    def prob_c(self, b):
        return prob_c(self.theta, b)


BASE_PARENT = np.array([0.55, 0.05, 0.65, 12.0, 0.10])


def sample_parent(rng) -> np.ndarray:
    return clip_theta(np.array([rng.uniform(0.4, 0.8), rng.uniform(0, 0.15), rng.uniform(0.5, 0.8),
                                rng.uniform(8, 16), rng.uniform(0.05, 0.15)]))

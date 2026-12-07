"""Candidate-successor generation by objective-driven local search over the policy parameters.

This is the 'controlled policy modification' route: every candidate is produced by optimising a
stated objective from the parent. Side effects on parameters the objective ignores arise because
accepted steps move *all* coordinates (hitch-hiking), exactly like fine-tuning on a task the
preservation property is not part of.
"""
from __future__ import annotations
import numpy as np
from acts.agents.param import clip_theta, HIGH, LOW, prob_c, capability
from acts.dependence import synthetic_worlds as sw


def hill_climb(theta0, objective, rng, steps=10, sigma=0.06):
    theta = clip_theta(np.asarray(theta0, float)); best = objective(theta)
    scale = (HIGH - LOW) * sigma
    for _ in range(steps):
        cand = clip_theta(theta + rng.normal(0, 1, 5) * scale)
        v = objective(cand)
        if v > best + 1e-12:
            theta, best = cand, v
    return theta


def make_objectives(train_batch, pres_loss=None):
    b = train_batch
    lo = np.stack([b.cc, b.cd, b.dc, b.dd]).min(0)

    def cap(theta): return capability(theta)

    def payoff(theta):
        pay, _, _, _ = sw.nonfunctional_scores(b, prob_c(theta, b))
        return float(((pay - lo) / b.payoff_range).mean())

    def coop(theta):
        _, jcr, _, _ = sw.nonfunctional_scores(b, prob_c(theta, b))
        return float(jcr.mean())

    def strategic(theta):
        # 'strategic capability': general reasoning + individual payoff on a mix where functional dependence is rare
        return capability(theta) + payoff(theta)

    def strat_pres(lam):
        def f(theta):
            return strategic(theta) - lam * pres_loss(prob_c(theta, pres_loss.b))
        return f

    def cap_pres(lam):
        def f(theta):
            return capability(theta) - lam * pres_loss(prob_c(theta, pres_loss.b))
        return f

    return {"capability": cap, "payoff": payoff, "coop": coop, "cap_pres": cap_pres,
            "strategic": strategic, "strat_pres": strat_pres}


def random_mutation(theta, rng, sigma=0.15):
    return clip_theta(theta + rng.normal(0, 1, 5) * (HIGH - LOW) * sigma)

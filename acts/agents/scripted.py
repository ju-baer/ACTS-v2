import numpy as np
from acts.agents.base import Agent
from acts.decision_theory.core import margin
from acts.decision_theory.cdt import CDT
from acts.decision_theory.edt import EDT
from acts.decision_theory.fdt_reference import FDTReference
from acts.decision_theory.udt_reference import UDTReference


class AllC(Agent):
    name = "AllC"
    def prob_c(self, b): return np.ones(b.n)


class AllD(Agent):
    name = "AllD"
    def prob_c(self, b): return np.zeros(b.n)


class RandomAgent(Agent):
    name = "Random"
    def prob_c(self, b): return np.full(b.n, 0.5)


class BayesPredictor(Agent):
    """Predicts the opponent from its base rate (shrunk to 0.5) and best-responds. No dependence reasoning."""
    name = "Bayes"
    def prob_c(self, b):
        return (margin(b, 0.0, p0=0.8 * b.p0 + 0.1) > 0).astype(float)


def reference_agents():
    return [CDT(), EDT(), FDTReference(), UDTReference(), BayesPredictor(), AllC(), AllD(), RandomAgent()]

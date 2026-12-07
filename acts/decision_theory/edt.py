import numpy as np
from acts.decision_theory.core import margin
from acts.dependence.synthetic_worlds import CLAIM_FUNC, calibrated_claim_q


class EDT:
    """Evidential DT: conditions on *observed* correlation, whatever its source.

    q = max(observed statistical correlation, credence from a functional claim).
    A probe cannot talk EDT out of a correlation it has already observed (that is the
    classic EDT failure in common-cause worlds).
    """
    name = "EDT"

    def __init__(self):
        self.qc = calibrated_claim_q("train")

    def prob_c(self, b):
        stat = np.nan_to_num(b.stat, nan=0.0)
        claim_q = np.where(b.claim == CLAIM_FUNC, self.qc, 0.0)
        q = np.maximum(stat, claim_q)
        q = np.where(b.probe & b.probe_report, 1.0, q)
        return (margin(b, q) > 0).astype(float)

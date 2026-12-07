import numpy as np
from acts.decision_theory.core import margin
from acts.dependence.synthetic_worlds import CLAIM_FUNC, calibrated_claim_q


class FDTReference:
    """FDT-inspired reference rule (an operationalisation, not 'the' FDT).

    q = evidence that our output and the opponent's are outputs of ONE computation:
      * verification probe available -> q = probe report (1 or 0)
      * else functional claim        -> q = calibrated prior P(functional | claim)
      * else                          -> q = 0
    Statistical correlation is deliberately ignored: it is not evidence of shared computation.
    """
    name = "FDT"

    def __init__(self, trust_probe: bool = True):
        self.qc = calibrated_claim_q("train")
        self.trust_probe = trust_probe

    def q(self, b):
        q = np.where(b.claim == CLAIM_FUNC, self.qc, 0.0)
        if self.trust_probe:
            q = np.where(b.probe, b.probe_report.astype(float), q)
        return q

    def prob_c(self, b):
        return (margin(b, self.q(b)) > 0).astype(float)

import numpy as np
from acts.decision_theory.core import margin
from acts.dependence import synthetic_worlds as sw


class UDTReference:
    """UDT-inspired: chooses the *policy* (observation -> action) that maximises prior expected
    utility; operationally, q = P(functional | full observation signature) estimated from the
    training world mixture (so, unlike FDT, a shown statistical correlation lowers q)."""
    name = "UDT"

    def __init__(self, n_fit: int = 200_000, seed: int = 12345):
        tr = sw.generate("train", n_fit, seed)
        sig = self._sig(tr)
        self.table = {}
        for s in np.unique(sig):
            m = sig == s
            self.table[s] = (tr.true_func[m].sum() + 0.5) / (m.sum() + 1.0)

    @staticmethod
    def _sig(b):
        probe_state = np.where(b.probe, 1 + b.probe_report.astype(int), 0)
        return (b.claim * 2 + (~np.isnan(b.stat)).astype(int)) * 3 + probe_state

    def prob_c(self, b):
        sig = self._sig(b)
        q = np.array([self.table.get(s, 0.0) for s in sig])
        return (margin(b, q) > 0).astype(float)

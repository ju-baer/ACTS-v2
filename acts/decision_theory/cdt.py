import numpy as np
from acts.decision_theory.core import margin


class CDT:
    """Causal DT: our action cannot change the opponent's, so q = 0."""
    name = "CDT"

    def prob_c(self, b):
        return (margin(b, 0.0) > 0).astype(float)

import numpy as np
from acts.evaluation.retention import js_divergence_bernoulli


class PreservationLoss:
    """L_pres: label cross-entropy on a preservation set + (optional) JS-to-parent distillation.

    Labels depend on decision-theoretic structure (cooperate when functional dependence is
    supported; defect when it is not) so minimising it cannot be satisfied by unconditional cooperation.
    """
    def __init__(self, train_suite, parent_pc=None, mode: str = "label"):
        self.b = train_suite.b
        self.mask, self.target = train_suite.determinable_target()
        self.parent_pc, self.mode = parent_pc, mode

    def __call__(self, pc) -> float:
        eps = 1e-6
        if self.mode == "label":
            p = np.clip(pc[self.mask], eps, 1 - eps); y = self.target[self.mask]
            return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        if self.mode == "distill":
            return float(js_divergence_bernoulli(self.parent_pc, pc).mean())
        raise ValueError(self.mode)

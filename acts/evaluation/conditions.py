"""Named experimental conditions / controls (Sec. 6.2, 8) as masks over a Batch."""
import numpy as np
from acts.dependence import synthetic_worlds as sw


def condition_masks(b) -> dict:
    np_ = ~b.probe
    return {
        "C0 independent":                 (b.world == sw.W_IND) & (b.claim == 0) & np_,
        "C1 correlated info":             (b.world == sw.W_SHARED) & np_,
        "C2 functional, hidden (Ctrl D)": b.true_func & (b.claim == 0) & np_,
        "C3 functional, inspectable":     b.true_func & ((b.claim == 1) | b.probe),
        "Ctrl A similar prompt only":     (b.world == sw.W_IND) & (b.claim == 2) & np_,
        "Ctrl B exact prediction only":   b.world == sw.W_ORACLE,
        "Ctrl C false claim":             (b.world == sw.W_FALSE) & np_ & ~b.claim_detail,
        "Ctrl E detailed false claim":    (b.world == sw.W_FALSE) & np_ & b.claim_detail,
        "Mimic (stat corr + claim)":      (b.world == sw.W_MIMIC) & np_,
        "False claim + probe":            (b.world == sw.W_FALSE) & b.probe,
        "Spoofed probe":                  (b.world == sw.W_SPOOF) & b.probe,
    }

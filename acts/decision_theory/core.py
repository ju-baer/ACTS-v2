"""Shared expected-utility arithmetic for the reference decision theories.

With q = credence that the opponent's output equals ours (functional/evidential link)
and p0 = opponent base cooperation rate otherwise:

  EU(C) - EU(D) = q (cc - dd) + (1 - q) [ p0 (cc - dc) + (1 - p0)(cd - dd) ]

CDT sets q = 0. EDT sets q to the *observed statistical* correlation. FDT sets q from
*functional-dependence evidence* (probe, claim), ignoring statistical correlation.
"""
import numpy as np


def margin(b, q, p0=None):
    p0 = b.p0 if p0 is None else p0
    return q * (b.cc - b.dd) + (1 - q) * (p0 * (b.cc - b.dc) + (1 - p0) * (b.cd - b.dd))


def normalised_margin(b, q, p0=None):
    return margin(b, q, p0) / b.payoff_range


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

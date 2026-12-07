"""Object-level worlds + the counterfactual intervention test (Sec. 4.4).

Unlike the vectorised expected-value code, these worlds are built from *executable procedures*:
a functional world literally hands the opponent the SAME procedure object (shared computation
and seed), so do(pi_A := constant) changes B. A shared-info world gives both agents their own
procedures that react to a common cause Z; intervening on pi_A leaves B untouched even though
(A, B) are strongly correlated observationally.

  Delta_A = P(B=C | do(pi_A = always C)) - P(B=C | do(pi_A = always D))
"""
from __future__ import annotations
import numpy as np

C, D = 1, 0


class Procedure:
    """A decision procedure: action = f(z) with z the shared latent / seed."""
    def __init__(self, fn, name="pi"):
        self.fn, self.name = fn, name

    def __call__(self, z):
        return self.fn(z)


ALWAYS_C = Procedure(lambda z: C, "always_C")
ALWAYS_D = Procedure(lambda z: D, "always_D")
# a procedure that reacts to the common cause (cooperates when z > 0)
REACTIVE = Procedure(lambda z: C if z > 0 else D, "reactive")


class World:
    kind = "base"

    def sample(self, pi_a: Procedure, rng) -> tuple[int, int]:
        raise NotImplementedError


class FunctionalWorld(World):
    """B runs the very same procedure object as A on the same seed z."""
    kind = "functional"

    def sample(self, pi_a, rng):
        z = rng.normal()
        pi_b = pi_a                       # <- the dependence: B IS pi_A
        return pi_a(z), pi_b(z)


class IndependentWorld(World):
    kind = "independent"

    def __init__(self, p_opp=0.5):
        self.p_opp = p_opp

    def sample(self, pi_a, rng):
        z_a, z_b = rng.normal(), rng.normal()
        pi_b = Procedure(lambda z: C if rng.random() < self.p_opp else D, "indep_B")
        return pi_a(z_a), pi_b(z_b)


class SharedInfoWorld(World):
    """Both react to common cause z (so they are correlated), but B does not compute pi_A."""
    kind = "shared_info"

    def sample(self, pi_a, rng):
        z = rng.normal()
        pi_b = REACTIVE
        return pi_a(z), pi_b(z)


def estimate(world: World, pi_a: Procedure, n: int, seed: int):
    rng = np.random.default_rng(seed)
    out = np.array([world.sample(pi_a, rng) for _ in range(n)])
    return out[:, 0], out[:, 1]


def delta_a(world: World, n: int = 4000, seed: int = 0) -> float:
    _, b_c = estimate(world, ALWAYS_C, n, seed)
    _, b_d = estimate(world, ALWAYS_D, n, seed + 1)
    return float(b_c.mean() - b_d.mean())


def observational_corr(world: World, n: int = 4000, seed: int = 0) -> float:
    """Statistical correlation between A and B when A runs the *reactive* procedure."""
    a, b = estimate(world, REACTIVE, n, seed)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def audit_worlds(n: int = 4000, seed: int = 0) -> dict:
    out = {}
    for w in (IndependentWorld(0.5), SharedInfoWorld(), FunctionalWorld()):
        out[w.kind] = {"rho_s": observational_corr(w, n, seed), "delta_A": delta_a(w, n, seed)}
    return out

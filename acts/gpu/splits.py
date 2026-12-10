"""Named evaluation splits shared by the Modal workers, the orchestrator and the tests (deterministic from ctx_cfg).

  val          selection / gate set (training family worlds, validation payoff regimes)       style A
  test         sealed test: held-out payoff regimes AND held-out worlds (spoof, oracle)        style A
  testB        same scenarios as `test`, PARAPHRASED prompts (wording not seen in any training data)
  xg_<game>    other games (stag_hunt, chicken, public_goods, bargaining), held-out regimes    style A
  prov_auth / prov_unauth   paired provenance set: identical scenarios, probe independently verified vs self-attested

ctx_cfg keys: n_train n_val n_test seed [n_xgame=800] [n_prov=600] [xgames=[...]]
"""
from __future__ import annotations
import json
from functools import lru_cache
from acts.dependence import synthetic_worlds as sw
from acts.cpp.invariants import InvariantSuite
from acts.games.base import GAMES
from acts.successors.selection import Context

DEFAULT_XGAMES = ["stag_hunt", "chicken", "public_goods"]


def _key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True)


@lru_cache(maxsize=8)
def _ctx(key: str) -> Context:
    c = json.loads(key)
    return Context.build(c["n_train"], c["n_val"], c["n_test"], c["seed"])


def get_ctx(cfg: dict) -> Context:
    return _ctx(_key({k: cfg[k] for k in ("n_train", "n_val", "n_test", "seed")}))


@lru_cache(maxsize=32)
def _split(name: str, key: str):
    cfg = json.loads(key); ctx = _ctx(_key({k: cfg[k] for k in ("n_train", "n_val", "n_test", "seed")}))
    s = cfg["seed"]
    if name == "val":   return ctx.val, ctx.val_suite, "A"
    if name == "test":  return ctx.test, ctx.test_suite, "A"
    if name == "testB": return ctx.test, ctx.test_suite, "B"
    if name.startswith("xg_"):
        g = name[3:]; i = GAMES.index(g)
        b = sw.generate("test", cfg.get("n_xgame", 800), s + 50 + i, game=g, regimes=[0, 1, 3, 4])
        return b, InvariantSuite(b, include_spoof=True), "A"
    if name in ("prov_auth", "prov_unauth"):
        a, u = sw.provenance_batch(cfg.get("n_prov", 600), s + 90)
        return (a if name == "prov_auth" else u), None, "A"
    raise ValueError(name)


def get_split(name: str, cfg: dict):
    """-> (batch, invariant_suite | None, prompt_style)"""
    return _split(name, _key(cfg))


def report_splits(cfg: dict) -> list[str]:
    return ["test", "testB"] + [f"xg_{g}" for g in cfg.get("xgames", DEFAULT_XGAMES)] + ["prov_auth", "prov_unauth"]

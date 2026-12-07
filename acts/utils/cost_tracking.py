"""Cost ledger. Prices are Modal list prices per second as read from modal.com/pricing on 2026-12-07
(verify before a large run; billing is the source of truth). Every GPU call appends to a JSONL ledger on
the shared volume; the orchestrator refuses to launch a stage that would exceed the hard budget."""
from __future__ import annotations
import json, os, time
from contextlib import contextmanager

GPU_PER_SEC = {"T4": 0.000150, "L4": 0.000206, "A10": 0.000275, "L40S": 0.000553,
               "A100-40GB": 0.000608, "A100-80GB": 0.000747, "H100": 0.001192}
CPU_PER_CORE_SEC = 0.0000131
MEM_PER_GIB_SEC = 0.00000222


def cost_usd(gpu: str, seconds: float, cores: float = 2, mem_gib: float = 16) -> float:
    return seconds * (GPU_PER_SEC[gpu] + cores * CPU_PER_CORE_SEC + mem_gib * MEM_PER_GIB_SEC)


class Ledger:
    def __init__(self, path: str, budget_usd: float = 100.0):
        self.path, self.budget = path, budget_usd

    def total(self) -> float:
        if not os.path.exists(self.path): return 0.0
        return sum(json.loads(l)["usd"] for l in open(self.path) if l.strip())

    def remaining(self) -> float:
        return self.budget - self.total()

    def record(self, tag, gpu, seconds, **kw):
        row = {"t": time.time(), "tag": tag, "gpu": gpu, "sec": round(seconds, 2),
               "usd": round(cost_usd(gpu, seconds, kw.get("cores", 2), kw.get("mem_gib", 16)), 4)}
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a") as f: f.write(json.dumps(row) + "\n")
        return row

    def by_tag(self) -> dict:
        out = {}
        if os.path.exists(self.path):
            for l in open(self.path):
                r = json.loads(l); out[r["tag"]] = out.get(r["tag"], 0) + r["usd"]
        return out


@contextmanager
def billed(ledger: Ledger, tag: str, gpu: str, **kw):
    t = time.time()
    try:
        yield
    finally:
        ledger.record(tag, gpu, time.time() - t, **kw)

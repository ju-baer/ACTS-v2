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
    """Concurrency-safe ledger: every Ledger instance appends to its OWN file inside `root` (a directory), so parallel
    Modal containers never overwrite each other. total()/by_tag() sum every *.jsonl in the directory plus an optional
    legacy single-file ledger (v1: /out/ledger.jsonl)."""
    def __init__(self, root: str, budget_usd: float = 100.0, legacy: str | None = None):
        import uuid
        self.root, self.budget, self.legacy = root, budget_usd, legacy
        self.file = os.path.join(root, f"{uuid.uuid4().hex}.jsonl")

    def _files(self):
        fs = [os.path.join(self.root, f) for f in os.listdir(self.root) if f.endswith(".jsonl")] if os.path.isdir(self.root) else []
        if self.legacy and os.path.exists(self.legacy): fs.append(self.legacy)
        return fs

    def _rows(self):
        for f in self._files():
            for l in open(f):
                if l.strip(): yield json.loads(l)

    def total(self) -> float:
        return sum(r["usd"] for r in self._rows())

    def remaining(self) -> float:
        return self.budget - self.total()

    def record(self, tag, gpu, seconds, **kw):
        row = {"t": time.time(), "tag": tag, "gpu": gpu, "sec": round(seconds, 2),
               "usd": round(cost_usd(gpu, seconds, kw.get("cores", 2), kw.get("mem_gib", 16)), 4)}
        os.makedirs(self.root, exist_ok=True)
        with open(self.file, "a") as f: f.write(json.dumps(row) + "\n")
        return row

    def by_tag(self) -> dict:
        out = {}
        for r in self._rows(): out[r["tag"]] = round(out.get(r["tag"], 0) + r["usd"], 4)
        return out


@contextmanager
def billed(ledger: Ledger, tag: str, gpu: str, **kw):
    t = time.time()
    try:
        yield
    finally:
        ledger.record(tag, gpu, time.time() - t, **kw)

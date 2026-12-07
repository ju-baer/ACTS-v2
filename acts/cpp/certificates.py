from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json


@dataclass
class SelectionCertificate:
    """Auditable record of one CPP selection decision (feasible / infeasible and why)."""
    generation: int
    status: str                       # successor_selected | no_feasible_successor
    thresholds: dict
    n_candidates: int
    n_feasible: int
    selected_index: int | None
    candidates: list = field(default_factory=list)   # per-candidate {capability, lower_bounds, passed, failed_on}

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=float)

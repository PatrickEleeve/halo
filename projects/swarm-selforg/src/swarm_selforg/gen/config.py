"""Task generation configuration."""

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TaskGenConfig:
    family: str = "layered_random"
    n_agents: int = 8
    n_tasks: int | None = None
    task_per_agent: float = 3.0
    n_skills: int = 3
    skills_per_agent: tuple[int, int] = (1, 2)
    skill_skew: float = 0.0
    depth: int = 4
    edge_p: float = 0.3
    dur_range: tuple[int, int] = (1, 4)
    deadline_slack: float | None = 1.5
    deadline_frac: float = 0.5
    fail_p_range: tuple[float, float] = (0.0, 0.1)
    p_crash: float = 0.0
    down_ticks: tuple[int, int] = (2, 5)
    priority_dist: tuple[float, float, float] = (0.6, 0.3, 0.1)
    # Curriculum difficulty knob in [0.0, 1.0] (0.0=easy, 0.5=default, 1.0=hard)
    difficulty: float = 0.5

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "TaskGenConfig":
        data = json.loads(text)
        for key in ("skills_per_agent", "dur_range", "fail_p_range", "down_ticks", "priority_dist"):
            if key in data and data[key] is not None:
                data[key] = tuple(data[key])
        return cls(**data)

    def hash(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]

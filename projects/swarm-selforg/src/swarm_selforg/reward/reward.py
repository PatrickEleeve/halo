"""Global and focal rewards computed only from EventLog rows."""

from __future__ import annotations

import math
from dataclasses import dataclass

from swarm_selforg.core.types import RewardConfig

from .metrics import Metrics, compute_metrics


@dataclass
class Score:
    G: float
    C: float
    M: float
    X: float
    D: float
    S: dict[str, float]
    metrics: Metrics
    end_reason: str | None = None


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def score_events(events: list[dict], cfg: RewardConfig | None = None) -> Score:
    cfg = cfg or RewardConfig()
    m = compute_metrics(events)
    x = clip(m.conflict_rate, 0.0, 1.0)
    g = cfg.completion * m.completion + cfg.makespan * m.makespan + cfg.deadline * m.deadline_score + cfg.conflict * (1 - x)
    g = clip(g, 0.0, 1.0)
    shaping: dict[str, float] = {}
    agents = set(m.done_by) | set(m.denied_by) | set(m.parse_errors_by) | set(m.messages_by)
    for agent in sorted(agents):
        ticks_alive = max(1, m.ticks_alive.get(agent, 0))
        msg_free = math.ceil(0.25 * ticks_alive)
        value = (
            cfg.done_bonus * m.done_by.get(agent, 0)
            - cfg.denied_penalty * m.denied_by.get(agent, 0)
            - cfg.parse_penalty * m.parse_errors_by.get(agent, 0)
            - cfg.msg_penalty * max(0, m.messages_by.get(agent, 0) - msg_free)
        )
        shaping[agent] = clip(value, -cfg.shaping_clip, cfg.shaping_clip)
    end_reason = None
    for row in reversed(events):
        if row.get("type") == "tick_end":
            end_reason = row.get("end_reason")
            break
    return Score(G=g, C=m.completion, M=m.makespan, X=x, D=m.deadline_score, S=shaping, metrics=m, end_reason=end_reason)


def focal_reward(score: Score, focal: str) -> float:
    return score.G + score.S.get(focal, 0.0)

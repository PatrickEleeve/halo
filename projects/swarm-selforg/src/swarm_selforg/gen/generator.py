"""Deterministic scenario generator."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from typing import Any

from swarm_selforg.core.rng import rng
from swarm_selforg.core.types import AgentState, Task, TaskState

from .config import TaskGenConfig
from .families import ALL_FAMILIES


@dataclass
class Scenario:
    seed: int
    cfg: TaskGenConfig
    tasks: dict[str, Task]
    agents: dict[str, AgentState]
    failure_schedule: dict[int, list[dict[str, Any]]]
    critical_path: int
    work_total: int
    lb_makespan: int
    earliest_finish: dict[str, int]
    max_ticks_auto: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "cfg": json.loads(self.cfg.to_json()),
            "tasks": [
                {
                    "id": t.id,
                    "skill": t.skill,
                    "duration": t.duration,
                    "deps": list(t.deps),
                    "deadline": t.deadline,
                    "priority": t.priority,
                    "fail_p": t.fail_p,
                    "state": t.state.value,
                }
                for t in self.tasks.values()
            ],
            "agents": [
                {
                    "id": a.id,
                    "skills": sorted(a.skills),
                    **({"ceiling": sorted(a.ceiling)} if a.ceiling is not None else {}),
                }
                for a in self.agents.values()
            ],
            "failure_schedule": {str(k): v for k, v in sorted(self.failure_schedule.items())},
            "critical_path": self.critical_path,
            "work_total": self.work_total,
            "lb_makespan": self.lb_makespan,
            "earliest_finish": self.earliest_finish,
            "max_ticks_auto": self.max_ticks_auto,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        cfg_data = dict(data["cfg"])
        for key in ("skills_per_agent", "dur_range", "fail_p_range", "down_ticks", "priority_dist"):
            cfg_data[key] = tuple(cfg_data[key])
        cfg = TaskGenConfig(**cfg_data)
        tasks = {}
        for row in data["tasks"]:
            tasks[row["id"]] = Task(
                id=row["id"],
                skill=row["skill"],
                duration=row["duration"],
                deps=tuple(row["deps"]),
                deadline=row["deadline"],
                priority=row["priority"],
                fail_p=row["fail_p"],
                state=TaskState(row.get("state", "blocked")),
            )
        agents = {
            row["id"]: AgentState(
                id=row["id"],
                skills=frozenset(row["skills"]),
                ceiling=frozenset(row["ceiling"]) if row.get("ceiling") is not None else None,
            )
            for row in data["agents"]
        }
        return cls(
            seed=int(data["seed"]),
            cfg=cfg,
            tasks=tasks,
            agents=agents,
            failure_schedule={int(k): v for k, v in data.get("failure_schedule", {}).items()},
            critical_path=int(data["critical_path"]),
            work_total=int(data["work_total"]),
            lb_makespan=int(data["lb_makespan"]),
            earliest_finish={k: int(v) for k, v in data["earliest_finish"].items()},
            max_ticks_auto=int(data["max_ticks_auto"]),
        )

    @classmethod
    def from_json(cls, text: str) -> Scenario:
        return cls.from_dict(json.loads(text))


def _layers_for(family: str, n: int, depth: int, rand: random.Random) -> list[int]:
    depth = max(1, depth)
    if family == "pipeline":
        return [i % depth for i in range(n)]
    if family == "fanout_fanin":
        if n == 1:
            return [0]
        if n == 2:
            return [0, depth - 1]
        middle_depth = max(2, depth)
        layers = [0]
        for _ in range(n - 2):
            layers.append(rand.randint(1, middle_depth - 2))
        layers.append(middle_depth - 1)
        return layers
    if family == "diamond_mesh":
        return [i % max(2, depth) for i in range(n)]
    if family == "long_chain":
        chain_len = max(depth, min(n, max(1, n // 2)))
        return [i if i < chain_len else rand.randint(1, chain_len - 1) for i in range(n)]
    if family == "bursty":
        batch = max(1, math.ceil(n / max(1, depth)))
        return [min(depth - 1, i // batch) for i in range(n)]
    return [i % depth for i in range(n)]


def _build_structure(cfg: TaskGenConfig, seed: int) -> tuple[list[str], list[tuple[str, ...]]]:
    n = cfg.n_tasks or max(1, round(cfg.task_per_agent * cfg.n_agents))
    n = max(1, int(n))
    rand = rng(seed, "dag")
    ids = [f"T{i:03d}" for i in range(n)]
    layers = _layers_for(cfg.family, n, max(1, cfg.depth), rand)
    deps: list[list[str]] = [[] for _ in ids]

    for i, layer in enumerate(layers):
        if layer == 0:
            continue
        candidates = [j for j in range(i) if layers[j] < layer]
        if not candidates:
            continue
        if cfg.family == "pipeline":
            same_chain = [j for j in candidates if j % max(1, cfg.depth) == layer - 1]
            if same_chain:
                deps[i].append(ids[same_chain[-1]])
            continue
        if cfg.family == "long_chain" and i < max(cfg.depth, min(n, max(1, n // 2))):
            deps[i].append(ids[i - 1])
            continue
        # Scale-invariant bounded fan-in: per-task dependency count stays O(1) regardless of N,
        # so layered_random / diamond_mesh / scarce_cap keep constant per-agent load from N=8 to N=1024.
        prev_layer = [j for j in candidates if layers[j] == layer - 1]
        pool = prev_layer or candidates
        if cfg.family == "diamond_mesh":
            max_deps = 2 if cfg.difficulty < 0.7 else 3
            k_deps = min(len(pool), rand.randint(1, max_deps))
        elif cfg.family == "bursty":
            k_deps = min(len(pool), 2 if cfg.difficulty >= 0.5 else 1)
        else:
            # layered_random / fanout_fanin / scarce_cap / skill_scarce
            max_deps = 1 if cfg.difficulty <= 0.25 else (2 if cfg.difficulty <= 0.75 else 3)
            k_deps = min(len(pool), 1 if rand.random() > cfg.edge_p else rand.randint(1, max_deps))
        for j in sorted(rand.sample(pool, k_deps)):
            deps[i].append(ids[j])
    return ids, [tuple(d) for d in deps]


def _weighted_skill(rand: random.Random, n_skills: int, skew: float) -> str:
    if skew <= 0:
        return f"s{rand.randrange(n_skills)}"
    weights = [(i + 1) ** -skew for i in range(n_skills)]
    total = sum(weights)
    x = rand.random() * total
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w
        if x <= acc:
            return f"s{i}"
    return f"s{n_skills - 1}"


def generate(cfg: TaskGenConfig | None = None, seed: int = 0) -> Scenario:
    cfg = cfg or TaskGenConfig()
    if cfg.family not in ALL_FAMILIES:
        raise ValueError(f"unknown family: {cfg.family}")
    if cfg.n_agents < 1 or cfg.n_skills < 1:
        raise ValueError("n_agents and n_skills must be positive")

    ids, dep_rows = _build_structure(cfg, seed)

    skill_rand = rng(seed, "skills")
    agents: dict[str, AgentState] = {}
    lo, hi = cfg.skills_per_agent
    lo = max(1, min(lo, cfg.n_skills))
    hi = max(lo, min(hi, cfg.n_skills))
    for i in range(cfg.n_agents):
        count = skill_rand.randint(lo, hi)
        skills = {f"s{x}" for x in sorted(skill_rand.sample(range(cfg.n_skills), count))}
        agents[f"A{i:02d}"] = AgentState(id=f"A{i:02d}", skills=frozenset(skills))

    if cfg.family in ("skill_scarce", "scarce_cap"):
        scarce = "s0"
        # Fixed scarcity ratio across N (1 holder at N=4..8, ~20-25% at larger N for scarce_cap)
        if cfg.family == "skill_scarce":
            n_holders = 1
        else:
            ratio = max(0.10, 0.30 - 0.15 * cfg.difficulty)
            n_holders = max(1, round(cfg.n_agents * ratio))
        holder_ids = {f"A{i:02d}" for i in range(n_holders)}
        for aid, agent in agents.items():
            if aid in holder_ids:
                agent.skills = frozenset(set(agent.skills) | {scarce})
            else:
                reduced = frozenset(s for s in agent.skills if s != scarce)
                agent.skills = reduced or (frozenset({"s1"}) if cfg.n_skills > 1 else frozenset({scarce}))

    dur_rand = rng(seed, "dur")
    pri_rand = rng(seed, "priority")
    skills_for_tasks: list[str] = []
    scarce_frac = 0.40 if cfg.family == "scarce_cap" else 0.35
    for _ in ids:
        if cfg.family in ("skill_scarce", "scarce_cap") and skill_rand.random() < scarce_frac:
            skills_for_tasks.append("s0")
        else:
            skills_for_tasks.append(_weighted_skill(skill_rand, cfg.n_skills, cfg.skill_skew))

    # Feasibility is a generator invariant: every used skill has at least one agent.
    used = set(skills_for_tasks)
    for skill in sorted(used):
        if not any(skill in a.skills for a in agents.values()):
            first = agents["A00"]
            first.skills = frozenset(set(first.skills) | {skill})

    dlo, dhi = cfg.dur_range
    durations = [dur_rand.randint(max(1, dlo), max(1, dhi)) for _ in ids]
    priorities: list[int] = []
    p1, p2, _p3 = cfg.priority_dist
    for _ in ids:
        x = pri_rand.random()
        priorities.append(1 if x < p1 else 2 if x < p1 + p2 else 3)

    tasks: dict[str, Task] = {}
    for i, tid in enumerate(ids):
        tasks[tid] = Task(
            id=tid,
            skill=skills_for_tasks[i],
            duration=durations[i],
            deps=dep_rows[i],
            deadline=None,
            priority=priorities[i],
            state=TaskState.OPEN if not dep_rows[i] else TaskState.BLOCKED,
        )

    earliest: dict[str, int] = {}
    critical_path = 0
    for tid in ids:
        task = tasks[tid]
        start = max((earliest[d] for d in task.deps), default=0)
        # Account for v2 claim + duration*work + complete ticks
        earliest[tid] = start + task.duration + 2
        critical_path = max(critical_path, earliest[tid])
    work_total = sum(t.duration + 2 for t in tasks.values())
    lb_makespan = max(critical_path, math.ceil(work_total / cfg.n_agents))
    max_ticks_auto = math.ceil(2.5 * lb_makespan) + 5

    if cfg.deadline_slack is not None and cfg.deadline_frac > 0:
        deadline_rand = rng(seed, "deadline")
        eff_slack = max(1.2, cfg.deadline_slack * (1.8 - 0.6 * cfg.difficulty))
        for task in tasks.values():
            if deadline_rand.random() < cfg.deadline_frac:
                task.deadline = max(task.duration + 3, math.ceil(eff_slack * earliest[task.id]))

    fail_rand = rng(seed, "fail")
    flo, fhi = cfg.fail_p_range
    for task in tasks.values():
        task.fail_p = fail_rand.uniform(max(0.0, flo), max(0.0, fhi))

    failure_schedule: dict[int, list[dict[str, Any]]] = {}
    if cfg.p_crash > 0:
        crash_rand = rng(seed, "crash")
        dlo, dhi = cfg.down_ticks
        for tick in range(max_ticks_auto + 2):
            for agent in agents.values():
                if crash_rand.random() < cfg.p_crash:
                    failure_schedule.setdefault(tick, []).append(
                        {"agent": agent.id, "down_ticks": crash_rand.randint(max(1, dlo), max(1, dhi))}
                    )

    return Scenario(
        seed=seed,
        cfg=cfg,
        tasks=tasks,
        agents=agents,
        failure_schedule=failure_schedule,
        critical_path=critical_path,
        work_total=work_total,
        lb_makespan=lb_makespan,
        earliest_finish=earliest,
        max_ticks_auto=max_ticks_auto,
    )

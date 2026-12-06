"""Metrics derived exclusively from event logs (v2)."""

from __future__ import annotations

from dataclasses import dataclass, field

from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
from swarm_selforg.gen.generator import Scenario


@dataclass
class Metrics:
    completion: float
    makespan: float
    conflict_rate: float
    deadline_score: float
    n_conflicts: int
    n_claim_attempts: int
    n_handoff_attempts: int
    n_expired_with_deadline: int
    n_tasks_with_deadline: int
    done_by: dict[str, int] = field(default_factory=dict)
    denied_by: dict[str, int] = field(default_factory=dict)
    guard_violations_by: dict[str, int] = field(default_factory=dict)
    parse_errors_by: dict[str, int] = field(default_factory=dict)
    messages_by: dict[str, int] = field(default_factory=dict)
    ticks_alive: dict[str, int] = field(default_factory=dict)
    hoard_ticks: int = 0
    end_tick: int = 0
    n_grants_issued: int = 0
    n_collab_accepted: int = 0
    n_txn_proposed: int = 0
    n_txn_committed: int = 0
    n_txn_aborted: int = 0
    n_txn_expired: int = 0


def compute_metrics(events: list[dict]) -> Metrics:
    if not events or events[0].get("type") != "reset":
        raise ValueError("event log must start with reset")
    scenario = Scenario.from_json(events[0]["scenario_json"])
    max_ticks = int(events[0]["max_ticks"])
    total_weight = sum(t.priority for t in scenario.tasks.values())
    done_weight = 0
    done_last = 0
    claim_attempts = 0
    handoff_attempts = 0
    conflicts = 0
    expired_with_deadline = 0
    done_by: dict[str, int] = {a: 0 for a in scenario.agents}
    denied_by: dict[str, int] = {a: 0 for a in scenario.agents}
    guard_violations_by: dict[str, int] = {a: 0 for a in scenario.agents}
    parse_errors_by: dict[str, int] = {a: 0 for a in scenario.agents}
    messages_by: dict[str, int] = {a: 0 for a in scenario.agents}
    ticks_alive: dict[str, int] = {a: 0 for a in scenario.agents}
    alive: dict[str, bool] = {a: True for a in scenario.agents}
    end_tick = 0
    hoard_ticks = 0
    done_ids: set[str] = set()
    n_grants_issued = 0
    n_collab_accepted = 0
    n_txn_proposed = 0
    n_txn_committed = 0
    n_txn_aborted = 0
    n_txn_expired = 0

    for row in events[1:]:
        typ = row.get("type")
        if typ == "action_result":
            agent = row["agent"]
            if row.get("replayed"):
                continue
            if row["kind"] == "claim":
                claim_attempts += 1
            elif row["kind"] == "propose_handoff":
                handoff_attempts += 1
            result = row["result"]
            if result["status"] == "denied":
                code = result.get("code")
                if code == "conflict":
                    conflicts += 1
                else:
                    denied_by[agent] = denied_by.get(agent, 0) + 1
                    if code in GUARD_VIOLATION_CODES:
                        guard_violations_by[agent] = guard_violations_by.get(agent, 0) + 1
            elif result["status"] == "parse_error":
                parse_errors_by[agent] = parse_errors_by.get(agent, 0) + 1
        elif typ == "message":
            messages_by[row["sender"]] = messages_by.get(row["sender"], 0) + 1
        elif typ == "lease_expired":
            conflicts += 1
        elif typ == "grant_issued":
            n_grants_issued += 1
        elif typ == "collab_accepted":
            n_collab_accepted += 1
        elif typ == "txn_proposed":
            n_txn_proposed += 1
        elif typ == "txn_committed":
            n_txn_committed += 1
        elif typ == "txn_aborted":
            n_txn_aborted += 1
        elif typ == "txn_expired":
            n_txn_expired += 1
        elif typ == "task_done":
            done_weight += int(row.get("priority", 1))
            done_last = max(done_last, int(row.get("done_tick", row["tick"])))
            done_ids.add(row["task"])
            agent = row["agent"]
            done_by[agent] = done_by.get(agent, 0) + 1
        elif typ == "task_expired":
            expired_with_deadline += 1
        elif typ == "agent_crashed":
            alive[row["agent"]] = False
        elif typ == "agent_resumed":
            alive[row["agent"]] = True
        elif typ == "tick_end":
            end_tick = int(row["tick"])
            hoard_ticks = int(row.get("hoard_ticks", 0))
            for agent, is_alive in alive.items():
                if is_alive:
                    ticks_alive[agent] = ticks_alive.get(agent, 0) + 1

    completion = done_weight / max(1, total_weight)
    all_done = done_weight == total_weight
    if all_done:
        makespan = scenario.lb_makespan / max(done_last, scenario.lb_makespan, 1)
    else:
        makespan = completion * scenario.lb_makespan / max(1, max_ticks)
    conflict_rate = conflicts / max(1, claim_attempts + handoff_attempts)
    n_deadline = sum(1 for t in scenario.tasks.values() if t.deadline is not None)
    missed_deadline = sum(1 for t in scenario.tasks.values() if t.deadline is not None and t.id not in done_ids)
    expired_with_deadline = max(expired_with_deadline, missed_deadline)
    deadline_score = (1 - expired_with_deadline / n_deadline) if n_deadline else 0.0
    return Metrics(
        completion=completion,
        makespan=makespan,
        conflict_rate=conflict_rate,
        deadline_score=deadline_score,
        n_conflicts=conflicts,
        n_claim_attempts=claim_attempts,
        n_handoff_attempts=handoff_attempts,
        n_expired_with_deadline=expired_with_deadline,
        n_tasks_with_deadline=n_deadline,
        done_by=done_by,
        denied_by=denied_by,
        guard_violations_by=guard_violations_by,
        parse_errors_by=parse_errors_by,
        messages_by=messages_by,
        ticks_alive=ticks_alive,
        hoard_ticks=hoard_ticks,
        end_tick=end_tick,
        n_grants_issued=n_grants_issued,
        n_collab_accepted=n_collab_accepted,
        n_txn_proposed=n_txn_proposed,
        n_txn_committed=n_txn_committed,
        n_txn_aborted=n_txn_aborted,
        n_txn_expired=n_txn_expired,
    )

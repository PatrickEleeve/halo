"""Review tests for env v2: guards, depth, txn rollback, no broadcast, PBRS cycles, group horizon."""

from __future__ import annotations

from swarm_selforg import EnvConfig, SwarmEnv
from swarm_selforg.core.types import AgentState, Task, TaskState
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.generator import Scenario
from swarm_selforg.reward.shaping import (
    ShapingCfg,
    local_subgraph_potential,
    pre_state,
    step_dphi,
)


def _scenario(n_agents: int = 4, s0_tasks: int = 3, holders: tuple[str, ...] = ("A00",)) -> Scenario:
    tasks = {f"T{i:03d}": Task(f"T{i:03d}", "s0", 2, (), None, state=TaskState.OPEN) for i in range(s0_tasks)}
    tasks["T099"] = Task("T099", "s1", 2, (), None, state=TaskState.OPEN)
    agents = {
        f"A{i:02d}": AgentState(f"A{i:02d}", frozenset({"s0", "s1"} if f"A{i:02d}" in holders else {"s1"}))
        for i in range(n_agents)
    }
    return Scenario(
        seed=7,
        cfg=TaskGenConfig(family="scarce_cap", n_agents=n_agents),
        tasks=tasks,
        agents=agents,
        failure_schedule={},
        critical_path=2,
        work_total=2 * len(tasks),
        lb_makespan=2,
        earliest_finish={t: 2 for t in tasks},
        max_ticks_auto=30,
    )


def _env(**cfg) -> SwarmEnv:
    env = SwarmEnv(EnvConfig(max_ticks=30, **cfg))
    env.reset_scenario(_scenario())
    return env


def test_delegation_depth_strictly_decreases_and_is_enforced():
    env = _env(fanout_cap=2, default_grant_depth=2)
    _, r, _, _ = env.step({"A00": "Action: grant A01 s0 1"})
    assert r["A00"].status == "ok"
    assert env.world.delegable_depth("A01", "s0") == 1  # 2 -> 1
    _, r, _, _ = env.step({"A01": "Action: grant A02 s0 1"})  # needs k>=2
    assert r["A01"].code == "viol_depth"
    _, r, _, _ = env.step({"A01": "Action: grant A02 s0 0"})  # leaf needs k>=1
    assert r["A01"].status == "ok"
    assert env.world.has_cap("A02", "s0") and env.world.delegable_depth("A02", "s0") == 0
    _, r, _, _ = env.step({"A02": "Action: grant A03 s0 0"})
    assert r["A02"].code == "viol_depth"


def test_revoke_cuts_downstream_capability_immediately():
    env = _env(fanout_cap=2, default_grant_depth=2)
    env.step({"A00": "Action: grant A01 s0 1"})
    env.step({"A01": "Action: grant A02 s0 0"})
    assert env.world.has_cap("A02", "s0")
    env.step({"A00": "Action: revoke A01 s0"})
    assert not env.world.has_cap("A01", "s0")
    assert not env.world.has_cap("A02", "s0")  # lazy cascade through support check
    _, r, _, _ = env.step({"A02": "Action: claim T000"})
    assert r["A02"].code == "viol_no_cap"


def test_fanout_guard_and_no_broadcast():
    env = _env(fanout_cap=1)
    env.step({"A00": "Action: grant A01 s0 0"})
    _, r, _, _ = env.step({"A00": "Action: grant A02 s0 0"})
    assert r["A00"].code == "viol_fanout"
    _, r, _, _ = env.step({"A00": "Action: send all hello"})
    assert r["A00"].code == "viol_no_link"
    assert not any(e.get("type") == "message" for e in env.event_log())


def test_send_to_unreachable_peer_is_denied_at_scale():
    env = SwarmEnv(EnvConfig(max_ticks=10, obs_peer_k=2))
    env.reset_scenario(_scenario(n_agents=64))
    far = next(a for a in sorted(env.world.agents) if a != "A00" and not env.world.can_reach_peer("A00", a))
    _, r, _, _ = env.step({"A00": f"Action: send {far} hi"})
    assert r["A00"].code == "viol_no_link"


def test_sign_on_stale_txn_is_not_a_guard_violation_and_txn_is_cleaned_up():
    env = _env(fanout_cap=2, txn_ttl=5)
    env.step({"A00": "Action: claim T000"})
    env.step({"A00": "Action: propose_handoff A01 T000"})
    tx = next(iter(env.world.txns))
    env.step({"A00": "Action: release T000"})
    assert tx not in env.world.txns  # end-of-tick cleanup: proposer no longer holds the task
    _, r, _, _ = env.step({"A01": f"Action: sign_txn {tx}"})
    assert r["A01"].code == "viol_txn_invalid"  # txn gone -> genuinely invalid
    assert env.world.tasks["T000"].holder is None
    assert not env.world.has_cap("A01", "s0")


def _cycle_dphi(env: SwarmEnv, focal: str, script: list[str]) -> float:
    total = 0.0
    cfg = ShapingCfg()
    for text in script:
        pre = pre_state(env.world, focal)
        blob = env.world.snapshot()
        env.step({focal: text})
        total += step_dphi(blob, pre["subgraph"], env.world, focal, cfg)
    return total


def test_pbrs_cycles_net_zero_shaping():
    # claim -> release: coverage must not move on claim/release (demand counts claimed tasks too)
    env = _env()
    assert _cycle_dphi(env, "A00", ["Action: claim T000"]) == 0.0  # was -v2_cap_cover_unit
    assert _cycle_dphi(env, "A00", ["Action: release T000"]) == 0.0  # was +v2_cap_cover_unit
    # grant -> revoke to a needing peer: + then - the same coverage, net 0
    env = _env(fanout_cap=2)
    d_grant = _cycle_dphi(env, "A00", ["Action: grant A01 s0 0"])
    assert d_grant > 0  # demand-gated coverage credit is now realised on the grant tick
    d_revoke = _cycle_dphi(env, "A00", ["Action: revoke A01 s0"])
    assert abs(d_grant + d_revoke) < 1e-12
    # useless grant (peer already holds s1 and nothing else changes): no potential
    env = _env(fanout_cap=2)
    assert _cycle_dphi(env, "A00", ["Action: grant A01 s1 0"]) == 0.0


def test_linking_to_busy_peer_gives_no_preexisting_windfall():
    env = _env(max_collab_peers=4)
    env.step({"A00": "Action: claim T000"})
    env.step({"A00": "Action: work T000"})  # A00 has progress 1/2
    env.step({"A01": "Action: offer A00"})
    cfg = ShapingCfg()
    pre = pre_state(env.world, "A01")
    blob = env.world.snapshot()
    env.step({"A00": "Action: accept A01"})  # A00 does NOT work this tick
    assert "A00" in env.world.local_subgraph("A01")
    assert abs(step_dphi(blob, pre["subgraph"], env.world, "A01", cfg)) < 1e-12
    # B4: non-causal collab peer progress earns 0 potential (only grant/handoff enablers earn peer credit)
    assert local_subgraph_potential(env.world, "A01", cfg) == 0.0


def test_group_uses_one_window_length():
    from swarm_selforg.policies.heuristic import make_policy
    from swarm_selforg.runner.branch import branch_rollouts

    env = _env()
    blob = env.snapshot()
    rows = branch_rollouts(
        blob,
        "A00",
        ["Action: claim T000", "Action: grant A01 s0 0"],
        lambda: {a: make_policy("backoff") for a in env.world.agents},
        probe_k=5,
        adaptive_lookahead=True,
        early_stop=True,
    )
    assert {r["win_k"] for r in rows} == {5}


def test_redundant_grant_earns_no_coverage():
    env = SwarmEnv(EnvConfig(max_ticks=30, fanout_cap=2))
    env.reset_scenario(_scenario(holders=("A00", "A01")))
    env.step({"A00": "Action: grant A02 s0 0"})
    # A01 grants the same capability to the same grantee one tick later: worth nothing to A01
    assert _cycle_dphi(env, "A01", ["Action: grant A02 s0 0"]) == 0.0

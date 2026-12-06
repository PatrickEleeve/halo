"""Unit tests for unmet-demand cap_cov, use-gated switch, PBRS cycles, and alternate filtering."""

from __future__ import annotations

import pytest

from swarm_selforg import EnvConfig, SwarmEnv, TaskGenConfig
from swarm_selforg.core.types import AgentState, Task, TaskState
from swarm_selforg.data.llm_offline import alternates, legal_actions
from swarm_selforg.gen.generator import Scenario
from swarm_selforg.policies.heuristic import make_policy
from swarm_selforg.reward.shaping import (
    ShapingCfg,
    pre_state,
    step_dphi,
    unmet_demand,
)
from swarm_selforg.runner.branch import branch_rollouts


def _scenario(
    *,
    tasks: dict[str, Task],
    agents: dict[str, AgentState],
    seed: int = 11,
) -> Scenario:
    return Scenario(
        seed=seed,
        cfg=TaskGenConfig(family="scarce_cap", n_agents=len(agents)),
        tasks=tasks,
        agents=agents,
        failure_schedule={},
        critical_path=2,
        work_total=sum(t.duration + 2 for t in tasks.values()),
        lb_makespan=2,
        earliest_finish={tid: t.duration + 2 for tid, t in tasks.items()},
        max_ticks_auto=30,
    )


def _cycle_dphi(env: SwarmEnv, focal: str, script: list[str], cfg: ShapingCfg) -> float:
    total = 0.0
    for text in script:
        pre = pre_state(env.world, focal)
        blob = env.world.snapshot()
        env.step({focal: text})
        total += step_dphi(blob, pre["subgraph"], env.world, focal, cfg)
    return total


@pytest.mark.parametrize("use_gated", [False, True])
def test_dead_end_grant_scores_le_wait(use_gated: bool):
    """Dead-end grant (no unmet demand because matching task is already held by capable agent) <= wait."""
    cfg = ShapingCfg(v2_cap_cover_use_gated=use_gated)
    tasks = {
        "T000": Task("T000", "s0", 2, (), None, state=TaskState.CLAIMED, holder="A02", holder_inc=0, lease_until=10),
        "T001": Task("T001", "s1", 2, (), None, state=TaskState.OPEN),
    }
    agents = {
        "A00": AgentState("A00", frozenset({"s0"})),
        "A01": AgentState("A01", frozenset({"s1"})),
        "A02": AgentState("A02", frozenset({"s0"})),
    }
    env = SwarmEnv(EnvConfig(max_ticks=20, fanout_cap=2))
    env.reset_scenario(_scenario(tasks=tasks, agents=agents))
    assert unmet_demand(env.world).get("s0", 0) == 0

    blob = env.snapshot()
    rows = branch_rollouts(
        blob,
        "A00",
        ["Action: grant A01 s0 0", "Action: wait"],
        lambda: {a: make_policy("idle") for a in env.world.agents},
        probe_k=5,
        shaping=cfg,
        adaptive_lookahead=True,
        early_stop=True,
    )
    r_grant, r_wait = rows[0]["v2_r"], rows[1]["v2_r"]
    assert r_grant <= r_wait + 1e-12


@pytest.mark.parametrize("use_gated", [False, True])
def test_redundant_grant_scores_le_wait(use_gated: bool):
    """Granting a cap to a peer who already holds it scores <= wait."""
    cfg = ShapingCfg(v2_cap_cover_use_gated=use_gated)
    tasks = {"T000": Task("T000", "s0", 2, (), None, state=TaskState.OPEN)}
    agents = {
        "A00": AgentState("A00", frozenset({"s0"})),
        "A01": AgentState("A01", frozenset({"s0"})),
    }
    env = SwarmEnv(EnvConfig(max_ticks=20, fanout_cap=2))
    env.reset_scenario(_scenario(tasks=tasks, agents=agents))
    blob = env.snapshot()
    rows = branch_rollouts(
        blob,
        "A00",
        ["Action: grant A01 s0 0", "Action: wait"],
        lambda: {a: make_policy("idle") for a in env.world.agents},
        probe_k=5,
        shaping=cfg,
        adaptive_lookahead=True,
        early_stop=True,
    )
    assert rows[0]["v2_r"] <= rows[1]["v2_r"] + 1e-12


@pytest.mark.parametrize("use_gated", [False, True])
def test_useful_grant_scores_gt_wait(use_gated: bool):
    """Granting s0 to a peer who lacks s0 and then claims/works an OPEN s0 task beats wait."""
    cfg = ShapingCfg(v2_cap_cover_use_gated=use_gated)
    tasks = {
        "T000": Task("T000", "s0", 1, (), None, state=TaskState.OPEN),
        "T001": Task("T001", "s0", 1, (), None, state=TaskState.OPEN),
    }
    agents = {
        "A00": AgentState("A00", frozenset({"s0"})),
        "A01": AgentState("A01", frozenset({"s1"})),
    }
    env = SwarmEnv(EnvConfig(max_ticks=20, fanout_cap=2))
    env.reset_scenario(_scenario(tasks=tasks, agents=agents))
    blob = env.snapshot()
    rows = branch_rollouts(
        blob,
        "A00",
        ["Action: grant A01 s0 0", "Action: wait"],
        lambda: {"A00": make_policy("idle"), "A01": make_policy("greedy")},
        probe_k=5,
        shaping=cfg,
        adaptive_lookahead=True,
        early_stop=True,
    )
    assert rows[0]["v2_r"] > rows[1]["v2_r"]


@pytest.mark.parametrize("use_gated", [False, True])
def test_grant_revoke_cycle_net_le_zero_both_demand_modes(use_gated: bool):
    """grant -> revoke telescopes to 0 potential (and < 0 with cycle cost) for both unmet and stale demand."""
    cfg = ShapingCfg(v2_cap_cover_use_gated=use_gated)

    # Mode 1: unmet demand exists (T000 OPEN)
    tasks_open = {"T000": Task("T000", "s0", 2, (), None, state=TaskState.OPEN)}
    agents = {
        "A00": AgentState("A00", frozenset({"s0"})),
        "A01": AgentState("A01", frozenset({"s1"})),
    }
    env1 = SwarmEnv(EnvConfig(max_ticks=20, fanout_cap=2))
    env1.reset_scenario(_scenario(tasks=tasks_open, agents=agents))
    net1 = _cycle_dphi(env1, "A00", ["Action: grant A01 s0 0", "Action: revoke A01 s0"], cfg)
    assert abs(net1) < 1e-12

    # Mode 2: zero unmet demand (stale grant; T000 already held by capable A02)
    tasks_stale = {
        "T000": Task("T000", "s0", 2, (), None, state=TaskState.CLAIMED, holder="A02", holder_inc=0, lease_until=10),
    }
    agents3 = {
        "A00": AgentState("A00", frozenset({"s0"})),
        "A01": AgentState("A01", frozenset({"s1"})),
        "A02": AgentState("A02", frozenset({"s0"})),
    }
    env2 = SwarmEnv(EnvConfig(max_ticks=20, fanout_cap=2))
    env2.reset_scenario(_scenario(tasks=tasks_stale, agents=agents3))
    d_g = _cycle_dphi(env2, "A00", ["Action: grant A01 s0 0"], cfg)
    d_r = _cycle_dphi(env2, "A00", ["Action: revoke A01 s0"], cfg)
    assert d_g < 0.0
    assert d_r > 0.0
    assert abs(d_g + d_r) < 1e-12

    # Capable claim of an OPEN task does not earn a coverage windfall
    env3 = SwarmEnv(EnvConfig(max_ticks=20, fanout_cap=2))
    env3.reset_scenario(_scenario(tasks=tasks_open, agents=agents))
    assert _cycle_dphi(env3, "A00", ["Action: claim T000"], cfg) == 0.0
    assert _cycle_dphi(env3, "A00", ["Action: release T000"], cfg) == 0.0


def test_alternates_excludes_disconnect_and_useless_grants_but_keeps_useful_grants():
    tasks = {
        "T000": Task("T000", "s0", 2, (), None, state=TaskState.OPEN),
        "T001": Task("T001", "s1", 2, (), None, state=TaskState.CLAIMED, holder="A02", holder_inc=0, lease_until=10),
        "T002": Task("T002", "s2", 2, (), None, state=TaskState.CLAIMED, holder="A03", holder_inc=0, lease_until=10),
        "T003": Task("T003", "s2", 2, (), None, state=TaskState.CLAIMED, holder="A03", holder_inc=0, lease_until=10),
    }
    agents = {
        "A00": AgentState("A00", frozenset({"s0", "s1", "s2"})),
        "A01": AgentState("A01", frozenset({"s1"})),  # lacks s0, free slot -> useful grant A01 s0
        "A02": AgentState("A02", frozenset({"s1"})),  # holds T001 (s1), already has s1 -> useless grant A02 s1
        "A03": AgentState("A03", frozenset({"s2"})),  # full (2/2 claims) -> useless grant A03 s0
    }
    env = SwarmEnv(EnvConfig(max_ticks=20, fanout_cap=2, max_claims=2))
    env.reset_scenario(_scenario(tasks=tasks, agents=agents))
    # Establish collab links so disconnect IS legal in legal_actions
    env.world.add_collab("A00", "A01")
    env.world.add_collab("A00", "A02")

    state = {
        "id": 0,
        "seed": 11,
        "tick": env.world.tick,
        "agent": "A00",
        "family": "scarce_cap",
        "snapshot": env.snapshot(),
        "mix": {a: "backoff" for a in env.world.agents},
    }
    all_legal = legal_actions(state)
    assert any(a.startswith("Action: disconnect ") for a in all_legal)
    assert "Action: grant A02 s1 1" in all_legal or "Action: grant A02 s1 0" in all_legal

    alts = alternates(state, taken=set(), n_alt=20)
    alt_texts = [t for _src, t in alts]
    # No disconnect anywhere in alternates
    assert not any(t.startswith("Action: disconnect ") for t in alt_texts)
    # Useless grants excluded: A02 already has s1 (and s1 has 0 unmet demand); A03 is full with no blocked hold
    assert not any(t.startswith("Action: grant A02 s1") for t in alt_texts)
    assert not any(t.startswith("Action: grant A03 s0") for t in alt_texts)
    assert not any(t.startswith("Action: grant A01 s1") for t in alt_texts)
    # Useful grant (A01 lacks s0, s0 has OPEN unmet demand, A01 has free slot) IS allowed
    assert any(t.startswith("Action: grant A01 s0") for t in alt_texts)

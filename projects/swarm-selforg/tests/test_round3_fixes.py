"""Unit tests for round-3 review fixes: L1 (no verb tie-break), L2 (outcome potential only),
L3 (per-agent board windows), L4 (unified sufficient horizon), and L6 (per-agent task dispersion).
"""

from __future__ import annotations

from swarm_selforg import EnvConfig, SwarmEnv, TaskGenConfig, generate
from swarm_selforg.core.types import AgentState, Result, Task, TaskState
from swarm_selforg.gen.generator import Scenario
from swarm_selforg.policies.heuristic import _free_ready_tasks, policy_ctx
from swarm_selforg.reward.shaping import (
    ShapingCfg,
    local_subgraph_potential,
    pre_state,
    step_dphi,
    v2_local_reward,
)
from swarm_selforg.text.observe import _visible_tasks, prepare_observation_context


def test_l1_no_verb_tie_break_in_v2_local_reward():
    cfg = ShapingCfg()
    pre = {
        "tick": 0,
        "held": {},
        "my_caps": {"s0"},
        "active_caps": {"s0"},
        "peer_caps": {},
        "capacity": True,
        "idle": True,
        "free_ready_match": [],
        "holder": {},
        "subgraph": {"A00"},
        "crit": {},
        "lease_ttl": 4,
    }
    r_wait, _ = v2_local_reward([{"pre": pre, "result": Result("A00", "wait", "ok", None, ""), "step_dphi": 0.0}], [], "A00", 0.0, 0.0, cfg)
    r_offer, _ = v2_local_reward([{"pre": pre, "result": Result("A00", "offer", "ok", None, "", ("A01",)), "step_dphi": 0.0}], [], "A00", 0.0, 0.0, cfg)
    r_accept, _ = v2_local_reward([{"pre": pre, "result": Result("A00", "accept", "ok", None, "", ("A01",)), "step_dphi": 0.0}], [], "A00", 0.0, 0.0, cfg)
    r_sign, _ = v2_local_reward([{"pre": pre, "result": Result("A00", "sign_txn", "ok", None, "", ("TX1",)), "step_dphi": 0.0}], [], "A00", 0.0, 0.0, cfg)
    # With zero outcome change (step_dphi=0, no task_done), none of these verbs gets an artificial tie-break or flat bonus.
    assert r_wait == 0.0
    assert r_offer == 0.0
    assert r_accept == 0.0
    assert r_sign == 0.0


def test_l2_outcome_potential_replaces_fixed_bonuses():
    cfg = ShapingCfg()
    tasks = {
        "T000": Task("T000", "s0", 1, (), None, state=TaskState.OPEN),
        "T001": Task("T001", "s1", 1, ("T000",), None, state=TaskState.BLOCKED),
    }
    agents = {
        "A00": AgentState("A00", frozenset({"s0", "s1"})),
        "A01": AgentState("A01", frozenset({"s0"})),
    }
    scen = Scenario(
        seed=1,
        cfg=TaskGenConfig(n_agents=2),
        tasks=tasks,
        agents=agents,
        failure_schedule={},
        critical_path=2,
        work_total=2,
        lb_makespan=2,
        earliest_finish={"T000": 3, "T001": 6},
        max_ticks_auto=20,
    )
    env = SwarmEnv(EnvConfig(max_ticks=20, fanout_cap=2))
    env.reset_scenario(scen)

    # Granting s1 when NO active task needs s1 (T001 is BLOCKED) lowers Phi (stale grant); revoking restores it (net 0).
    pre0 = pre_state(env.world, "A00")
    blob0 = env.world.snapshot()
    env.step({"A00": "Action: grant A01 s1 0"})
    d_grant = step_dphi(blob0, pre0["subgraph"], env.world, "A00", cfg)
    assert d_grant < 0.0  # stale grant penalized via outcome potential

    pre1 = pre_state(env.world, "A00")
    blob1 = env.world.snapshot()
    env.step({"A00": "Action: revoke A01 s1"})
    d_revoke = step_dphi(blob1, pre1["subgraph"], env.world, "A00", cfg)
    assert d_revoke > 0.0
    assert abs(d_grant + d_revoke) < 1e-12

    # Holding a blocked task lowers Phi; releasing it raises Phi via outcome potential.
    env.world.tasks["T001"].holder = "A00"
    env.world.tasks["T001"].holder_inc = 0
    env.world.tasks["T001"].state = TaskState.CLAIMED
    p_held = local_subgraph_potential(env.world, "A00", cfg)
    env.step({"A00": "Action: release T001"})
    p_rel = local_subgraph_potential(env.world, "A00", cfg)
    assert p_rel > p_held


def test_l3_and_l6_per_agent_board_and_task_dispersion_within_urgency_bucket():
    # Even when tasks have distinct deadlines inside the same urgency bucket, different agents see different top-K windows.
    scen = generate(TaskGenConfig(family="layered_random", n_agents=16, task_per_agent=3.0, deadline_frac=1.0), seed=0)
    # Give all agents s0 so they share the exact same capability set
    for a in scen.agents.values():
        a.skills = frozenset({"s0", "s1", "s2"})
    env = SwarmEnv(EnvConfig(max_ticks=30, obs_board_k=6))
    env.reset_scenario(scen)
    obs_ctx = prepare_observation_context(env.world)
    pol_ctx = policy_ctx(env)

    board_heads = set()
    free_heads = set()
    for aid in sorted(env.world.agents):
        vis = _visible_tasks(env.world, aid, 6, obs_ctx)
        if vis:
            board_heads.add(vis[0].id)
        free = _free_ready_tasks(env.world, aid, pol_ctx)
        if free:
            free_heads.add(free[0].id)
    assert len(board_heads) >= 4
    assert len(free_heads) >= 4


def test_l4_check_script_uses_unified_sufficient_horizon():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_v2_cpu_checks.py"
    spec = importlib.util.spec_from_file_location("run_v2_cpu_checks", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.UNIFIED_HORIZON >= 60
    # Verify scenario critical path is well within UNIFIED_HORIZON across N=8..256
    for n in (8, 32, 256):
        s = generate(TaskGenConfig(family="scarce_cap", n_agents=n, task_per_agent=2.0), seed=0)
        assert mod.UNIFIED_HORIZON >= s.critical_path

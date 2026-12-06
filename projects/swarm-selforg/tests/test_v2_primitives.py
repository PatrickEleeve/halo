"""Unit tests for v2 Loxeon-semantics primitives, guards, rewards, K7 atomicity, and replay."""

from __future__ import annotations

from swarm_selforg import EnvConfig, SwarmEnv, TaskGenConfig, generate
from swarm_selforg.core.log import replay
from swarm_selforg.core.types import AgentState, Task, TaskState
from swarm_selforg.gen.generator import Scenario
from swarm_selforg.reward.shaping import (
    ShapingCfg,
    local_subgraph_potential,
    lookahead_for_action,
    pre_state,
    v2_local_reward,
)
from swarm_selforg.runner.episode import run_episode


def _make_delegation_scenario() -> Scenario:
    tasks = {
        "T000": Task("T000", "s0", 1, (), None, state=TaskState.OPEN),
        "T001": Task("T001", "s0", 1, (), None, state=TaskState.OPEN),
        "T002": Task("T002", "s0", 1, (), None, state=TaskState.OPEN),
        "T003": Task("T003", "s1", 1, (), None, state=TaskState.OPEN),
    }
    agents = {
        "A00": AgentState("A00", frozenset({"s0"})),
        "A01": AgentState("A01", frozenset({"s1"})),
        "A02": AgentState("A02", frozenset({"s1"})),
        "A03": AgentState("A03", frozenset({"s1"})),
    }
    return Scenario(
        seed=42,
        cfg=TaskGenConfig(family="scarce_cap", n_agents=4),
        tasks=tasks,
        agents=agents,
        failure_schedule={},
        critical_path=1,
        work_total=4,
        lb_makespan=1,
        earliest_finish={tid: 1 for tid in tasks},
        max_ticks_auto=20,
    )


def test_five_guard_reason_codes():
    env = SwarmEnv(EnvConfig(max_ticks=15, fanout_cap=1, default_grant_depth=2, obs_peer_k=2))
    env.reset_scenario(_make_delegation_scenario())

    # 1. viol_no_cap: A01 lacks s0 for claim and grant
    _, res, _, _ = env.step({"A01": "Action: claim T000", "A02": "Action: grant A03 s0 0"})
    assert res["A01"].code == "viol_no_cap"
    assert res["A02"].code == "viol_no_cap"

    # 2. viol_fanout: A00 has fanout_cap=1; first grant succeeds, second hits viol_fanout
    _, res, _, _ = env.step({"A00": "Action: grant A01 s0 1"})
    assert res["A00"].status == "ok"
    assert env.world.has_cap("A01", "s0")
    assert env.world.delegable_depth("A01", "s0") == 1

    _, res, _, _ = env.step({"A00": "Action: grant A02 s0 0"})
    assert res["A00"].code == "viol_fanout"

    # 3. viol_depth: A01 has k=1, so delegable=1 (needs k>=2) fails with viol_depth, while delegable=0 succeeds
    _, res, _, _ = env.step({"A01": "Action: grant A02 s0 1"})
    assert res["A01"].code == "viol_depth"
    _, res, _, _ = env.step({"A01": "Action: grant A02 s0 0"})
    assert res["A01"].status == "ok"
    assert env.world.has_cap("A02", "s0")
    # A02 has k=0, cannot delegate further
    _, res, _, _ = env.step({"A02": "Action: grant A03 s0 0"})
    assert res["A02"].code == "viol_depth"

    # 4. viol_no_link: broadcast send or disconnect non-neighbor
    _, res, _, _ = env.step({"A00": "Action: send all hi", "A01": "Action: disconnect A02"})
    assert res["A00"].code == "viol_no_link"
    assert res["A01"].code == "viol_no_link"

    # 5. viol_txn_invalid: sign/drop non-existent txn
    _, res, _, _ = env.step({"A00": "Action: sign_txn TX99", "A01": "Action: drop_txn TX99"})
    assert res["A00"].code == "viol_txn_invalid"
    assert res["A01"].code == "viol_txn_invalid"


def test_k7_txn_atomic_commit_and_atomic_rollback():
    # Atomic commit: A00 holds T000 (s0), A01 lacks s0 -> propose_handoff + sign_txn atomically grants s0 + transfers T000
    env = SwarmEnv(EnvConfig(max_ticks=15, fanout_cap=2, txn_ttl=3))
    env.reset_scenario(_make_delegation_scenario())
    env.step({"A00": "Action: claim T000"})
    _, res, _, _ = env.step({"A00": "Action: propose_handoff A01 T000"})
    assert res["A00"].status == "pending"
    tx_id = next(iter(env.world.txns))
    assert not env.world.has_cap("A01", "s0")

    _, res, _, _ = env.step({"A01": f"Action: sign_txn {tx_id}"})
    assert res["A01"].status == "ok"
    assert env.world.tasks["T000"].holder == "A01"
    assert env.world.has_cap("A01", "s0")
    assert any(e.get("type") == "txn_committed" for e in env.event_log())

    # Atomic rollback: A00 fills fanout_cap=1 BEFORE A01 signs -> sign_txn aborts cleanly, no partial grant or transfer (signer not at fault -> non-guard code txn_aborted)
    env2 = SwarmEnv(EnvConfig(max_ticks=15, fanout_cap=1, txn_ttl=3))
    env2.reset_scenario(_make_delegation_scenario())
    env2.step({"A00": "Action: claim T000"})
    env2.step({"A00": "Action: propose_handoff A01 T000"})
    tx_id2 = next(iter(env2.world.txns))
    env2.step({"A00": "Action: grant A02 s0 0"})  # saturates fanout_cap=1
    _, res2, _, _ = env2.step({"A01": f"Action: sign_txn {tx_id2}"})
    assert res2["A01"].status == "denied"
    assert res2["A01"].code == "txn_aborted"
    assert env2.world.tasks["T000"].holder == "A00"
    assert not env2.world.has_cap("A01", "s0")
    assert any(e.get("type") == "txn_aborted" for e in env2.event_log())


def test_k7_kill_switch_disables_txn():
    env = SwarmEnv(EnvConfig(max_ticks=10, enable_txn=False))
    env.reset_scenario(_make_delegation_scenario())
    env.step({"A00": "Action: claim T000"})
    _, res, _, _ = env.step({"A00": "Action: propose_handoff A01 T000"})
    assert res["A00"].status == "denied"
    assert res["A00"].code == "viol_txn_invalid"


def test_v2_pbrs_cycles_net_negative_and_wait_penalty_strict():
    cfg = ShapingCfg()
    env = SwarmEnv(EnvConfig(max_ticks=20, fanout_cap=2))
    env.reset_scenario(_make_delegation_scenario())

    # Cycle 1: grant -> revoke nets <= 0
    phi0 = local_subgraph_potential(env.world, "A00", cfg)
    n0 = len(env.event_log())
    recs = []
    for act in ("Action: grant A01 s0 0", "Action: revoke A01 s0"):
        pre = pre_state(env.world, "A00")
        _, res, _, _ = env.step({"A00": act})
        recs.append({"pre": pre, "result": res["A00"]})
    phi1 = local_subgraph_potential(env.world, "A00", cfg)
    r_cycle, _ = v2_local_reward(recs, env.event_log()[n0:], "A00", phi0, phi1, cfg)
    assert r_cycle < 0.0

    # Cycle 2: claim -> release nets <= 0
    phi0 = local_subgraph_potential(env.world, "A00", cfg)
    n0 = len(env.event_log())
    recs = []
    for act in ("Action: claim T000", "Action: release T000"):
        pre = pre_state(env.world, "A00")
        _, res, _, _ = env.step({"A00": act})
        recs.append({"pre": pre, "result": res["A00"]})
    phi1 = local_subgraph_potential(env.world, "A00", cfg)
    r_cr, _ = v2_local_reward(recs, env.event_log()[n0:], "A00", phi0, phi1, cfg)
    assert r_cr < 0.0

    # Strict wait penalty: idle + matching free task -> penalized; holding task -> not idle-wait penalized
    pre_idle = pre_state(env.world, "A00")
    _, res_w, _, _ = env.step({"A00": "Action: wait"})
    _r_wait_idle, parts_idle = v2_local_reward(
        [{"pre": pre_idle, "result": res_w["A00"]}],
        [],
        "A00",
        phi1,
        phi1,
        cfg,
    )
    assert parts_idle["other_pen"] < 0.0

    # Lookahead horizons by action type
    assert lookahead_for_action("Action: grant A01 s0 1", cfg) >= 4
    assert lookahead_for_action("Action: offer A01", cfg) >= 4
    assert lookahead_for_action("Action: propose_handoff A01 T000", cfg) >= 4
    assert 2 <= lookahead_for_action("Action: claim T000", cfg) <= 3


def test_deterministic_replay_with_v2_primitives():
    scenario = generate(TaskGenConfig(family="scarce_cap", n_agents=8, p_crash=0.04), seed=7)
    res1 = run_episode(scenario, "backoff", env_cfg=EnvConfig(max_ticks=25, fanout_cap=2))
    res2 = run_episode(scenario, "backoff", env_cfg=EnvConfig(max_ticks=25, fanout_cap=2))
    assert res1.events[-1]["state_hash"] == res2.events[-1]["state_hash"]
    replayed = replay(res1.events)
    assert replayed.state_hash() == res1.events[-1]["state_hash"]


def test_b1_scale_invariant_dag_and_difficulty_knob():
    # Per-task dependency fan-in must stay O(1) from N=8 to N=64 (not O(N))
    s8 = generate(TaskGenConfig(family="layered_random", n_agents=8, task_per_agent=2.0), seed=3)
    s64 = generate(TaskGenConfig(family="layered_random", n_agents=64, task_per_agent=2.0), seed=3)
    max_deps_8 = max(len(t.deps) for t in s8.tasks.values())
    max_deps_64 = max(len(t.deps) for t in s64.tasks.values())
    assert max_deps_8 <= 3 and max_deps_64 <= 3
    # Difficulty knob: easy (0.0) has more lenient deadlines than hard (1.0)
    easy = generate(TaskGenConfig(family="layered_random", n_agents=8, difficulty=0.0, deadline_frac=1.0), seed=5)
    hard = generate(TaskGenConfig(family="layered_random", n_agents=8, difficulty=1.0, deadline_frac=1.0), seed=5)
    assert sum(t.deadline or 0 for t in easy.tasks.values()) > sum(t.deadline or 0 for t in hard.tasks.values())


def test_b2_central_orchestrator_respects_dispatch_budget():
    from swarm_selforg.policies.heuristic import CentralGreedyPolicy, policy_ctx

    scen = generate(TaskGenConfig(family="layered_random", n_agents=16, task_per_agent=2.0), seed=0)
    env = SwarmEnv(EnvConfig(max_ticks=20))
    obs = env.reset_scenario(scen)
    pol = CentralGreedyPolicy(max_assignments_per_tick=4, view_limit=16)
    ctx = policy_ctx(env)
    acts = [pol.act(obs[aid], aid, ctx) for aid in sorted(obs)]
    non_wait = [a for a in acts if a != "Action: wait"]
    assert len(non_wait) <= 4


def test_b3_offer_and_send_do_not_dodge_idle_penalty():
    cfg = ShapingCfg()
    for act in ("Action: wait", "Action: offer A01", "Action: send A01 hi"):
        env = SwarmEnv(EnvConfig(max_ticks=10))
        env.reset_scenario(_make_delegation_scenario())
        pre = pre_state(env.world, "A00")
        assert pre["idle"] and pre["free_ready_match"]
        _, res, _, _ = env.step({"A00": act})
        phi = local_subgraph_potential(env.world, "A00", cfg)
        _, parts = v2_local_reward([{"pre": pre, "result": res["A00"], "step_dphi": 0.0}], [], "A00", phi, phi, cfg)
        assert parts["other_pen"] < -0.01, f"{act} dodged idle penalty: {parts}"


def test_b4_causal_peer_credit_only_for_grants_and_handoffs():
    cfg = ShapingCfg()
    # Non-causal collab neighbor completion earns 0 for A00
    env = SwarmEnv(EnvConfig(max_ticks=15))
    env.reset_scenario(_make_delegation_scenario())
    env.step({"A00": "Action: offer A01"})
    env.step({"A01": "Action: accept A00"})
    pre0 = pre_state(env.world, "A00")
    n0 = len(env.event_log())
    env.step({"A01": "Action: claim T003"})
    env.step({"A01": "Action: work T003"})
    env.step({"A01": "Action: complete T003"})
    done_ev = [e for e in env.event_log()[n0:] if e.get("type") == "task_done"]
    assert done_ev and "A00" not in done_ev[0].get("causal_enablers", ())
    _, parts_nc = v2_local_reward([{"pre": pre0, "result": None, "step_dphi": 0.0}], done_ev, "A00", 0.0, 0.0, cfg)
    assert parts_nc["main_done"] == 0.0

    # Causal grant enabler DOES earn peer credit when grantee completes T000 (s0)
    env2 = SwarmEnv(EnvConfig(max_ticks=15))
    env2.reset_scenario(_make_delegation_scenario())
    env2.step({"A00": "Action: grant A01 s0 0"})
    pre1 = pre_state(env2.world, "A00")
    n1 = len(env2.event_log())
    env2.step({"A01": "Action: claim T000"})
    env2.step({"A01": "Action: work T000"})
    env2.step({"A01": "Action: complete T000"})
    done_ev2 = [e for e in env2.event_log()[n1:] if e.get("type") == "task_done"]
    assert done_ev2 and "A00" in done_ev2[0].get("causal_enablers", ())
    _, parts_c = v2_local_reward([{"pre": pre1, "result": None, "step_dphi": 0.0}], done_ev2, "A00", 0.0, 0.0, cfg)
    assert parts_c["main_done"] > 0.0


def test_c_three_hop_delegation_and_revoke_frees_middle_fanout():
    env = SwarmEnv(EnvConfig(max_ticks=15, fanout_cap=1, default_grant_depth=3))
    env.reset_scenario(_make_delegation_scenario())
    # 3-hop chain: A00 (k=3) -> A01 (k=2) -> A02 (k=1) -> A03 (k=0)
    assert env.step({"A00": "Action: grant A01 s0 1"})[1]["A00"].status == "ok"
    assert env.step({"A01": "Action: grant A02 s0 1"})[1]["A01"].status == "ok"
    assert env.step({"A02": "Action: grant A03 s0 0"})[1]["A02"].status == "ok"
    assert env.world.has_cap("A03", "s0")
    assert env.world.fanout_count("A01") == 1
    assert env.world.fanout_count("A02") == 1
    # Revoking A00 -> A01 immediately cascades and frees A01 and A02's fanout slots
    env.step({"A00": "Action: revoke A01 s0"})
    assert not env.world.has_cap("A03", "s0")
    assert env.world.fanout_count("A01") == 0
    assert env.world.fanout_count("A02") == 0

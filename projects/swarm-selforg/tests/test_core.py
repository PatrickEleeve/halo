from __future__ import annotations

import json
import pickle

import pytest

from swarm_selforg import EnvConfig, SwarmEnv, TaskGenConfig, generate
from swarm_selforg.core.log import replay
from swarm_selforg.core.types import Action, AgentState, Task, TaskState
from swarm_selforg.gen.generator import Scenario
from swarm_selforg.runner.episode import run_episode
from swarm_selforg.text.grammar import ParseError, parse_action


def simple_scenario(n_tasks=3, failure_schedule=None) -> Scenario:
    tasks = {
        "T000": Task("T000", "s0", 1, (), None, state=TaskState.OPEN),
        "T001": Task("T001", "s1", 1, (), None, state=TaskState.OPEN),
        "T002": Task("T002", "s0", 2, ("T000",), None, state=TaskState.BLOCKED),
    }
    tasks = {k: v for k, v in tasks.items() if int(k[1:]) < n_tasks}
    agents = {
        "A00": AgentState("A00", frozenset({"s0", "s1"})),
        "A01": AgentState("A01", frozenset({"s0", "s1"})),
    }
    return Scenario(
        seed=7,
        cfg=TaskGenConfig(n_agents=2),
        tasks=tasks,
        agents=agents,
        failure_schedule=failure_schedule or {},
        critical_path=2,
        work_total=sum(t.duration for t in tasks.values()),
        lb_makespan=2,
        earliest_finish={tid: 1 for tid in tasks},
        max_ticks_auto=12,
    )


def make_env(scenario=None, cfg=None) -> SwarmEnv:
    env = SwarmEnv(cfg or EnvConfig(max_ticks=12, lease_ttl=2))
    env.reset_scenario(scenario or simple_scenario())
    return env


def test_determinism_same_event_log_bytes():
    cfg = TaskGenConfig(n_agents=8, task_per_agent=2, p_crash=0.0)
    scenario1 = generate(cfg, 11)
    scenario2 = generate(cfg, 11)
    r1 = run_episode(scenario1, "backoff")
    r2 = run_episode(scenario2, "backoff")
    assert json.dumps(r1.events, sort_keys=True) == json.dumps(r2.events, sort_keys=True)
    hashes = [e["state_hash"] for e in r1.events if e.get("type") == "tick_end"]
    assert hashes == [e["state_hash"] for e in r2.events if e.get("type") == "tick_end"]


def test_rng_streams_independent():
    base = TaskGenConfig(fail_p_range=(0.0, 0.1))
    other = TaskGenConfig(fail_p_range=(0.2, 0.3))
    a = generate(base, 5)
    b = generate(other, 5)
    assert [(t.id, t.deps) for t in a.tasks.values()] == [(t.id, t.deps) for t in b.tasks.values()]
    assert [sorted(x.skills) for x in a.agents.values()] == [sorted(x.skills) for x in b.agents.values()]
    assert [t.duration for t in a.tasks.values()] == [t.duration for t in b.tasks.values()]
    assert [t.fail_p for t in a.tasks.values()] != [t.fail_p for t in b.tasks.values()]


def test_replay_state_hash_matches_live():
    scenario = generate(TaskGenConfig(n_agents=4, task_per_agent=2, p_crash=0.0), 3)
    result = run_episode(scenario, "backoff")
    replayed = replay(result.events)
    assert replayed.state_hash() == result.events[-1]["state_hash"]


def test_conflict_arbitration_exactly_one_wins():
    env = make_env()
    _obs, results, _done, _info = env.step({"A00": "Action: claim T000", "A01": "Action: claim T000"})
    statuses = sorted(r.status for r in results.values())
    assert statuses == ["denied", "ok"]
    denied = next(r for r in results.values() if r.status == "denied")
    assert denied.code == "conflict"


def test_claim_guards():
    scenario = simple_scenario()
    scenario.tasks["T001"].skill = "s9"
    env = make_env(scenario)
    _obs, results, _done, _info = env.step(
        {"A00": "Action: claim T002", "A01": "Action: claim T001"}
    )
    assert results["A00"].code == "deps_unmet"
    assert results["A01"].code == "viol_no_cap"


def test_lease_expiry_on_crashed_holder_releases_and_counts_conflict():
    schedule = {0: [{"agent": "A00", "down_ticks": 5}]}
    env = make_env(simple_scenario(failure_schedule=schedule), cfg=EnvConfig(max_ticks=8, lease_ttl=1))
    env.step({"A00": "Action: claim T000"})
    assert env.world.agents["A00"].alive is False
    assert env.world.tasks["T000"].holder == "A00"
    env.step({"A01": "Action: wait"})
    assert env.world.tasks["T000"].holder is None
    assert any(e.get("type") == "lease_expired" for e in env.event_log())


def test_countersigned_handoff_and_timeout():
    env = make_env(cfg=EnvConfig(max_ticks=10, lease_ttl=4, txn_ttl=1))
    env.step({"A00": "Action: claim T000"})
    _obs, results, _done, _info = env.step({"A00": "Action: propose_handoff A01 T000"})
    assert results["A00"].status == "pending"
    tx_id = next(iter(env.world.txns))
    env.step({"A01": "Action: wait"})
    assert env.world.tasks["T000"].holder == "A00"  # timeout drops without transferring
    assert tx_id not in env.world.txns
    assert any(e.get("type") == "txn_expired" for e in env.event_log())

    env = make_env(cfg=EnvConfig(max_ticks=10, lease_ttl=4, txn_ttl=3))
    env.step({"A00": "Action: claim T000"})
    env.step({"A00": "Action: propose_handoff A01 T000"})
    tx_id = next(iter(env.world.txns))
    env.step({"A01": f"Action: sign_txn {tx_id}"})
    assert env.world.tasks["T000"].holder == "A01"


def test_crash_retains_holder_for_reclaim_then_stale_session():
    schedule = {1: [{"agent": "A00", "down_ticks": 3}]}
    scenario = simple_scenario(failure_schedule=schedule)
    env = make_env(scenario, EnvConfig(max_ticks=12, lease_ttl=4))
    env.step({"A00": "Action: claim T000"})
    env.step({"A00": "Action: work T000"})
    assert env.world.agents["A00"].alive is False
    assert env.world.tasks["T000"].holder == "A00"
    _obs, results, _done, _info = env.step({"A01": "Action: reclaim T000"})
    assert results["A01"].status == "ok"
    assert env.world.tasks["T000"].holder == "A01"
    seq = env.sequencer
    stale = Action("A00", 0, "claim", ("T001",), raw="claim T001")
    env.world.agents["A00"].inc = 1
    results = seq.tick({"A00": stale})
    assert results["A00"].status == "stale_session"


def test_nonce_idempotent_and_reuse():
    env = make_env(cfg=EnvConfig(max_ticks=12, lease_ttl=4))
    env.step({"A00": "Action: claim T000 #abc"})
    _obs, results, _done, _info = env.step({"A00": "Action: claim T000 #abc"})
    assert results["A00"].status == "ok"
    rows = [e for e in env.event_log() if e.get("type") == "action_result" and e.get("agent") == "A00"]
    assert rows[-1]["replayed"] is True
    _obs, results, _done, _info = env.step({"A00": "Action: claim T001 #abc"})
    assert results["A00"].code == "nonce_reused"


def test_terminal_state_cannot_be_changed():
    env = make_env()
    env.step({"A00": "Action: claim T000"})
    env.step({"A00": "Action: work T000"})
    env.step({"A00": "Action: complete T000"})
    assert env.world.tasks["T000"].state == TaskState.DONE
    _obs, results, _done, _info = env.step({"A01": "Action: claim T000"})
    assert results["A01"].code == "terminal"
    assert env.world.tasks["T000"].state == TaskState.DONE


def test_parser_valid_invalid_and_last_action():
    action = parse_action("Thought: x\nAction: wait\nAction: claim T001 #abc\nextra", agent="A00", inc=0)
    assert action.kind == "claim"
    assert action.args == ("T001",)
    assert action.nonce == "abc"
    action = parse_action("Action:\nwork T002", agent="A00")
    assert action.kind == "work"
    assert parse_action("Action: complete T002").args == ("T002",)
    assert parse_action("Action: grant A01 s0 1").args == ("A01", "s0", 1)
    assert parse_action("Action: send A01 need_s0").args == ("A01", "need_s0")
    assert parse_action("Action: propose_handoff A01 T001").args == ("A01", "T001")
    assert parse_action("Action: sign_txn TX1").args == ("TX1",)
    for bad in ["", "Action:", "Action: claim", "Action: claim X1", "Action: wait now", "Action: grant A01 s0 2", "Action: start T001"]:
        with pytest.raises(ParseError):
            parse_action(bad)


def test_send_point_to_point_and_no_broadcast():
    env = make_env()
    _obs, results, _done, _info = env.step({"A00": "Action: send all help_now"})
    assert results["A00"].status == "denied"
    assert results["A00"].code == "viol_no_link"
    _obs, results, _done, _info = env.step({"A00": "Action: send A01 need_s0"})
    assert results["A00"].status == "ok"
    inbox = env.world.agents["A01"].inbox
    assert inbox and inbox[-1].text == "need_s0"


def test_reward_bounds_and_baselines_on_easy_family():
    cfg = TaskGenConfig(n_agents=8, task_per_agent=2, deadline_frac=0.0, fail_p_range=(0.0, 0.0), p_crash=0.0)
    scenario = generate(cfg, 0)
    central = run_episode(scenario, "central-greedy")
    idle = run_episode(generate(cfg, 0), "idle")
    assert 0 <= central.score.G <= 1
    assert all(-0.1 <= x <= 0.1 for x in central.score.S.values())
    idle_with_deadlines = run_episode(generate(TaskGenConfig(n_agents=8, task_per_agent=2, fail_p_range=(0.0, 0.0), p_crash=0.0), 0), "idle")
    assert idle.score.G <= 0.15
    assert idle_with_deadlines.score.G <= 0.15
    assert central.score.C >= 0.95


def test_score_uses_event_log_only_and_pickle_roundtrip():
    scenario = generate(TaskGenConfig(n_agents=4, task_per_agent=2, deadline_frac=0.0, fail_p_range=(0, 0)), 1)
    result = run_episode(scenario, "backoff")
    from swarm_selforg.reward.reward import score_events

    assert score_events(result.events).G == result.score.G
    env = make_env()
    blob = env.snapshot()
    env.step({"A00": "Action: claim T000"})
    env.restore(blob)
    assert env.world.tick == 0
    pickle.loads(pickle.dumps(env.world))


def test_generator_feasible_and_central_bound():
    for seed in range(100):
        scenario = generate(TaskGenConfig(n_agents=4, task_per_agent=2, fail_p_range=(0, 0), p_crash=0), seed)
        assert all(any(task.skill in agent.skills for agent in scenario.agents.values()) for task in scenario.tasks.values())
        assert scenario.lb_makespan <= scenario.max_ticks_auto


def test_observation_budget_large_n():
    scenario = generate(TaskGenConfig(n_agents=128, task_per_agent=3), 0)
    env = SwarmEnv(EnvConfig())
    obs = env.reset_scenario(scenario)
    assert all(len(text) / 3.5 <= 900 for text in obs.values())

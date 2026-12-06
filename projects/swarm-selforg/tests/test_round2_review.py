"""Round-2 review tests: central dispatcher memory, claim spreading, grant-spam bound, ablation switches."""

from __future__ import annotations

import collections

from swarm_selforg import EnvConfig, SwarmEnv, TaskGenConfig, generate
from swarm_selforg.policies.heuristic import (
    CentralGreedyPolicy,
    make_policy,
    policy_ctx,
)
from swarm_selforg.reward.shaping import ShapingCfg


def _run(n, policy, ticks, family="layered_random"):
    scen = generate(TaskGenConfig(family=family, n_agents=n, task_per_agent=2.0, p_crash=0.0), 0)
    env = SwarmEnv(EnvConfig(max_ticks=ticks, fanout_cap=2))
    obs = env.reset_scenario(scen)
    done = False
    first_actions = None
    while not done:
        ctx = policy_ctx(env)
        acts = {a: policy.act(t, a, ctx) for a, t in obs.items()}
        if first_actions is None:
            first_actions = acts
        obs, _res, done, _ = env.step(acts)
    return env, first_actions


def test_central_keeps_driving_agents_that_rotate_out_of_view():
    pol = CentralGreedyPolicy(max_assignments_per_tick=6, view_limit=8)
    env, _ = _run(64, pol, 30)
    cnt = collections.Counter(e["type"] for e in env.event_log())
    assert cnt["task_done"] >= 10  # was ~0: claimed tasks starved once their holder left the window
    assert cnt["lease_expired"] <= cnt["task_claimed"] // 4


def test_central_throughput_degrades_gracefully_not_to_zero():
    done = {}
    for n in (64, 256):
        env, _ = _run(n, CentralGreedyPolicy(), 30)
        done[n] = sum(t.state.value == "done" for t in env.world.tasks.values())
    assert done[64] > 0 and done[256] >= 0.5 * 12 * 30 / 4  # ~12 dispatches/tick, >=4 dispatches per task


def test_backoff_claims_are_spread_not_herded():
    _env, first = _run(64, make_policy("backoff"), 1)
    targets = [a.split()[-1] for a in first.values() if a.startswith("Action: claim")]
    assert len(targets) >= 8
    assert len(set(targets)) >= 20  # was ~2-3 distinct heads before spreading (ready board is only ~30 tasks at tick 0)


def test_backoff_does_not_spam_grants():
    env, _ = _run(64, make_policy("backoff"), 12)
    grants = sum(1 for e in env.event_log() if e["type"] == "grant_issued")
    assert grants <= 64  # <= 1 grant per agent over 12 ticks (was ~6 per agent-30-ticks at N=1024)


def test_reward_ablation_switches_removed_for_round3():
    cfg = ShapingCfg()
    assert not hasattr(cfg, "v2_tie_break_scale")
    assert not hasattr(cfg, "v2_sign_txn_bonus")
    assert not hasattr(cfg, "v2_release_blocked_bonus")
    assert not hasattr(cfg, "v2_stale_revoke_bonus")
    assert not hasattr(cfg, "v2_useful_accept_bonus")

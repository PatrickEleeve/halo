"""Round-3 review tests: dispersion determinism, urgent tasks never hidden, central-unbounded ordering."""

from __future__ import annotations

import os
import subprocess
import sys

from swarm_selforg import EnvConfig, SwarmEnv, TaskGenConfig, generate
from swarm_selforg.policies.heuristic import CentralGreedyPolicy, policy_ctx
from swarm_selforg.text.observe import (
    _dispersion,
    _visible_tasks,
    prepare_observation_context,
    task_urgency_bucket,
)


def test_dispersion_is_process_independent():
    code = "from swarm_selforg.text.observe import _dispersion; print(_dispersion('A01','T003'))"
    outs = set()
    for hs in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        outs.add(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout.strip())
    assert len(outs) == 1
    assert str(_dispersion("A01", "T003")) in outs


def test_urgent_tasks_are_never_hidden_by_dispersion():
    # Large board: any ready task with deadline within 4 ticks and matching caps must be in the visible window
    # ahead of all non-urgent tasks, for every agent.
    scen = generate(TaskGenConfig(family="scarce_cap", n_agents=64, task_per_agent=3.0, deadline_frac=1.0), seed=3)
    env = SwarmEnv(EnvConfig(max_ticks=60, obs_board_k=8))
    env.reset_scenario(scen)
    w = env.world
    # force a few ready tasks to be urgent
    ready = [t for t in w.tasks.values() if w.deps_done(t) and t.holder is None]
    for t in ready[:3]:
        t.deadline = w.tick + 3
    ctx = prepare_observation_context(w)
    for aid in sorted(w.agents):
        caps = ctx["caps_by_agent"][aid]
        vis = _visible_tasks(w, aid, 8, ctx)
        order = [task_urgency_bucket(t, w.tick) for t in vis if t.skill in caps and t.holder is None]
        assert order == sorted(order)  # buckets non-decreasing: urgent first
        urgent = [t for t in ready[:3] if t.skill in caps]
        assert all(t in vis for t in urgent)


def test_central_unbounded_not_worse_than_budgeted_at_scale():
    scen = generate(TaskGenConfig(family="scarce_cap", n_agents=96, task_per_agent=2.0, p_crash=0.02), seed=0)

    def run(pol):
        env = SwarmEnv(EnvConfig(max_ticks=40, fanout_cap=2))
        obs = env.reset_scenario(scen)
        done = False
        while not done:
            ctx = policy_ctx(env)
            obs, _r, done, _i = env.step({a: pol.act(t, a, ctx) for a, t in obs.items()})
        return env.score().C

    budgeted = run(CentralGreedyPolicy())
    unbounded = run(CentralGreedyPolicy(max_assignments_per_tick=96, view_limit=96))
    assert unbounded >= budgeted

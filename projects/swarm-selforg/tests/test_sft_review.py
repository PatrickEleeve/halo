"""Review fixes for SFT data: no coin-flip drop_txn labels, no best-of-k lookahead artifacts."""

from __future__ import annotations

import re

from swarm_selforg import EnvConfig, SwarmEnv, TaskGenConfig, generate
from swarm_selforg.data.sft import _bok_lookahead_artifact, collect_teacher_episode


def _section(user: str, name: str) -> str:
    m = re.search(r"\[" + re.escape(name) + r"\]([^\n]*)", user)
    return m.group(1) if m else ""


def test_teacher_drops_txn_only_when_claim_slots_full():
    n_drop = n_sign = 0
    for seed in range(6):
        rows = collect_teacher_episode(
            family="scarce_cap", n_agents=16, seed=seed, source="teacher_decentral", horizon=60, p_crash=0.05,
            teacher_variant="backoff" if seed % 2 == 0 else "greedy", encourage_rare=True,
        )
        for r in rows:
            if r["verb"] not in ("drop_txn", "sign_txn"):
                continue
            user, act = r["prompt"][1]["content"], r["prompt"][2]["content"]
            me = re.search(r"you=(\S+)", user).group(1)
            tx = act.split()[2]
            txt = re.search(re.escape(tx) + r"\(([^)]*)\)", _section(user, "txns")).group(1)
            held = _section(user, "your tasks").strip()
            n_held = 0 if held == "none" else len(re.findall(r"T\d+\(", held))
            if r["verb"] == "drop_txn":
                n_drop += 1
                # A target with a free claim slot (max_claims=2) must not be taught to drop the handoff.
                assert not (f"to={me}" in txt and n_held < 2), (user, act)
            else:
                n_sign += 1
    assert n_sign > 0


def test_bok_artifact_filter_disconnect_and_workable_release():
    scen = generate(TaskGenConfig(family="layered_random", n_agents=8, task_per_agent=2.0), seed=0)
    env = SwarmEnv(EnvConfig(max_ticks=60))
    env.reset_scenario(scen)
    w = env.world
    aid = min(w.agents)
    ready = next(t for t in w.tasks.values() if w.deps_done(t) and t.skill in w.effective_caps(aid))
    assert _bok_lookahead_artifact(w, aid, "Action: disconnect A01") == "artifact_disconnect"
    assert _bok_lookahead_artifact(w, aid, f"Action: release {ready.id}") == "artifact_release_workable"
    assert _bok_lookahead_artifact(w, aid, f"Action: claim {ready.id}") is None
    blocked = next((t for t in w.tasks.values() if not w.deps_done(t)), None)
    if blocked is not None:
        assert _bok_lookahead_artifact(w, aid, f"Action: release {blocked.id}") is None

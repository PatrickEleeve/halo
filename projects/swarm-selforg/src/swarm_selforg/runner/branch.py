"""Counterfactual branch rollouts for Offline GRPO data construction (v2)."""

from __future__ import annotations

from typing import Any

from swarm_selforg.core.types import EnvConfig
from swarm_selforg.env import SwarmEnv
from swarm_selforg.reward.shaping import (
    ShapingCfg,
    local_subgraph_potential,
    local_terms,
    lookahead_for_action,
    pre_state,
    step_dphi,
    team_potential,
    v2_local_reward,
)


def branch_rollout(
    snapshot_blob: bytes,
    focal: str,
    k_actions: list[str],
    continuation_policy: Any,
    horizon: int | None = None,
) -> list[dict]:
    """Restore one snapshot, try each focal action, and continue to episode end."""
    from swarm_selforg.policies.heuristic import policy_ctx

    rows = []
    for focal_action in k_actions:
        env = SwarmEnv(EnvConfig())
        env.restore(snapshot_blob)
        if horizon is not None:
            env.world.max_ticks = min(env.world.max_ticks, env.world.tick + horizon)
        obs = env.observe()
        ctx = policy_ctx(env)
        actions = {}
        for aid, text in obs.items():
            if aid == focal:
                actions[aid] = focal_action
            else:
                actions[aid] = continuation_policy.act(text, aid, ctx)
        obs, _results, done, _info = env.step(actions)
        while not done:
            ctx = policy_ctx(env)
            actions = {aid: continuation_policy.act(text, aid, ctx) for aid, text in obs.items()}
            obs, _results, done, _info = env.step(actions)
        score = env.score()
        rows.append(
            {
                "action": focal_action,
                "score": score,
                "G": score.G,
                "local": score.S.get(focal, 0.0),
                "events": env.event_log(),
            }
        )
    return rows


def branch_rollouts(
    snapshot_blob: bytes,
    focal: str,
    candidates: list[str],
    make_policies,
    probe_k: int | None = None,
    shaping: ShapingCfg | None = None,
    *,
    adaptive_lookahead: bool = False,
    early_stop: bool = False,
) -> list[dict]:
    """Counterfactual branches with a FRESH policy set per branch.

    When ``adaptive_lookahead=True``, the window length is chosen per action verb
    (4-6 steps for grant/offer/propose_handoff, 2-3 steps for task/other actions).
    When ``early_stop=True`` and a window is active, the branch stops right after
    the window completes (much faster for v2_local scoring).
    """
    from swarm_selforg.policies.heuristic import policy_ctx

    cfg = shaping or ShapingCfg()
    group_k = max((lookahead_for_action(c, cfg, override_k=probe_k) for c in candidates), default=probe_k)
    rows = []
    for focal_action in candidates:
        env = SwarmEnv(EnvConfig())
        env.restore(snapshot_blob)
        policies = make_policies()
        obs = env.observe()
        first_result = None
        t0 = env.world.tick
        # One window length per GROUP (the longest any candidate's verb asks for), so every candidate's
        # per-tick-normalised v2 reward covers the same ticks and stays comparable within the group.
        win_k = group_k if adaptive_lookahead else probe_k
        phi0 = team_potential(env.world, cfg) if win_k is not None else None
        lphi0 = local_subgraph_potential(env.world, focal, cfg) if win_k is not None else None
        n_events0 = len(env.event_log())
        records: list[dict] = []
        dphi = s_k = v2_r = None
        v2_parts: dict[str, float] | None = None
        done = False
        while not done:
            ctx = policy_ctx(env)
            actions = {aid: policies[aid].act(text, aid, ctx) for aid, text in obs.items()}
            in_window = win_k is not None and dphi is None
            if in_window:
                pre = pre_state(env.world, focal)
                pre_blob = env.world.snapshot()
            if not records and first_result is None and env.world.tick == t0:
                actions[focal] = focal_action
            obs, results, done, _info = env.step(actions)
            result = results.get(focal)
            if first_result is None:
                first_result = None if result is None else (result.status, result.code)
            if in_window:
                records.append(
                    {"pre": pre, "result": result, "step_dphi": step_dphi(pre_blob, pre["subgraph"], env.world, focal, cfg)}
                )
                if done or env.world.tick - t0 >= win_k:
                    win_events = env.event_log()[n_events0:]
                    dphi = team_potential(env.world, cfg) - phi0
                    s_k = local_terms(records, win_events, focal, cfg)
                    lphi1 = local_subgraph_potential(env.world, focal, cfg)
                    v2_r, v2_parts = v2_local_reward(records, win_events, focal, lphi0, lphi1, cfg, online=False)
                    if early_stop:
                        break
        score = env.score()
        rows.append(
            {
                "action": focal_action,
                "G": score.G,
                "local": score.S.get(focal, 0.0),
                "first_status": first_result[0] if first_result else None,
                "first_code": first_result[1] if first_result else None,
                "end_reason": score.end_reason,
                "dphi": dphi,
                "S_k": s_k,
                "v2_r": v2_r,
                "v2_parts": v2_parts,
                "win_k": win_k,
            }
        )
    return rows

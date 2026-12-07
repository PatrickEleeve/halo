"""Build Offline GRPO grouped-completion rows by counterfactual branching.

The builder is policy-agnostic at the boundary.  This minimal implementation
uses deterministic heuristic actions as candidate seeds; LLM-sampled candidates
can be substituted later without changing the row schema.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from swarm_selforg.core.types import EnvConfig
from swarm_selforg.env import SwarmEnv
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.generator import generate
from swarm_selforg.policies.heuristic import make_policy, policy_ctx
from swarm_selforg.runner.branch import branch_rollout
from swarm_selforg.text.grammar import format_action
from swarm_selforg.text.prompts import SYSTEM_PROMPT, user_turn


def _candidate_actions(policy, obs: str, agent_id: str, ctx: dict, k: int) -> tuple[list[str], list[str]]:
    primary = policy.act(obs, agent_id, ctx)
    actions = [primary]
    sources = ["pi"]
    caps = ctx["caps_by_agent"][agent_id]
    ready = [t for t in ctx.get("ready_tasks", []) if t.skill in caps]
    fallbacks = ["Action: wait"]
    for t in ready[:3]:
        fallbacks.append(format_action("claim", t.id))
    mine = ctx.get("held_by_agent", {}).get(agent_id, [])
    for t0 in mine[:2]:
        fallbacks.extend(
            [
                format_action("complete", t0.id) if t0.progress >= t0.duration else format_action("work", t0.id),
                format_action("release", t0.id),
            ]
        )
    for peer in ctx["world"].local_visible_peers(agent_id)[:2]:
        fallbacks.append(format_action("offer", peer))
    for fallback in fallbacks:
        if len(actions) >= k:
            break
        if fallback not in actions:
            actions.append(fallback)
            sources.append("heuristic")
    return actions, sources


def build_offline_rows(
    *,
    family: str = "layered_random",
    seeds: list[int] | None = None,
    n_agents: int = 8,
    branch_every: int = 3,
    branch_agents: int = 2,
    k: int = 8,
) -> list[dict]:
    rows = []
    policy = make_policy("backoff")
    continuation = make_policy("backoff")
    for seed in seeds or [0]:
        scenario = generate(TaskGenConfig(family=family, n_agents=n_agents), seed)
        env = SwarmEnv(EnvConfig(max_ticks=24))
        obs = env.reset_scenario(scenario)
        branch_points = []
        done = False
        while not done:
            ctx_base = policy_ctx(env)
            if env.world.tick % branch_every == 0:
                chosen = sorted(env.world.agents)[:branch_agents]
                for agent_id in chosen:
                    branch_points.append((env.snapshot(), agent_id, obs[agent_id], env.world.tick, dict(ctx_base)))
            actions = {aid: policy.act(text, aid, ctx_base) for aid, text in obs.items()}
            obs, _results, done, _info = env.step(actions)

        for snapshot, agent_id, agent_obs, tick, ctx in branch_points:
            candidates, sources = _candidate_actions(policy, agent_obs, agent_id, ctx, k)
            branches = branch_rollout(snapshot, agent_id, candidates, continuation)
            gs = [b["G"] for b in branches]
            mean_g = sum(gs) / len(gs)
            if len(gs) < 4 or max(gs) - min(gs) < 1e-6:
                continue
            rewards = [b["G"] - mean_g + b["local"] for b in branches]
            if not all(math.isfinite(x) for x in rewards):
                continue
            rows.append(
                {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_turn(agent_obs)},
                    ],
                    "completions": [[{"role": "assistant", "content": action}] for action in candidates],
                    "rewards": rewards,
                    "meta": {"family": family, "seed": seed, "tick": tick, "agent": agent_id, "cont": "heuristic:backoff", "src": sources},
                }
            )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/offline_grpo.jsonl"))
    parser.add_argument("--family", default="layered_random")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args(argv)
    rows = build_offline_rows(family=args.family, seeds=args.seeds, n_agents=args.n, k=args.k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

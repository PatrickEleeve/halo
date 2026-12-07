"""Build cold-start SFT rows from decentralized heuristic trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from swarm_selforg.core.types import EnvConfig
from swarm_selforg.env import SwarmEnv
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.families import TRAIN_FAMILIES
from swarm_selforg.gen.generator import generate
from swarm_selforg.policies.heuristic import make_policy, policy_ctx
from swarm_selforg.text.grammar import ParseError, parse_action
from swarm_selforg.text.prompts import SYSTEM_PROMPT, user_turn


def generate_episode_samples(family: str, seed: int, n_agents: int, policy_name: str = "backoff") -> tuple[float, list[dict]]:
    cfg = TaskGenConfig(family=family, n_agents=n_agents, task_per_agent=2.0, deadline_frac=0.5)
    scenario = generate(cfg, seed)
    env = SwarmEnv(EnvConfig(max_ticks=30))
    obs = env.reset_scenario(scenario)
    policy = make_policy(policy_name)
    rows = []
    done = False
    while not done:
        ctx = policy_ctx(env)
        actions = {}
        for agent_id, text in obs.items():
            action_text = policy.act(text, agent_id, ctx)
            actions[agent_id] = action_text
            try:
                parsed = parse_action(action_text, agent=agent_id, inc=env.world.agents[agent_id].inc)
            except ParseError:
                continue
            rows.append(
                {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_turn(text)},
                        # Halo SFT trains on the assistant turns of ONE conversation column
                        # (conversation_field, default "prompt"), so the target lives inside it.
                        {"role": "assistant", "content": action_text.strip()},
                    ],
                    "meta": {"family": family, "seed": seed, "tick": env.world.tick, "agent": agent_id},
                    "_wait": parsed.kind == "wait",
                }
            )
        obs, _results, done, _info = env.step(actions)
    return env.score().G, rows


def build_sft_dataset(
    *,
    families: list[str] | None = None,
    seeds: list[int] | None = None,
    n_agents: int = 8,
    wait_cap: float = 0.30,
) -> list[dict]:
    candidates = []
    for family in families or list(TRAIN_FAMILIES):
        episodes = []
        for seed in seeds or list(range(10)):
            score, rows = generate_episode_samples(family, seed, n_agents)
            episodes.append((score, rows))
        cutoff = sorted(score for score, _rows in episodes)[len(episodes) // 2]
        for score, rows in episodes:
            if score >= cutoff:
                candidates.extend(rows)

    dedup = {}
    for row in candidates:
        obs = row["prompt"][-2]["content"]
        key = hashlib.sha256((obs + "\n" + row["prompt"][-1]["content"]).encode()).hexdigest()
        dedup.setdefault(key, row)
    rows = list(dedup.values())
    waits = []
    nonwaits = []
    for row in rows:
        (waits if row.pop("_wait") else nonwaits).append(row)
    max_waits = int(wait_cap * max(1, len(nonwaits)) / max(1e-9, 1 - wait_cap))
    rows = nonwaits + waits[:max_waits]
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/sft_train.jsonl"))
    parser.add_argument("--episodes-per-family", type=int, default=10)
    parser.add_argument("--families", nargs="+", default=None)
    parser.add_argument("--n", type=int, default=8)
    args = parser.parse_args(argv)
    rows = build_sft_dataset(families=args.families, seeds=list(range(args.episodes_per_family)), n_agents=args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

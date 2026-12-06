"""Episode execution for simultaneous decentralized policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from swarm_selforg.core.types import EnvConfig
from swarm_selforg.env import SwarmEnv
from swarm_selforg.gen.generator import Scenario
from swarm_selforg.policies.heuristic import make_policy, policy_ctx
from swarm_selforg.reward.reward import Score


@dataclass
class EpisodeResult:
    score: Score
    events: list[dict]
    end_reason: str | None
    ticks: int


def _policy_for(policies, agent_id: str):
    if isinstance(policies, str):
        return make_policy(policies)
    if isinstance(policies, dict):
        return policies[agent_id]
    return policies


def run_episode(
    scenario: Scenario,
    policies: Any,
    max_ticks: int | None = None,
    env_cfg: EnvConfig | None = None,
) -> EpisodeResult:
    cfg = env_cfg or EnvConfig()
    if max_ticks is not None:
        cfg.max_ticks = max_ticks
    env = SwarmEnv(cfg)
    obs = env.reset_scenario(scenario)
    shared_policy = make_policy(policies) if isinstance(policies, str) else None
    policy_cache: dict[str, Any] = {}
    done = False
    while not done:
        ctx = policy_ctx(env)
        ctx["scenario"] = scenario
        actions = {}
        for agent_id, text in obs.items():
            if shared_policy is not None:
                policy = shared_policy
            else:
                if agent_id not in policy_cache:
                    policy_cache[agent_id] = _policy_for(policies, agent_id)
                policy = policy_cache[agent_id]
            actions[agent_id] = policy.act(text, agent_id, ctx)
        obs, _results, done, _info = env.step(actions)
    score = env.score()
    return EpisodeResult(score=score, events=env.event_log(), end_reason=score.end_reason, ticks=env.world.tick)

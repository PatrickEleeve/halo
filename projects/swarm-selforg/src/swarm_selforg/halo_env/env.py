"""Halo Environmental GRPO adapter.

This module imports Halo lazily at module import time and is optional for the
core package.  It follows Halo 1.3.0's custom-environment contract.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, ClassVar

from swarm_selforg.core.types import EnvConfig
from swarm_selforg.env import SwarmEnv
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.generator import generate
from swarm_selforg.policies.heuristic import make_policy, mix_policy_names, policy_ctx
from swarm_selforg.reward.shaping import (
    ShapingCfg,
    local_subgraph_potential,
    pre_state,
    step_dphi,
    v2_local_reward,
)
from swarm_selforg.text.prompts import (
    EMPTY_TURN_NUDGE,
    LENGTH_CUTOFF_NUDGE,
    SYSTEM_PROMPT,
    user_turn,
)

try:
    from halo.environments.environment_base import EnvironmentBase
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import Message, StepOutcome
    from halo.inference.response import ENGINE_CUT_FINISH_REASONS
    from halo.rewards.samples import CUT_TOOL_CALLS_KEY
except ImportError as exc:  # pragma: no cover - exercised only in Halo images
    raise ImportError("swarm_selforg.halo_env requires the Halo 1.3.0 competition environment") from exc


class SwarmSelforgEnvironment(EnvironmentBase):
    DEFAULT_MAX_TURNS = 72
    DEFAULT_ENV_CFG: ClassVar[dict[str, Any]] = {"max_ticks": 60, "lease_ttl": 4, "max_claims": 2}
    requires_answer = False
    SHAPING_COMPONENTS = ("local",)
    LENGTH_CUTOFF_NUDGE = LENGTH_CUTOFF_NUDGE
    EMPTY_TURN_NUDGE = EMPTY_TURN_NUDGE
    system_prompt = SYSTEM_PROMPT

    def __init__(
        self,
        teammate_policy: str = "heuristic:backoff",
        teammate_mix: dict | None = None,
        teammate_base_url: str | None = None,
        teammate_model: str | None = None,
        env_cfg: dict | None = None,
        reward_cfg: dict | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.teammate_policy = teammate_policy
        self.teammate_mix = teammate_mix or {"greedy": 0.4, "backoff": 0.4, "random": 0.1, "idle": 0.1}
        self.teammate_base_url = teammate_base_url
        self.teammate_model = teammate_model
        self.env_cfg = {**self.DEFAULT_ENV_CFG, **(env_cfg or {})}
        self.reward_cfg = dict(reward_cfg or {})
        self.shaping_cfg = self._build_shaping_cfg(self.reward_cfg)
        if teammate_policy.startswith("llm:"):
            raise NotImplementedError("llm teammate policies are interfaces for a later phase; use heuristic teammates in r1")

    @staticmethod
    def _build_shaping_cfg(reward_cfg: dict[str, Any]) -> ShapingCfg:
        valid_fields = {f.name for f in fields(ShapingCfg)}
        overrides = {k: v for k, v in reward_cfg.items() if k in valid_fields}
        overrides.setdefault("v2_cap_cover_use_gated", True)
        return ShapingCfg(**overrides)

    def _make_teammates(self, scenario, teammate_seed: int) -> dict[str, Any]:
        if self.teammate_policy.startswith("heuristic:"):
            name = self.teammate_policy.split(":", 1)[1]
            if name != "mix":
                return {aid: make_policy(name) for aid in scenario.agents}
            names = mix_policy_names(scenario.agents, self.teammate_mix, teammate_seed)
            return {aid: make_policy(n) for aid, n in names.items()}
        raise ValueError(f"unknown teammate_policy: {self.teammate_policy}")

    _policy_ctx = staticmethod(policy_ctx)

    def _reset_single(self, prompt, context=None):
        context = context or {}
        if "gen_cfg_json" in context:
            gen_cfg = TaskGenConfig.from_json(context["gen_cfg_json"])
        else:
            gen_cfg = TaskGenConfig(family=context.get("family", "layered_random"), n_agents=int(context.get("n_agents", 8)))
        seed = int(context.get("seed", 0))
        scenario = generate(gen_cfg, seed)
        env = SwarmEnv(EnvConfig(**self.env_cfg))
        observations = env.reset_scenario(scenario)
        focal = context.get("focal_agent") or min(scenario.agents)
        if focal not in scenario.agents:
            raise ValueError(f"focal_agent {focal!r} is not in the scenario")
        teammate_seed = int(context.get("teammate_seed", seed))
        teammates = self._make_teammates(scenario, teammate_seed)
        trajectory = self._init_trajectory(
            user_turn(observations[focal]),
            context,
            system_prompt=SYSTEM_PROMPT,
            extra_info={
                "swarm": env,
                "focal": focal,
                "teammates": teammates,
                "task_prompt": prompt,
                "family": gen_cfg.family,
                "seed": seed,
                "v2_phi0": local_subgraph_potential(env.world, focal, self.shaping_cfg),
                "v2_records": [],
            },
        )
        return trajectory

    def _step_single(self, trajectory, action, context=None):
        context = context or {}
        if context.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, in_tool_call=bool(context.get(CUT_TOOL_CALLS_KEY)))
        if not action.strip() and not context.get("tool_calls"):
            return self._recover_empty_turn(trajectory)

        env: SwarmEnv = trajectory.info["swarm"]
        focal = trajectory.info["focal"]
        teammates = trajectory.info["teammates"]
        observations = env.observe()
        ctx = self._policy_ctx(env)
        actions = {focal: action}
        for agent_id in sorted(env.world.agents):
            if agent_id == focal:
                continue
            actions[agent_id] = teammates[agent_id].act(observations[agent_id], agent_id, ctx)
        cfg = self.shaping_cfg
        pre = pre_state(env.world, focal)
        pre_blob = env.world.snapshot()
        next_obs, results, done, info = env.step(actions)
        trajectory.info["v2_records"].append(
            {"pre": pre, "result": results.get(focal), "step_dphi": step_dphi(pre_blob, pre["subgraph"], env.world, focal, cfg)}
        )
        if not done:
            trajectory.add_message(Message.user(user_turn(next_obs[focal])))
        info = {"swarm_tick": info["tick"], "end_reason": info.get("end_reason")}
        return StepOutcome(trajectory=trajectory, reward=0.0, done=done, truncated=False, info=info)

    def _grade_episode(self, trajectory, context=None):
        env: SwarmEnv = trajectory.info["swarm"]
        score = env.score()
        focal = trajectory.info["focal"]
        # Halo's episode loop calls cleanup() (-> _release_episode, which drops the live env)
        # BEFORE the rollout actor calls rollout_metrics(), so cache plain floats here.
        trajectory.info["swarm_metrics"] = self._score_metrics(score)
        if self.reward_cfg.get("rule", "v2_local") == "v2_local":
            cfg = self.shaping_cfg
            phi0 = trajectory.info.get("v2_phi0", 0.0)
            phi1 = local_subgraph_potential(env.world, focal, cfg)
            records = trajectory.info.get("v2_records", [])
            v2_total, parts = v2_local_reward(records, env.event_log(), focal, phi0, phi1, cfg, online=True)
            trajectory.info["swarm_metrics"]["outcome/v2_local"] = float(v2_total)
            return EpisodeGrade(objective=float(parts["main_done"]), shaping={"local": float(parts["dphi"] + parts["viol_pen"] + parts["other_pen"])})
        return EpisodeGrade(objective=score.G, shaping={"local": score.S.get(focal, 0.0)})

    @staticmethod
    def _score_metrics(score) -> dict[str, float]:
        return {
            "outcome/G": float(score.G),
            "outcome/C": float(score.C),
            "outcome/M": float(score.M),
            "outcome/X": float(score.X),
            "outcome/D": float(score.D),
            "episode/hoard_ticks": float(score.metrics.hoard_ticks),
            "episode/conflicts": float(score.metrics.n_conflicts),
            "episode/parse_errors": float(sum(score.metrics.parse_errors_by.values())),
        }

    def rollout_metrics(self, trajectory):
        metrics = dict(super().rollout_metrics(trajectory))
        cached = trajectory.info.get("swarm_metrics")
        if cached:
            metrics.update(cached)
            return metrics
        env: SwarmEnv | None = trajectory.info.get("swarm")
        if env is not None and env.event_log():
            metrics.update(self._score_metrics(env.score()))
        return metrics

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is not None:
            trajectory.info.pop("teammates", None)
            trajectory.info.pop("swarm", None)

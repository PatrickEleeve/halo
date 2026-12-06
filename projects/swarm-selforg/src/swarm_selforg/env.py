"""Public pure-Python environment API."""

from __future__ import annotations

import pickle
from dataclasses import asdict

from swarm_selforg.core.sequencer import Sequencer
from swarm_selforg.core.types import Action, EnvConfig, Result
from swarm_selforg.core.world import World
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.generator import Scenario, generate
from swarm_selforg.text.grammar import ParseError, parse_action
from swarm_selforg.text.observe import prepare_observation_context, render_observation


class SwarmEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.world: World | None = None
        self.sequencer: Sequencer | None = None
        self.scenario: Scenario | None = None
        self._events: list[dict] = []

    def reset(self, scenario_seed: int, gen_cfg: TaskGenConfig | None = None) -> dict[str, str]:
        return self.reset_scenario(generate(gen_cfg or TaskGenConfig(), scenario_seed))

    def reset_scenario(self, scenario: Scenario) -> dict[str, str]:
        self.scenario = scenario
        cfg = EnvConfig(**asdict(self.cfg))
        cfg.max_ticks = min(cfg.max_ticks, scenario.max_ticks_auto)
        self.world = World(
            seed=scenario.seed,
            cfg=cfg,
            tasks=scenario.tasks,
            agents=scenario.agents,
            failure_schedule=scenario.failure_schedule,
            max_ticks=cfg.max_ticks,
        )
        self._events = []
        self.sequencer = Sequencer(self.world, self._events)
        self._events.append(
            {
                "tick": 0,
                "type": "reset",
                "scenario_json": scenario.to_json(),
                "env_cfg": asdict(cfg),
                "lb_makespan": scenario.lb_makespan,
                "max_ticks": cfg.max_ticks,
            }
        )
        return self.observe()

    def observe(self) -> dict[str, str]:
        self._require_world()
        context = prepare_observation_context(self.world)
        return {agent_id: render_observation(self.world, agent_id, context=context) for agent_id in sorted(self.world.agents)}

    def step(self, actions: dict[str, str]) -> tuple[dict[str, str], dict[str, Result], bool, dict]:
        world = self._require_world()
        parsed: dict[str, Action] = {}
        for agent_id, raw_text in actions.items():
            if agent_id not in world.agents:
                continue
            inc = world.agents[agent_id].inc
            try:
                parsed[agent_id] = parse_action(raw_text, agent=agent_id, inc=inc)
            except ParseError:
                raw_line = raw_text.strip().splitlines()[-1][:200] if raw_text.strip() else ""
                parsed[agent_id] = Action(agent=agent_id, inc=inc, kind="parse_error", args=(), raw=raw_line)
        results = self.sequencer.tick(parsed)
        done = world.end_reason is not None
        obs = {} if done else self.observe()
        info = {
            "tick": world.tick,
            "end_reason": world.end_reason,
            "metrics_partial": {"hoard_ticks": world.hoard_ticks},
        }
        return obs, results, done, info

    def snapshot(self) -> bytes:
        self._require_world()
        return pickle.dumps((self.world, self._events), protocol=4)

    def restore(self, blob: bytes) -> None:
        world, events = pickle.loads(blob)
        self.world = world
        self.cfg = world.cfg
        self._events = events
        self.sequencer = Sequencer(self.world, self._events)

    def event_log(self) -> list[dict]:
        return list(self._events)

    def score(self):
        from swarm_selforg.reward.reward import score_events

        return score_events(self._events)

    def _require_world(self) -> World:
        if self.world is None:
            raise RuntimeError("reset() must be called first")
        return self.world

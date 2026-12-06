"""JSONL event log and deterministic replay."""

from __future__ import annotations

import json
from pathlib import Path


def write_jsonl(events: list[dict], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n" for row in events)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def replay(events: list[dict]):
    """Replay raw model actions recorded in an event log.

    The reset row carries the complete deterministic scenario and environment
    configuration, so no live world object is needed.  The returned object is
    the replayed World.  Runtime system events in the log are audit output; the
    authoritative input rows are the per-tick raw actions.
    """
    from swarm_selforg.core.types import EnvConfig
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.generator import Scenario

    if not events or events[0].get("type") != "reset":
        raise ValueError("event log must start with a reset row")
    scenario = Scenario.from_json(events[0]["scenario_json"])
    cfg = EnvConfig(**events[0]["env_cfg"])
    env = SwarmEnv(cfg)
    env.reset_scenario(scenario)

    pending: dict[str, str] = {}
    for row in events[1:]:
        if row["type"] == "action_result":
            pending[row["agent"]] = (row.get("raw") or "wait") if row.get("kind") == "parse_error" else "Action: " + (row.get("raw") or "wait")
        elif row["type"] == "tick_end":
            env.step(pending)
            pending = {}
    return env.world

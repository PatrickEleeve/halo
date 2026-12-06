"""Register swarm_selforg in Halo's environment registry."""

from __future__ import annotations

from halo.environments.registry import register_environment

from .env import SwarmSelforgEnvironment

register_environment("swarm_selforg", lambda env_config: SwarmSelforgEnvironment(**env_config))

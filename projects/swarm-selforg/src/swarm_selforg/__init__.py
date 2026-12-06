"""swarm-selforg: a decentralized multi-agent coordination environment."""

__version__ = "0.1.0"

from .core.types import EnvConfig
from .env import SwarmEnv
from .gen.config import TaskGenConfig
from .gen.generator import generate

__all__ = ["EnvConfig", "SwarmEnv", "TaskGenConfig", "__version__", "generate"]

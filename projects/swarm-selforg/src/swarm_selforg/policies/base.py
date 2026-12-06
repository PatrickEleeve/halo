"""Policy protocol."""

from __future__ import annotations

from typing import Any, Protocol


class Policy(Protocol):
    def act(self, obs_text: str, agent_id: str, ctx: dict[str, Any]) -> str:
        """Return raw model-style text containing one Action line."""

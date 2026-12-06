"""OpenAI-compatible LLM policy.

This module is optional; the core environment never imports it.  API keys are
read only from the named environment variable.
"""

from __future__ import annotations

import os
from typing import Any

from swarm_selforg.text.prompts import SYSTEM_PROMPT, user_turn


class OpenAICompatPolicy:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 96,
        timeout: float = 60.0,
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("install swarm-selforg[llm] to use OpenAICompatPolicy") from exc
        api_key = os.environ.get(api_key_env, "")
        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def act(self, obs_text: str, agent_id: str, ctx: dict[str, Any]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_turn(obs_text)},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or "Action: wait"

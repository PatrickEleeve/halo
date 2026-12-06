"""Frontier LLM baseline evaluator for swarm-selforg (offline 100-state + closed-loop N=8).

Supports OpenAI, Anthropic, Gemini, and OpenRouter over stdlib HTTPS (zero extra deps),
with the exact canonical SYSTEM_PROMPT + user_turn(obs), T=0.0, max_tokens=32,
a hard USD budget guard (--max-usd 18.0), and a zero-spend --dry-run cost estimator.

Examples:
    # Check which provider keys are present (prints booleans only, never secrets)
    python scripts/run_frontier_baseline.py --check-keys

    # Zero-spend token & cost estimate for offline (100 states) + closed-loop (5 eps N=8)
    python scripts/run_frontier_baseline.py --dry-run --provider openai --model gpt-4.1

    # 5-prompt smoke cost check before full run
    python scripts/run_frontier_baseline.py --mode smoke --provider openai --model gpt-4.1

    # Full run (Mode A offline 100 states + Mode B closed-loop 5 eps N=8) under $18 cap
    python scripts/run_frontier_baseline.py --mode both --provider openai --model gpt-4.1 --max-usd 18.0
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pickle
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
from swarm_selforg.core.types import EnvConfig, TaskState
from swarm_selforg.data.llm_offline import canonical_completion, score_group
from swarm_selforg.env import SwarmEnv
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.generator import generate
from swarm_selforg.policies.heuristic import make_policy, policy_ctx
from swarm_selforg.reward.shaping import ShapingCfg
from swarm_selforg.text.grammar import ParseError, parse_action
from swarm_selforg.text.prompts import SYSTEM_PROMPT, user_turn

DEFAULT_STATES_PATH = Path("data/grpo_r2_eval/states100.pkl")
DEFAULT_OUT_DIR = Path("data/frontier_eval")

KEY_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
)

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4.1",
    "anthropic": "claude-sonnet-4-5",
    "gemini": "gemini-2.5-flash",
    "openrouter": "openai/gpt-4.1",
}

# Approximate public list prices in USD per 1M tokens: (input_per_1M, output_per_1M).
# Override with --input-price / --output-price for unlisted or updated models.
PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-6-luna": (5.00, 15.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    # Anthropic
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-7-sonnet-20250219": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    # Gemini
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    # OpenRouter aliases
    "openai/gpt-4.1": (2.00, 8.00),
    "openai/gpt-4o": (2.50, 10.00),
    "anthropic/claude-sonnet-4.5": (3.00, 15.00),
    "google/gemini-2.5-pro": (1.25, 10.00),
    "google/gemini-2.5-flash": (0.15, 0.60),
}

TRAIN_FAMILIES = ("pipeline", "fanout_fanin", "layered_random", "diamond_mesh", "scarce_cap")


class BudgetExceededError(RuntimeError):
    """Raised when actual or projected spend reaches --max-usd."""


def check_env_keys() -> dict[str, bool]:
    """Return boolean presence of each frontier API key (never reads/returns values)."""
    return {k: bool(os.environ.get(k, "").strip()) for k in KEY_ENV_VARS}


def detect_provider(keys: dict[str, bool]) -> str | None:
    if keys["OPENAI_API_KEY"]:
        return "openai"
    if keys["ANTHROPIC_API_KEY"]:
        return "anthropic"
    if keys["GEMINI_API_KEY"] or keys["GOOGLE_API_KEY"]:
        return "gemini"
    if keys["OPENROUTER_API_KEY"]:
        return "openrouter"
    return None


def resolve_api_key(provider: str) -> str:
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
    elif provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    elif provider == "gemini":
        key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    elif provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    else:
        raise ValueError(f"Unsupported provider: {provider!r}")
    if not key:
        raise RuntimeError(f"Missing API key environment variable for provider={provider!r}")
    return key


def resolve_pricing(
    model: str,
    input_price_override: float | None = None,
    output_price_override: float | None = None,
) -> tuple[float, float]:
    if input_price_override is not None and output_price_override is not None:
        return input_price_override, output_price_override
    # Conservative fallback pricing for unknown frontier models so the budget guard stays safe.
    in_p, out_p = PRICING_PER_1M_USD.get(model, (5.00, 15.00))
    return (
        input_price_override if input_price_override is not None else in_p,
        output_price_override if output_price_override is not None else out_p,
    )


def estimate_tokens(text: str) -> int:
    """Conservative ~4 chars/token estimate for dry-run and pre-call budget checks."""
    return max(1, math.ceil(len(text) / 4))


@dataclass
class CallResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class BudgetTracker:
    """Thread-safe USD spend tracker enforcing a strict hard cap."""

    def __init__(self, max_usd: float, input_per_1m: float, output_per_1m: float) -> None:
        self.max_usd = max_usd
        self.input_per_1m = input_per_1m
        self.output_per_1m = output_per_1m
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def cost_for(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_per_1m + completion_tokens * self.output_per_1m) / 1_000_000.0

    def check_before_call(self, est_prompt_tokens: int, max_tokens: int) -> None:
        projected = self.cost_for(est_prompt_tokens, max_tokens)
        with self._lock:
            if self.spent_usd + projected > self.max_usd:
                raise BudgetExceededError(
                    f"Projected spend ${self.spent_usd + projected:.4f} would exceed --max-usd ${self.max_usd:.2f} "
                    f"(spent=${self.spent_usd:.4f}, calls={self.calls})"
                )

    def record(self, prompt_tokens: int, completion_tokens: int) -> float:
        delta = self.cost_for(prompt_tokens, completion_tokens)
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.spent_usd += delta
            if self.spent_usd >= self.max_usd:
                raise BudgetExceededError(
                    f"Hard budget cap reached: ${self.spent_usd:.4f} >= --max-usd ${self.max_usd:.2f} "
                    f"(calls={self.calls})"
                )
        return delta

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "spent_usd": round(self.spent_usd, 6),
                "max_usd": self.max_usd,
                "input_per_1m_usd": self.input_per_1m,
                "output_per_1m_usd": self.output_per_1m,
            }


class FrontierClient:
    """Minimal stdlib HTTPS client for OpenAI, Anthropic, Gemini, and OpenRouter."""

    def __init__(
        self,
        provider: str,
        model: str,
        budget: BudgetTracker,
        *,
        temperature: float = 0.0,
        max_tokens: int = 32,
        reasoning_effort: str | None = None,
        timeout_s: float = 45.0,
        max_retries: int = 4,
    ) -> None:
        self.provider = provider
        self.model = model
        self.budget = budget
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._api_key = resolve_api_key(provider)

    def complete(self, obs: str) -> CallResult:
        user_content = user_turn(obs)
        est_in = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(user_content) + 16
        self.budget.check_before_call(est_in, self.max_tokens)

        url, headers, payload = self._build_request(user_content)
        body = json.dumps(payload).encode("utf-8")

        t0 = time.perf_counter()
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                latency = time.perf_counter() - t0
                text, pt, ct = self._parse_response(raw, est_in)
                self.budget.record(pt, ct)
                return CallResult(text=text, prompt_tokens=pt, completion_tokens=ct, latency_s=latency)
            except urllib.error.HTTPError as exc:
                last_err = exc
                status = exc.code
                if status in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(16.0, 1.0 * (2**attempt)))
                    continue
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except OSError:
                    err_body = "<unreadable response body>"
                raise RuntimeError(f"{self.provider} HTTP {status}: {err_body}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(16.0, 1.0 * (2**attempt)))
                    continue
                raise RuntimeError(f"{self.provider} network error: {exc}") from exc
        raise RuntimeError(f"{self.provider} request failed after retries: {last_err}")

    def _build_request(self, user_content: str) -> tuple[str, dict[str, str], dict[str, Any]]:
        if self.provider in ("openai", "openrouter"):
            url = (
                "https://api.openai.com/v1/chat/completions"
                if self.provider == "openai"
                else "https://openrouter.ai/api/v1/chat/completions"
            )
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            if self.provider == "openrouter":
                headers["X-Title"] = "swarm-selforg-frontier-baseline"
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            }
            use_completion_tokens = self.provider == "openai" and (
                self.reasoning_effort is not None
                or self.model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
            )
            if use_completion_tokens:
                payload["max_completion_tokens"] = self.max_tokens
                effort = self.reasoning_effort
                if effort is None and self.model.startswith(("gpt-5", "gpt-6")):
                    effort = "none"
                if effort is not None:
                    payload["reasoning_effort"] = effort
                if effort in (None, "none"):
                    payload["temperature"] = self.temperature
            else:
                payload["temperature"] = self.temperature
                payload["max_tokens"] = self.max_tokens
            return url, headers, payload

        if self.provider == "anthropic":
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_content}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            return url, headers, payload

        if self.provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            headers = {
                "x-goog-api-key": self._api_key,
                "Content-Type": "application/json",
            }
            payload = {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_content}]}],
                "generationConfig": {
                    "temperature": self.temperature,
                    "maxOutputTokens": self.max_tokens,
                },
            }
            return url, headers, payload

        raise ValueError(f"Unsupported provider: {self.provider!r}")

    def _parse_response(self, raw: dict[str, Any], est_in: int) -> tuple[str, int, int]:
        if self.provider in ("openai", "openrouter"):
            choices = raw.get("choices") or []
            msg = choices[0].get("message", {}) if choices else {}
            text = (msg.get("content") or "").strip()
            usage = raw.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or est_in)
            ct = int(usage.get("completion_tokens") or estimate_tokens(text))
            return text, pt, ct

        if self.provider == "anthropic":
            blocks = raw.get("content") or []
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
            usage = raw.get("usage") or {}
            pt = int(usage.get("input_tokens") or est_in)
            ct = int(usage.get("output_tokens") or estimate_tokens(text))
            return text, pt, ct

        if self.provider == "gemini":
            cands = raw.get("candidates") or []
            parts = cands[0].get("content", {}).get("parts", []) if cands else []
            text = "".join(p.get("text", "") for p in parts).strip()
            usage = raw.get("usageMetadata") or {}
            pt = int(usage.get("promptTokenCount") or est_in)
            ct = int(usage.get("candidatesTokenCount") or estimate_tokens(text))
            return text, pt, ct

        raise ValueError(f"Unsupported provider: {self.provider!r}")


def normalize_action_text(raw_text: str) -> str:
    """Keep canonical `Action: ...` line when present; preserve raw text if invalid so parser grades honestly."""
    text = raw_text.strip()
    if not text:
        return ""
    for line in text.splitlines():
        if re.match(r"^\s*Action:\s*", line):
            return canonical_completion(line.strip())
    return text.splitlines()[0].strip()


def build_n8_train_suite(episodes: int) -> list[dict[str, Any]]:
    """Build N=8 train_fam closed-loop suite matching scripts/modal_closed_loop_eval.py (seeds 600000..600009)."""
    full_10: list[dict[str, Any]] = []
    idx = 0
    for fam in TRAIN_FAMILIES:
        for _ in range(2):
            full_10.append({"split": "train_fam", "N": 8, "family": fam, "seed": 600_000 + idx})
            idx += 1
    if episodes <= 5:
        # 1 episode per family from the canonical 10-episode suite (seeds 600000, 600002, 600004, 600006, 600008).
        return full_10[::2][:episodes]
    return full_10[: min(episodes, len(full_10))]


def load_offline_states(states_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    with states_path.open("rb") as fh:
        states: list[dict[str, Any]] = pickle.load(fh)
    if limit is not None:
        return states[:limit]
    return states


def run_dry_run(
    *,
    states_path: Path,
    episodes: int,
    max_ticks: int,
    max_tokens: int,
    provider: str,
    model: str,
    max_usd: float,
    input_price: float | None,
    output_price: float | None,
) -> dict[str, Any]:
    """Estimate exact token counts and USD cost for Mode A + Mode B with zero API calls."""
    states = load_offline_states(states_path)
    sys_tok = estimate_tokens(SYSTEM_PROMPT) + 16
    off_prompt_tokens = sum(sys_tok + estimate_tokens(user_turn(s["obs"])) for s in states)
    off_calls = len(states)

    # Simulate closed-loop N=8 train_fam with backoff policy to measure realistic prompt counts and lengths.
    suite = build_n8_train_suite(episodes)
    cl_calls = 0
    cl_prompt_tokens = 0
    ep_ticks: list[int] = []
    for spec in suite:
        sc = generate(TaskGenConfig(family=spec["family"], n_agents=spec["N"], p_crash=0.05), spec["seed"])
        env = SwarmEnv(EnvConfig(max_ticks=max_ticks))
        obs = env.reset_scenario(sc)
        policies = {aid: make_policy("backoff") for aid in env.world.agents}
        done = False
        while not done:
            world = env.world
            ctx = policy_ctx(env)
            actions: dict[str, str] = {}
            for aid in sorted(world.agents):
                ag = world.agents[aid]
                if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > world.tick):
                    continue
                cl_calls += 1
                cl_prompt_tokens += sys_tok + estimate_tokens(user_turn(obs[aid]))
                actions[aid] = policies[aid].act(obs[aid], aid, ctx)
            obs, _res, done, _info = env.step(actions)
        ep_ticks.append(env.world.tick)

    # Typical completion is ~6-8 tokens ("Action: claim T004"); upper bound is max_tokens (32).
    typical_out_tok = 8
    in_p, out_p = resolve_pricing(model, input_price, output_price)

    def _calc(calls: int, p_tok: int, out_per_call: int, ip: float, op: float) -> float:
        return (p_tok * ip + (calls * out_per_call) * op) / 1_000_000.0

    off_typ_usd = _calc(off_calls, off_prompt_tokens, typical_out_tok, in_p, out_p)
    off_max_usd = _calc(off_calls, off_prompt_tokens, max_tokens, in_p, out_p)
    cl_typ_usd = _calc(cl_calls, cl_prompt_tokens, typical_out_tok, in_p, out_p)
    cl_max_usd = _calc(cl_calls, cl_prompt_tokens, max_tokens, in_p, out_p)

    # Also compute upper-bound if closed-loop episodes run all 60 ticks without early finish (~N=8 alive).
    worst_cl_calls = episodes * max_ticks * 8
    avg_cl_ptok = cl_prompt_tokens / max(1, cl_calls)
    worst_cl_ptok = int(worst_cl_calls * avg_cl_ptok)
    worst_total_usd = _calc(off_calls + worst_cl_calls, off_prompt_tokens + worst_cl_ptok, max_tokens, in_p, out_p)

    comparison = {}
    for cmp_model in ("gpt-4.1", "gpt-4.1-mini", "gpt-4o", "claude-sonnet-4-5", "claude-haiku-4-5", "gemini-2.5-pro", "gemini-2.5-flash"):
        cip, cop = PRICING_PER_1M_USD[cmp_model]
        comparison[cmp_model] = {
            "offline_100_typ_usd": round(_calc(off_calls, off_prompt_tokens, typical_out_tok, cip, cop), 4),
            "closed_loop_typ_usd": round(_calc(cl_calls, cl_prompt_tokens, typical_out_tok, cip, cop), 4),
            "combined_typ_usd": round(
                _calc(off_calls + cl_calls, off_prompt_tokens + cl_prompt_tokens, typical_out_tok, cip, cop), 4
            ),
            "combined_worst60_usd": round(
                _calc(off_calls + worst_cl_calls, off_prompt_tokens + worst_cl_ptok, max_tokens, cip, cop), 4
            ),
        }

    report = {
        "dry_run": True,
        "provider": provider,
        "model": model,
        "pricing_per_1m_usd": {"input": in_p, "output": out_p},
        "max_usd": max_usd,
        "mode_a_offline": {
            "states": off_calls,
            "est_prompt_tokens": off_prompt_tokens,
            "avg_prompt_tokens": round(off_prompt_tokens / max(1, off_calls), 1),
            "est_typ_usd": round(off_typ_usd, 4),
            "est_max_usd": round(off_max_usd, 4),
        },
        "mode_b_closed_loop": {
            "episodes": episodes,
            "seeds": [s["seed"] for s in suite],
            "backoff_avg_ticks": round(sum(ep_ticks) / max(1, len(ep_ticks)), 1),
            "est_calls_backoff_pace": cl_calls,
            "est_prompt_tokens_backoff_pace": cl_prompt_tokens,
            "avg_prompt_tokens": round(avg_cl_ptok, 1),
            "est_typ_usd": round(cl_typ_usd, 4),
            "est_max_usd": round(cl_max_usd, 4),
            "worst_case_60tick_calls": worst_cl_calls,
        },
        "combined": {
            "est_typ_usd": round(off_typ_usd + cl_typ_usd, 4),
            "est_max_usd": round(off_max_usd + cl_max_usd, 4),
            "worst_case_60tick_max_tokens_usd": round(worst_total_usd, 4),
            "fits_under_budget": worst_total_usd <= max_usd,
        },
        "model_cost_comparison_usd": comparison,
    }
    return report


def run_offline_eval(
    client: FrontierClient,
    states: list[dict[str, Any]],
    out_dir: Path,
    run_tag: str,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Mode A: 100-state offline eval scored under v2_local with v2_cap_cover_use_gated=True."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shaping = ShapingCfg(v2_cap_cover_use_gated=True)
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _query_one(st: dict[str, Any]) -> tuple[dict[str, Any], CallResult]:
        res = client.complete(st["obs"])
        return st, res

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_query_one, st) for st in states]
        for fut in concurrent.futures.as_completed(futs):
            st, res = fut.result()
            action_text = normalize_action_text(res.text)
            try:
                parsed = parse_action(action_text, agent=st["agent"], inc=0)
                parse_ok = True
                verb = parsed.kind
            except ParseError:
                parse_ok = False
                verb = "parse_error"

            branches, rewards = score_group(st, [action_text], rule="v2_local", probe_k=5, shaping=shaping)
            br = branches[0]
            rows.append(
                {
                    "id": st["id"],
                    "family": st["family"],
                    "seed": st["seed"],
                    "tick": st["tick"],
                    "agent": st["agent"],
                    "raw_text": res.text,
                    "action": action_text,
                    "parse_ok": parse_ok,
                    "verb": verb,
                    "v2_r": float(rewards[0]),
                    "first_status": br["first_status"],
                    "first_code": br["first_code"],
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "latency_s": round(res.latency_s, 3),
                }
            )

    # Preserve deterministic state ordering in saved JSONL
    order = {st["id"]: i for i, st in enumerate(states)}
    rows.sort(key=lambda r: order.get(r["id"], 0))

    jsonl_path = out_dir / f"{run_tag}_offline.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    n = max(1, len(rows))
    invalid = sum(1 for r in rows if not r["parse_ok"] or r["first_status"] == "parse_error")
    valid_rows = [r for r in rows if r["parse_ok"] and r["first_status"] != "parse_error"]
    denied = sum(1 for r in valid_rows if r["first_status"] == "denied")
    viol_depth = sum(1 for r in valid_rows if r["first_code"] == "viol_depth")
    unknown_task = sum(1 for r in valid_rows if r["first_code"] == "unknown_task")
    unknown_agent = sum(1 for r in valid_rows if r["first_code"] == "unknown_agent")
    verbs = Counter(r["verb"] for r in rows)

    summary = {
        "mode": "offline",
        "provider": client.provider,
        "model": client.model,
        "n_states": len(rows),
        "invalid_rate": round(invalid / n, 4),
        "mean_v2_reward_gated_all": round(sum(r["v2_r"] for r in rows) / n, 5),
        "mean_v2_reward_gated_valid": round(
            sum(r["v2_r"] for r in valid_rows) / max(1, len(valid_rows)), 5
        ),
        "denied_first_rate": round(denied / max(1, len(valid_rows)), 4),
        "viol_depth_denials": viol_depth,
        "unknown_task_denials": unknown_task,
        "unknown_agent_denials": unknown_agent,
        "verbs": dict(verbs.most_common()),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "budget": client.budget.summary(),
        "output_jsonl": str(jsonl_path),
    }
    summary_path = out_dir / f"{run_tag}_offline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_closed_loop_eval(
    client: FrontierClient,
    episodes: int,
    max_ticks: int,
    out_dir: Path,
    run_tag: str,
    *,
    workers: int = 8,
) -> dict[str, Any]:
    """Mode B: Closed-loop N=8 train_fam rollout matching scripts/modal_closed_loop_eval.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = build_n8_train_suite(episodes)
    t0 = time.perf_counter()

    ep_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for spec in suite:
            sc = generate(TaskGenConfig(family=spec["family"], n_agents=spec["N"], p_crash=0.05), spec["seed"])
            env = SwarmEnv(EnvConfig(max_ticks=max_ticks))
            obs = env.reset_scenario(sc)
            st = {
                "total_actions": 0,
                "parse_errors": 0,
                "denied": 0,
                "guard_viols": 0,
                "grants_ok": 0,
                "reclaims_ok": 0,
            }
            done = False
            while not done:
                world = env.world
                active_aids = [
                    aid
                    for aid in sorted(world.agents)
                    if world.agents[aid].alive
                    and (world.agents[aid].frozen_until is None or world.agents[aid].frozen_until <= world.tick)
                ]
                if not active_aids:
                    break

                futs = {aid: pool.submit(client.complete, obs[aid]) for aid in active_aids}
                acts: dict[str, str] = {}
                for aid, fut in futs.items():
                    res = fut.result()
                    acts[aid] = normalize_action_text(res.text)

                obs, results, done, _info = env.step(acts)
                for r in results.values():
                    st["total_actions"] += 1
                    if r.status == "parse_error":
                        st["parse_errors"] += 1
                    elif r.status == "denied":
                        st["denied"] += 1
                        if r.code in GUARD_VIOLATION_CODES:
                            st["guard_viols"] += 1
                    elif r.status == "ok":
                        if r.kind == "grant":
                            st["grants_ok"] += 1
                        elif r.kind == "reclaim":
                            st["reclaims_ok"] += 1

            world = env.world
            n_tasks = max(1, len(world.tasks))
            n_done = sum(1 for t in world.tasks.values() if t.state == TaskState.DONE)
            dl_tasks = [t for t in world.tasks.values() if t.deadline is not None]
            dl_miss = sum(1 for t in dl_tasks if t.state != TaskState.DONE)
            evts = env.event_log()
            ep_rows.append(
                {
                    **spec,
                    "G": round(n_done / n_tasks, 4),
                    "n_done": n_done,
                    "n_tasks": n_tasks,
                    "deadline_miss_rate": round((dl_miss / len(dl_tasks)) if dl_tasks else 0.0, 4),
                    "ticks": world.tick,
                    "causal_peer_done": sum(
                        1 for e in evts if e.get("type") == "task_done" and e.get("causal_enablers")
                    ),
                    "handoffs_committed": sum(1 for e in evts if e.get("type") == "txn_committed"),
                    **st,
                }
            )
            print(
                f"[closed-loop] seed={spec['seed']} ({spec['family']}) G={ep_rows[-1]['G']:.1%} "
                f"ticks={world.tick} spent=${client.budget.spent_usd:.3f}",
                flush=True,
            )

    n = max(1, len(ep_rows))
    tot_acts = max(1, sum(r["total_actions"] for r in ep_rows))
    summary = {
        "mode": "closed_loop",
        "provider": client.provider,
        "model": client.model,
        "split": "train_fam_N8",
        "episodes": len(ep_rows),
        "completion_rate": round(sum(r["G"] for r in ep_rows) / n, 4),
        "deadline_miss_rate": round(sum(r["deadline_miss_rate"] for r in ep_rows) / n, 4),
        "avg_ticks": round(sum(r["ticks"] for r in ep_rows) / n, 1),
        "parse_err_rate": round(sum(r["parse_errors"] for r in ep_rows) / tot_acts, 4),
        "denied_rate": round(sum(r["denied"] for r in ep_rows) / tot_acts, 4),
        "guard_viol_rate": round(sum(r["guard_viols"] for r in ep_rows) / tot_acts, 4),
        "grants_ok_per_ep": round(sum(r["grants_ok"] for r in ep_rows) / n, 2),
        "causal_peer_done_per_ep": round(sum(r["causal_peer_done"] for r in ep_rows) / n, 2),
        "handoffs_committed_per_ep": round(sum(r["handoffs_committed"] for r in ep_rows) / n, 2),
        "reclaims_ok_per_ep": round(sum(r["reclaims_ok"] for r in ep_rows) / n, 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "budget": client.budget.summary(),
        "episode_rows": ep_rows,
    }
    out_path = out_dir / f"{run_tag}_closed_loop.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["output_json"] = str(out_path)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Frontier LLM baseline runner for swarm-selforg.")
    p.add_argument(
        "--mode",
        choices=("smoke", "offline", "closed_loop", "both"),
        default="both",
        help="Evaluation mode: smoke (5 offline prompts), offline (100 states), closed_loop (N=8), or both.",
    )
    p.add_argument(
        "--provider",
        choices=("auto", "openai", "anthropic", "gemini", "openrouter"),
        default="auto",
        help="Frontier API provider (default: auto-detect from environment).",
    )
    p.add_argument("--model", default=None, help="Model ID (defaults to provider's flagship model).")
    p.add_argument("--states-path", type=Path, default=DEFAULT_STATES_PATH, help="Path to states100.pkl.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for gitignored run artifacts.")
    p.add_argument("--episodes", type=int, default=5, help="Closed-loop N=8 train_fam episodes (1..10, default 5).")
    p.add_argument("--max-ticks", type=int, default=60, help="Closed-loop episode horizon (default 60).")
    p.add_argument("--max-tokens", type=int, default=32, help="Max completion tokens per turn (default 32).")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default 0.0).")
    p.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default=None,
        help="Optional reasoning_effort for OpenAI reasoning/GPT-5/GPT-6 models.",
    )
    p.add_argument("--max-usd", type=float, default=18.0, help="Hard USD budget cap (default 18.0).")
    p.add_argument("--input-price", type=float, default=None, help="Override input USD per 1M tokens.")
    p.add_argument("--output-price", type=float, default=None, help="Override output USD per 1M tokens.")
    p.add_argument("--workers", type=int, default=4, help="Max concurrent API requests (default 4).")
    p.add_argument("--limit", type=int, default=None, help="Optional limit on offline states.")
    p.add_argument("--dry-run", action="store_true", help="Estimate tokens and USD cost with zero API calls.")
    p.add_argument("--check-keys", action="store_true", help="Print boolean presence of frontier API keys and exit.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    keys = check_env_keys()

    if args.check_keys:
        for k, present in keys.items():
            print(f"{k}={present}")
        return 0

    provider = args.provider
    if provider == "auto":
        provider = detect_provider(keys) or ("openai" if args.dry_run else None)
        if provider is None:
            print("No frontier API key found in environment. Set one of:", ", ".join(KEY_ENV_VARS))
            return 2

    model = args.model or DEFAULT_MODELS[provider]

    if args.dry_run:
        report = run_dry_run(
            states_path=args.states_path,
            episodes=args.episodes,
            max_ticks=args.max_ticks,
            max_tokens=args.max_tokens,
            provider=provider,
            model=model,
            max_usd=args.max_usd,
            input_price=args.input_price,
            output_price=args.output_price,
        )
        print(json.dumps(report, indent=2))
        return 0

    in_p, out_p = resolve_pricing(model, args.input_price, args.output_price)
    budget = BudgetTracker(max_usd=args.max_usd, input_per_1m=in_p, output_per_1m=out_p)
    client = FrontierClient(
        provider=provider,
        model=model,
        budget=budget,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
    run_tag = f"{provider}_{safe_model}"

    results: dict[str, Any] = {"provider": provider, "model": model}
    if args.mode == "smoke":
        states = load_offline_states(args.states_path, limit=args.limit or 5)
        results["smoke"] = run_offline_eval(client, states, args.out_dir, f"{run_tag}_smoke", workers=1)
    if args.mode in ("offline", "both"):
        states = load_offline_states(args.states_path, limit=args.limit)
        results["offline"] = run_offline_eval(client, states, args.out_dir, run_tag, workers=args.workers)
    if args.mode in ("closed_loop", "both"):
        results["closed_loop"] = run_closed_loop_eval(
            client,
            episodes=args.episodes,
            max_ticks=args.max_ticks,
            out_dir=args.out_dir,
            run_tag=run_tag,
            workers=min(8, max(1, args.workers)),
        )

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

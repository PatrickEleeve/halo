"""CPU unit tests for online env-GRPO preparation (halo_env, YAML config, Modal dataset helper)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from swarm_selforg.core.types import AgentState, Task, TaskState
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.generator import Scenario

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "halo" / "env-grpo-qwen3-4b-instruct-2507.yaml"
MODAL_SCRIPT_PATH = REPO_ROOT / "scripts" / "modal_online_grpo.py"


@dataclass
class _StubMessage:
    role: str
    content: str

    @classmethod
    def user(cls, content: str) -> _StubMessage:
        return cls(role="user", content=content)


@dataclass
class _StubTrajectory:
    messages: list[_StubMessage]
    context: dict[str, Any]
    system_prompt: str
    info: dict[str, Any]
    done: bool = False

    def add_message(self, msg: _StubMessage) -> None:
        self.messages.append(msg)


@dataclass
class _StubStepOutcome:
    trajectory: _StubTrajectory
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class _StubEpisodeGrade:
    objective: float
    shaping: dict[str, float]


class _StubEnvironmentBase:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._trajectories: dict[int, _StubTrajectory] = {}

    def _init_trajectory(self, initial_user: str, context: dict[str, Any], *, system_prompt: str, extra_info: dict[str, Any]):
        traj = _StubTrajectory(
            messages=[_StubMessage.user(initial_user)],
            context=dict(context),
            system_prompt=system_prompt,
            info=dict(extra_info),
        )
        self._trajectories[0] = traj
        return traj

    def _recover_empty_turn(self, trajectory: _StubTrajectory) -> _StubStepOutcome:
        trajectory.add_message(_StubMessage.user(getattr(self, "EMPTY_TURN_NUDGE", "empty")))
        return _StubStepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={"recovered": "empty"})

    def _recover_length_cutoff(self, trajectory: _StubTrajectory, *, in_tool_call: bool = False) -> _StubStepOutcome:
        trajectory.add_message(_StubMessage.user(getattr(self, "LENGTH_CUTOFF_NUDGE", "cut")))
        return _StubStepOutcome(
            trajectory=trajectory,
            reward=0.0,
            done=False,
            truncated=False,
            info={"recovered": "length", "in_tool_call": in_tool_call},
        )

    def rollout_metrics(self, trajectory: _StubTrajectory) -> dict[str, float]:
        return {"turns": float(len(trajectory.messages))}


@pytest.fixture()
def halo_env_cls(monkeypatch: pytest.MonkeyPatch):
    """Import SwarmSelforgEnvironment with minimal stubbed halo.* modules, restored after test."""
    halo_mod = types.ModuleType("halo")
    env_pkg = types.ModuleType("halo.environments")
    env_base_mod = types.ModuleType("halo.environments.environment_base")
    episodes_pkg = types.ModuleType("halo.environments.episodes")
    scoring_mod = types.ModuleType("halo.environments.episodes.episode_scoring")
    messages_mod = types.ModuleType("halo.environments.episodes.messages")
    inference_pkg = types.ModuleType("halo.inference")
    response_mod = types.ModuleType("halo.inference.response")
    rewards_pkg = types.ModuleType("halo.rewards")
    samples_mod = types.ModuleType("halo.rewards.samples")

    env_base_mod.EnvironmentBase = _StubEnvironmentBase
    scoring_mod.EpisodeGrade = _StubEpisodeGrade
    messages_mod.Message = _StubMessage
    messages_mod.StepOutcome = _StubStepOutcome
    response_mod.ENGINE_CUT_FINISH_REASONS = frozenset({"length"})
    samples_mod.CUT_TOOL_CALLS_KEY = "cut_tool_calls"

    stub_modules = {
        "halo": halo_mod,
        "halo.environments": env_pkg,
        "halo.environments.environment_base": env_base_mod,
        "halo.environments.episodes": episodes_pkg,
        "halo.environments.episodes.episode_scoring": scoring_mod,
        "halo.environments.episodes.messages": messages_mod,
        "halo.inference": inference_pkg,
        "halo.inference.response": response_mod,
        "halo.rewards": rewards_pkg,
        "halo.rewards.samples": samples_mod,
    }
    for name, mod in stub_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "swarm_selforg.halo_env.env", raising=False)

    env_mod = importlib.import_module("swarm_selforg.halo_env.env")
    yield env_mod.SwarmSelforgEnvironment
    monkeypatch.delitem(sys.modules, "swarm_selforg.halo_env.env", raising=False)


def _load_modal_online_module():
    spec = importlib.util.spec_from_file_location("modal_online_grpo_under_test", MODAL_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scarce_cap_scenario(n_agents: int = 4) -> Scenario:
    tasks = {
        "T000": Task("T000", "s0", 3, (), None, state=TaskState.OPEN),
        "T001": Task("T001", "s0", 3, (), None, state=TaskState.OPEN),
        "T002": Task("T002", "s1", 3, (), None, state=TaskState.OPEN),
    }
    agents = {
        f"A{i:02d}": AgentState(f"A{i:02d}", frozenset({"s0", "s1"} if i == 0 else {"s1"}))
        for i in range(n_agents)
    }
    return Scenario(
        seed=800_001,
        cfg=TaskGenConfig(family="scarce_cap", n_agents=n_agents),
        tasks=tasks,
        agents=agents,
        failure_schedule={},
        critical_path=3,
        work_total=9,
        lb_makespan=3,
        earliest_finish={t: 3 for t in tasks},
        max_ticks_auto=60,
    )


def test_halo_env_defaults_horizon_60_and_use_gated_true(halo_env_cls):
    env = halo_env_cls()
    assert env.DEFAULT_MAX_TURNS == 72
    assert env.env_cfg["max_ticks"] == 60
    assert env.shaping_cfg.v2_cap_cover_use_gated is True

    env_override = halo_env_cls(env_cfg={"max_ticks": 45}, reward_cfg={"v2_cap_cover_use_gated": False})
    assert env_override.env_cfg["max_ticks"] == 45
    assert env_override.shaping_cfg.v2_cap_cover_use_gated is False


def test_halo_env_reset_step_and_full_60_tick_horizon(halo_env_cls, monkeypatch: pytest.MonkeyPatch):
    scenario = _scarce_cap_scenario(n_agents=4)
    env_mod = sys.modules["swarm_selforg.halo_env.env"]
    monkeypatch.setattr(env_mod, "generate", lambda _cfg, _seed: scenario)

    # Omit max_ticks so the default (60) is exercised; raise stall_ticks so idle waits reach horizon
    env = halo_env_cls(teammate_policy="heuristic:idle", env_cfg={"stall_ticks": 100})
    gen_cfg = TaskGenConfig(family="scarce_cap", n_agents=4, p_crash=0.0)
    context = {
        "family": "scarce_cap",
        "seed": 800_000,
        "gen_cfg_json": gen_cfg.to_json(),
        "focal_agent": "A00",
        "teammate_seed": 800_000,
    }
    traj = env._reset_single("test prompt", context)
    assert traj.info["swarm"].cfg.max_ticks == 60
    assert traj.info["swarm"].world.cfg.max_ticks == 60
    assert traj.info["focal"] == "A00"

    # Empty turn & length cutoff recover without advancing tick
    empty_out = env._step_single(traj, "   ", {})
    assert not empty_out.done
    assert traj.info["swarm"].world.tick == 0
    cut_out = env._step_single(traj, "Action: wait", {"finish_reason": "length"})
    assert not cut_out.done
    assert traj.info["swarm"].world.tick == 0

    # Stepping `wait` with idle teammates runs past 30 ticks and terminates at tick 60
    ticks_seen = 0
    done = False
    while not done and ticks_seen < 65:
        out = env._step_single(traj, "Action: wait", {})
        ticks_seen += 1
        done = out.done
    assert done is True
    assert ticks_seen == 60
    assert traj.info["swarm"].world.tick == 60

    grade = env._grade_episode(traj)
    assert isinstance(grade.objective, float)
    assert "local" in grade.shaping
    assert "outcome/v2_local" in traj.info["swarm_metrics"]
    assert "outcome/G" in traj.info["swarm_metrics"]

    # After _release_episode drops the live env, rollout_metrics still returns cached scores
    env._release_episode(0)
    assert "swarm" not in traj.info
    metrics = env.rollout_metrics(traj)
    assert metrics["outcome/v2_local"] == traj.info["swarm_metrics"]["outcome/v2_local"]


def test_halo_env_use_gated_true_blocks_unused_grant_windfall(halo_env_cls, monkeypatch: pytest.MonkeyPatch):
    scenario = _scarce_cap_scenario(n_agents=4)
    env_mod = sys.modules["swarm_selforg.halo_env.env"]
    monkeypatch.setattr(env_mod, "generate", lambda _cfg, _seed: scenario)

    ctx = {"family": "scarce_cap", "seed": 800_001, "focal_agent": "A00", "teammate_seed": 800_001}

    # With default v2_cap_cover_use_gated=True, an unused grant to an idle peer gives 0.0 step_dphi
    env_gated = halo_env_cls(teammate_policy="heuristic:idle")
    traj_gated = env_gated._reset_single("prompt", ctx)
    env_gated._step_single(traj_gated, "Action: grant A01 s0 0", {})
    assert len(traj_gated.info["v2_records"]) == 1
    assert traj_gated.info["v2_records"][0]["step_dphi"] == pytest.approx(0.0, abs=1e-12)
    grade_gated = env_gated._grade_episode(traj_gated)

    # With v2_cap_cover_use_gated=False, the same unused grant earns +v2_cap_cover_unit (+0.04)
    env_ungated = halo_env_cls(teammate_policy="heuristic:idle", reward_cfg={"v2_cap_cover_use_gated": False})
    traj_ungated = env_ungated._reset_single("prompt", ctx)
    env_ungated._step_single(traj_ungated, "Action: grant A01 s0 0", {})
    assert traj_ungated.info["v2_records"][0]["step_dphi"] == pytest.approx(0.04, abs=1e-12)
    grade_ungated = env_ungated._grade_episode(traj_ungated)

    assert grade_gated.shaping["local"] < grade_ungated.shaping["local"]


def test_env_grpo_yaml_config_contract():
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["model_name_or_path"] == "/mnt/out/grpo/r2_kl08/merged"
    assert cfg["environment_type"] == "swarm_selforg"
    assert cfg["environment_kwargs"]["env_cfg"]["max_ticks"] == 60
    assert cfg["environment_kwargs"]["reward_cfg"]["v2_cap_cover_use_gated"] is True
    assert cfg["max_turns"] > cfg["environment_kwargs"]["env_cfg"]["max_ticks"]
    assert cfg["beta"] == pytest.approx(0.05)
    assert "warmup_ratio" not in cfg
    assert cfg["warmup_steps"] > 0
    assert cfg["max_prompt_length"] == 1024
    assert cfg["max_completion_length"] == 48
    assert cfg["use_peft"] is True
    assert cfg["lora_r"] == 64
    assert cfg["lora_alpha"] == 128
    assert set(cfg["lora_target_modules"]) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }


def test_modal_online_grpo_dataset_and_config_helpers(tmp_path: Path):
    mod = _load_modal_online_module()

    with pytest.raises(ValueError, match="800000"):
        mod.build_online_grpo_rows(seed_start=799_999, episodes_per_family=1)

    out_jsonl = tmp_path / "env_grpo_train.jsonl"
    rows = mod.generate_online_grpo_dataset(
        out_jsonl,
        seed_start=800_000,
        episodes_per_family=2,
        n_agents_list=(8, 16),
    )
    assert len(rows) == 2 * 5 * 2  # 2 scales * 5 train families * 2 episodes
    seeds = [r["seed"] for r in rows]
    assert min(seeds) >= 800_000
    assert len(set(seeds)) == len(seeds)

    loaded = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == len(rows)
    required_fields = {"prompt", "family", "seed", "gen_cfg_json", "focal_agent", "teammate_seed"}
    assert all(required_fields.issubset(r.keys()) for r in loaded)
    assert TaskGenConfig.from_json(loaded[0]["gen_cfg_json"]).p_crash == pytest.approx(0.05)

    cfg = mod.build_online_grpo_config()
    assert cfg["model_name_or_path"] == "/mnt/out/grpo/r2_kl08/merged"
    assert cfg["environment_kwargs"]["env_cfg"]["max_ticks"] == 60
    assert cfg["environment_kwargs"]["reward_cfg"]["v2_cap_cover_use_gated"] is True
    assert cfg["beta"] == pytest.approx(0.05)
    assert "warmup_ratio" not in cfg
    assert cfg["warmup_steps"] == 10
    assert cfg["max_prompt_length"] == 1024
    assert cfg["max_completion_length"] == 48
    assert cfg["lora_r"] == 64
    assert cfg["lora_alpha"] == 128

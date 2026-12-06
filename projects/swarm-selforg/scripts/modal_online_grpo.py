"""Launch Online Environmental GRPO on Modal using Halo 1.3.0 (hopper-1.3.0).

Starts from the merged Offline GRPO r2-fix checkpoint on volume `swarm-selforg-sft`
(`/mnt/out/grpo/r2_kl08/merged`), trains in `swarm_selforg` with `max_ticks=60` and
`v2_cap_cover_use_gated=True`, streams logs live, and enforces a hard Modal timeout.

Usage:
    # Generate dataset locally (CPU, disjoint seeds 800000+):
    python scripts/modal_online_grpo.py --out data/env_grpo_train.jsonl --episodes-per-family 40

    # Dry-run on Modal (validates model, dataset, config, and env registration; no training):
    MODAL_PROFILE=halo modal run scripts/modal_online_grpo.py --dry-run

    # Launch online env-GRPO on Modal (hard timeout default 45 min):
    MODAL_PROFILE=halo modal run scripts/modal_online_grpo.py
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.families import TRAIN_FAMILIES

try:
    import modal
except ImportError:  # pragma: no cover - allows CPU dataset-gen & unit tests without modal
    modal = None

DEFAULT_MODEL = "/mnt/out/grpo/r2_kl08/merged"
HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
ONLINE_GRPO_GPU = os.environ.get("ONLINE_GRPO_GPU", "H100")
TIMEOUT_MIN = int(os.environ.get("ONLINE_GRPO_TIMEOUT_MIN", "45"))
MIN_ONLINE_SEED = 800_000
ALL_LINEAR_LORA = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _gpu_count(gpu_spec: str) -> int:
    if ":" not in gpu_spec:
        return 1
    suffix = gpu_spec.rsplit(":", 1)[1].strip()
    return int(suffix) if suffix.isdigit() else 1


def build_online_grpo_rows(
    *,
    families: list[str] | tuple[str, ...] | None = None,
    seed_start: int = MIN_ONLINE_SEED,
    episodes_per_family: int = 40,
    n_agents_list: tuple[int, ...] | list[int] = (8, 16),
    p_crash: float = 0.05,
) -> list[dict[str, Any]]:
    """Build stratified env-GRPO prompt/context rows with strictly disjoint seeds (800000+)."""
    if seed_start < MIN_ONLINE_SEED:
        raise ValueError(f"seed_start must be >= {MIN_ONLINE_SEED} to stay disjoint from SFT/offline/eval seeds")
    if episodes_per_family <= 0:
        raise ValueError("episodes_per_family must be positive")
    fams = list(families) if families is not None else list(TRAIN_FAMILIES)
    rows: list[dict[str, Any]] = []
    for n_idx, n_agents in enumerate(n_agents_list):
        for fam_idx, family in enumerate(fams):
            for offset in range(episodes_per_family):
                seed = seed_start + n_idx * 10_000 + fam_idx * 1_000 + offset
                focal_index = offset % n_agents
                cfg = TaskGenConfig(family=family, n_agents=n_agents, p_crash=p_crash)
                rows.append(
                    {
                        "prompt": f"swarm_selforg family={family} n={n_agents} seed={seed} focal=A{focal_index:02d}",
                        "family": family,
                        "seed": seed,
                        "gen_cfg_json": cfg.to_json(),
                        "focal_agent": f"A{focal_index:02d}",
                        "teammate_seed": seed,
                        "difficulty": "easy" if n_agents <= 8 else "medium",
                    }
                )
    return rows


def generate_online_grpo_dataset(
    out_path: Path,
    *,
    families: list[str] | tuple[str, ...] | None = None,
    seed_start: int = MIN_ONLINE_SEED,
    episodes_per_family: int = 40,
    n_agents_list: tuple[int, ...] | list[int] = (8, 16),
    p_crash: float = 0.05,
) -> list[dict[str, Any]]:
    """Generate and write env_grpo_train.jsonl using disjoint seeds 800000+."""
    rows = build_online_grpo_rows(
        families=families,
        seed_start=seed_start,
        episodes_per_family=episodes_per_family,
        n_agents_list=n_agents_list,
        p_crash=p_crash,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in rows)
    return rows


def build_online_grpo_config(
    *,
    model_name_or_path: str = DEFAULT_MODEL,
    dataset_path: str = "/mnt/out/online_grpo/r1/env_grpo_train.jsonl",
    output_dir: str = "/mnt/out/online_grpo/r1/model",
    kl_beta: float = 0.05,
    lr: float = 1.0e-6,
    warmup_steps: int = 10,
    max_steps: int = 60,
    per_device_bs: int = 2,
    grad_accum: int = 8,
    num_generations: int = 8,
    max_ticks: int = 60,
    max_turns: int = 72,
    rollout_temperature: float = 0.8,
) -> dict[str, Any]:
    """Construct the Halo environmental GRPO YAML dict (no warmup_ratio, horizon=60, use_gated=True)."""
    if max_turns <= max_ticks:
        raise ValueError(f"max_turns ({max_turns}) must exceed max_ticks ({max_ticks}) for nudge-turn headroom")
    return {
        "model_name_or_path": model_name_or_path,
        "dataset": dataset_path,
        "output_dir": output_dir,
        "environment_type": "swarm_selforg",
        "max_turns": max_turns,
        "rewards": [{"source": "environment"}],
        "environment_kwargs": {
            "teammate_policy": "heuristic:mix",
            "teammate_mix": {"greedy": 0.4, "backoff": 0.4, "random": 0.1, "idle": 0.1},
            "env_cfg": {"max_ticks": max_ticks, "lease_ttl": 4, "max_claims": 2},
            "reward_cfg": {"rule": "v2_local", "v2_cap_cover_use_gated": True},
        },
        "rollout_thinking": True,  # Qwen3-4B-Instruct-2507 is non-thinking (no <think> switch in chat_template)
        "rollout_temperature": rollout_temperature,
        "rollout_max_tokens": 48,
        "rollout_max_episode_tokens": 24576,
        "max_prompt_length": 1024,
        "max_completion_length": 48,
        "num_generations": num_generations,
        "scale_rewards": "batch",
        "drop_degenerate_groups": True,
        "beta": kl_beta,
        "per_device_train_batch_size": per_device_bs,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "num_train_epochs": 1.0,
        "max_steps": max_steps,
        "use_peft": True,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_target_modules": list(ALL_LINEAR_LORA),
        "gradient_checkpointing": True,
        "bf16": True,
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": max(10, max_steps // 2),
        "save_total_limit": 2,
        "save_completions": True,
        "context_fields": ["family", "seed", "gen_cfg_json", "focal_agent", "teammate_seed"],
        "seed": 0,
    }


if modal is not None:
    app = modal.App("swarm-selforg-online-grpo")
    hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
    sft_vol = modal.Volume.from_name("swarm-selforg-sft")

    image = (
        modal.Image.from_registry(HALO_IMAGE)
        .entrypoint([])
        .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
        .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
        .env({"HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
        .add_local_python_source("swarm_selforg")
    )

    @app.function(
        image=image,
        gpu=ONLINE_GRPO_GPU,
        cpu=8,
        memory=65536,
        timeout=TIMEOUT_MIN * 60,
        volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
    )
    def train_online_grpo(
        model_path: str = DEFAULT_MODEL,
        run_dir: str = "/mnt/out/online_grpo/r1",
        dataset_path: str = "",
        seed_start: int = MIN_ONLINE_SEED,
        episodes_per_family: int = 40,
        n_agents_csv: str = "8,16",
        kl_beta: float = 0.05,
        lr: float = 1.0e-6,
        warmup_steps: int = 10,
        max_steps: int = 60,
        per_device_bs: int = 2,
        grad_accum: int = 8,
        num_generations: int = 8,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        import torch
        import yaml
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        run_root = Path(run_dir)
        out_model_dir = run_root / "model"
        final_adapter_dir = run_root / "final"
        merged_dir = run_root / "merged"
        log_path = run_root / "train.log"
        resolved_dataset = Path(dataset_path) if dataset_path else (run_root / "env_grpo_train.jsonl")

        if not Path(model_path).exists():
            raise RuntimeError(f"Starting model path does not exist on volume: {model_path}")

        if out_model_dir.exists():
            if any(out_model_dir.glob("checkpoint-*")) or (out_model_dir / "adapter_config.json").exists():
                raise RuntimeError(f"Fresh output_dir required, but {out_model_dir} already has checkpoints!")
            shutil.rmtree(out_model_dir)

        run_root.mkdir(parents=True, exist_ok=True)
        n_agents_list = [int(x.strip()) for x in n_agents_csv.split(",") if x.strip()]
        if not resolved_dataset.exists():
            rows = generate_online_grpo_dataset(
                resolved_dataset,
                seed_start=seed_start,
                episodes_per_family=episodes_per_family,
                n_agents_list=n_agents_list,
            )
            print(
                f"[online-grpo] Generated {len(rows)} rows -> {resolved_dataset} "
                f"(seeds>={seed_start}, N={n_agents_list})",
                flush=True,
            )
        else:
            n_rows = sum(1 for _ in resolved_dataset.open("r", encoding="utf-8"))
            print(f"[online-grpo] Reusing existing dataset {resolved_dataset} ({n_rows} rows)", flush=True)

        cfg = build_online_grpo_config(
            model_name_or_path=model_path,
            dataset_path=str(resolved_dataset),
            output_dir=str(out_model_dir),
            kl_beta=kl_beta,
            lr=lr,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            per_device_bs=per_device_bs,
            grad_accum=grad_accum,
            num_generations=num_generations,
        )
        assert "warmup_ratio" not in cfg, "Halo rejects warmup_ratio; use warmup_steps"
        cfg_path = Path("/tmp/online_grpo.yaml")
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"[online-grpo] Config:\n{cfg_path.read_text(encoding='utf-8')}", flush=True)

        if dry_run:
            import swarm_selforg.halo_env.register  # noqa: F401

            sft_vol.commit()
            return {
                "dry_run": True,
                "model_path": model_path,
                "dataset_path": str(resolved_dataset),
                "output_dir": str(out_model_dir),
                "gpu": ONLINE_GRPO_GPU,
                "elapsed_s": round(time.time() - t0, 1),
            }

        nproc = _gpu_count(ONLINE_GRPO_GPU)
        run_cwd = "/workspace"
        cmd = [
            "torchrun",
            f"--nproc_per_node={nproc}",
            "-m",
            "swarm_selforg.halo_env.train_env_grpo",
            str(cfg_path),
        ]
        print(f"[online-grpo] Running (cwd={run_cwd}): {' '.join(cmd)}", flush=True)
        t_train = time.time()
        proc = subprocess.Popen(
            cmd,
            cwd=run_cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        with log_path.open("w", encoding="utf-8") as lfh:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lfh.write(line)
        rc = proc.wait()
        train_s = time.time() - t_train
        print(f"[online-grpo] torchrun exited with code {rc} in {train_s:.1f}s", flush=True)
        if rc != 0:
            sft_vol.commit()
            raise RuntimeError(f"Online env-GRPO training failed with exit code {rc}")

        adapter_src = out_model_dir
        if not (adapter_src / "adapter_config.json").exists():
            ckpts = sorted(out_model_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if ckpts and (ckpts[-1] / "adapter_config.json").exists():
                adapter_src = ckpts[-1]
        if not (adapter_src / "adapter_config.json").exists():
            sft_vol.commit()
            raise RuntimeError(f"Training completed without saving adapter_config.json in {out_model_dir}")

        if final_adapter_dir.exists():
            shutil.rmtree(final_adapter_dir)
        shutil.copytree(adapter_src, final_adapter_dir)

        print(f"[online-grpo] Merging LoRA adapter -> {merged_dir} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_path)
        base = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="cpu")
        peft_model = PeftModel.from_pretrained(base, str(adapter_src))
        merged = peft_model.merge_and_unload()
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tok.save_pretrained(merged_dir)
        del merged, peft_model, base
        gc.collect()

        sft_vol.commit()
        total_s = time.time() - t0
        hourly_rate = 4.74 * nproc
        summary = {
            "train_s": round(train_s, 1),
            "total_s": round(total_s, 1),
            "est_cost_usd": round(total_s / 3600.0 * hourly_rate, 2),
            "adapter_src": str(adapter_src),
            "final_adapter": str(final_adapter_dir),
            "merged_model": str(merged_dir),
        }
        print(f"[online-grpo] DONE: {summary}", flush=True)
        return summary

    @app.local_entrypoint()
    def main(
        model_path: str = DEFAULT_MODEL,
        run_dir: str = "/mnt/out/online_grpo/r1",
        dataset_path: str = "",
        seed_start: int = MIN_ONLINE_SEED,
        episodes_per_family: int = 40,
        n_agents_csv: str = "8,16",
        kl_beta: float = 0.05,
        lr: float = 1.0e-6,
        warmup_steps: int = 10,
        max_steps: int = 60,
        per_device_bs: int = 2,
        grad_accum: int = 8,
        num_generations: int = 8,
        dry_run: bool = False,
    ) -> None:
        res = train_online_grpo.remote(
            model_path=model_path,
            run_dir=run_dir,
            dataset_path=dataset_path,
            seed_start=seed_start,
            episodes_per_family=episodes_per_family,
            n_agents_csv=n_agents_csv,
            kl_beta=kl_beta,
            lr=lr,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            per_device_bs=per_device_bs,
            grad_accum=grad_accum,
            num_generations=num_generations,
            dry_run=dry_run,
        )
        print(res)


def cli(argv: list[str] | None = None) -> int:
    """CPU CLI to generate env_grpo_train.jsonl locally using disjoint seeds 800000+."""
    parser = argparse.ArgumentParser(description="Generate online env-GRPO dataset (seeds 800000+).")
    parser.add_argument("--out", type=Path, default=Path("data/env_grpo_train.jsonl"))
    parser.add_argument("--seed-start", type=int, default=MIN_ONLINE_SEED)
    parser.add_argument("--episodes-per-family", type=int, default=40)
    parser.add_argument("--n-agents", type=str, default="8,16", help="Comma-separated agent counts, e.g. 8,16")
    parser.add_argument("--p-crash", type=float, default=0.05)
    args = parser.parse_args(argv)
    n_agents_list = [int(x.strip()) for x in args.n_agents.split(",") if x.strip()]
    rows = generate_online_grpo_dataset(
        args.out,
        seed_start=args.seed_start,
        episodes_per_family=args.episodes_per_family,
        n_agents_list=n_agents_list,
        p_crash=args.p_crash,
    )
    print(f"wrote {len(rows)} rows to {args.out} (seed_start={args.seed_start}, N={n_agents_list})")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())

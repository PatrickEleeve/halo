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
ONLINE_GRPO_GPU = os.environ.get("ONLINE_GRPO_GPU", "H100:2")
TIMEOUT_MIN = int(os.environ.get("ONLINE_GRPO_TIMEOUT_MIN", "75"))
MIN_ONLINE_SEED = 800_000
ALL_LINEAR_LORA = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_HERE_PARENTS = Path(__file__).resolve().parents
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HALO_ROOT = _HERE_PARENTS[3] if len(_HERE_PARENTS) > 3 else Path("/workspace")
VLLM_VERSION = "0.32.0"
NCCL_PIN_VERSION = "2.31.2"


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
    rollout_server_url: str = "http://127.0.0.1:8000",
    sync_weights_every_n_steps: int = 1,
    episode_timeout: int = 300,
    request_timeout: int = 60,
    rollout_actor_budget: int = 16,
    max_concurrent_rollouts: int = 16,
) -> dict[str, Any]:
    """Construct the Halo environmental GRPO YAML dict (no warmup_ratio, horizon=60, use_gated=True)."""
    if max_turns <= max_ticks:
        raise ValueError(f"max_turns ({max_turns}) must exceed max_ticks ({max_ticks}) for nudge-turn headroom")
    return {
        "model_name_or_path": model_name_or_path,
        "attn_implementation": "flash_attention_2",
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
        "rollout_backend": "vllm",
        "rollout_server_url": rollout_server_url,
        "rollout_group_port": 51216,
        "rollout_connection_timeout": 120,
        "sync_weights_every_n_steps": sync_weights_every_n_steps,
        "episode_timeout": episode_timeout,
        "request_timeout": request_timeout,
        "rollout_actor_budget": rollout_actor_budget,
        "max_concurrent_rollouts": max_concurrent_rollouts,
        "rollout_thinking": True,  # Qwen3-4B-Instruct-2507 is non-thinking (no <think> switch in chat_template)
        "train_on_sampled_tokens": False,  # Non-thinking 60-turn env: 1 row/trajectory instead of 60 rows/trajectory (~30x faster)
        "rollout_temperature": rollout_temperature,
        "rollout_max_tokens": 48,
        "rollout_max_episode_tokens": 24576,
        "max_prompt_length": 1024,
        "max_completion_length": 48,
        "num_generations": num_generations,
        "scale_rewards": "batch",
        "drop_degenerate_groups": True,
        "use_chunked_grpo_logprobs": True,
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
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": True,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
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

    _vllm_patches_dir = HALO_ROOT / "docker" / "vllm" / "patches"
    _engine_patch_file = HALO_ROOT / "docker" / "engine_source_patch.py"

    image = (
        modal.Image.from_registry(HALO_IMAGE)
        .entrypoint([])
        .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
        .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    )
    if _vllm_patches_dir.exists() and _engine_patch_file.exists():
        image = image.add_local_dir(str(_vllm_patches_dir), "/opt/vllm_patches", copy=True).add_local_file(
            str(_engine_patch_file), "/opt/vllm_patches/engine_source_patch.py", copy=True
        )
    image = (
        image.run_commands(
            'UV_SYSTEM_PYTHON=0 uv venv /opt/vllm-venv --python "$(command -v python3)"'
            f" && UV_SYSTEM_PYTHON=0 uv pip install --python /opt/vllm-venv/bin/python vllm=={VLLM_VERSION}"
            f' && UV_SYSTEM_PYTHON=0 uv pip install --python /opt/vllm-venv/bin/python --no-deps "nvidia-nccl-cu13=={NCCL_PIN_VERSION}"'
            " && PYTHONPATH=/opt/vllm_patches /opt/vllm-venv/bin/python /opt/vllm_patches/patch_vllm_source.py"
            " && mkdir -p /opt/nccl_compat/halo/weight_sync/transport"
            " && touch /opt/nccl_compat/halo/__init__.py /opt/nccl_compat/halo/weight_sync/__init__.py"
            " /opt/nccl_compat/halo/weight_sync/transport/__init__.py"
            " && echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *'"
            " > /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py"
            " && test -f /opt/vllm-venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2"
        )
        .env({"HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
        .add_local_python_source("swarm_selforg")
    )

    @app.function(
        image=image,
        gpu=ONLINE_GRPO_GPU,
        cpu=12,
        memory=98304,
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
        per_device_bs: int = 1,
        grad_accum: int = 16,
        num_generations: int = 8,
        sync_weights_every_n_steps: int = 1,
        skip_merge: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        import urllib.request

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
        vllm_log_path = run_root / "vllm.log"
        resolved_dataset = Path(dataset_path) if dataset_path else (run_root / "env_grpo_train.jsonl")

        if model_path.startswith("/") and not Path(model_path).exists():
            raise RuntimeError(f"Starting model path does not exist on volume: {model_path}")
        is_mistral = "mistral" in model_path.lower() or "ministral" in model_path.lower()

        # Stage local /mnt/ merged checkpoints to fast /tmp/ NVMe so vLLM doesn't stall on 9P I/O
        effective_model_path = model_path
        if model_path.startswith("/mnt/") and is_mistral:
            staged_dir = Path("/tmp/staged_mistral_model")
            if staged_dir.exists():
                shutil.rmtree(staged_dir)
            t_stage = time.time()
            print(f"[online-grpo] Staging {model_path} -> {staged_dir} (NVMe)...", flush=True)
            shutil.copytree(model_path, staged_dir)
            # Copy release params.json so vLLM --config-format mistral applies llama-4 query scaling >=16384
            if not (staged_dir / "params.json").exists():
                for p in Path("/mnt/hf/hub/models--mistralai--Ministral-3-8B-Instruct-2512-BF16/snapshots").glob("*/params.json"):
                    shutil.copy2(p, staged_dir / "params.json")
                    print(f"[online-grpo] Copied {p} -> {staged_dir / 'params.json'}", flush=True)
                    break
            effective_model_path = str(staged_dir)
            print(f"[online-grpo] Staged in {time.time() - t_stage:.1f}s", flush=True)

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
            model_name_or_path=effective_model_path,
            dataset_path=str(resolved_dataset),
            output_dir=str(out_model_dir),
            kl_beta=kl_beta,
            lr=lr,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            per_device_bs=per_device_bs,
            grad_accum=grad_accum,
            num_generations=num_generations,
            sync_weights_every_n_steps=sync_weights_every_n_steps,
        )
        if is_mistral:
            cfg["use_liger_kernel"] = False
            cfg["lora_target_modules"] = (
                r".*language_model\.layers\.\d+\."
                r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
            )
            cfg["rollout_max_episode_tokens"] = 24576
        if "qwen3_8b" in model_path.lower() or "qwen3-8b" in model_path.lower():
            cfg["rollout_thinking"] = False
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

        total_gpus = _gpu_count(ONLINE_GRPO_GPU)
        if total_gpus < 2:
            raise RuntimeError(
                f"Halo environmental GRPO needs >=2 GPUs (1 for vLLM rollout server + >=1 for trainer), got {ONLINE_GRPO_GPU}"
            )
        vllm_gpu = total_gpus - 1
        trainer_gpus = ",".join(str(i) for i in range(total_gpus - 1))
        trainer_nproc = total_gpus - 1

        # 1. Start Halo-patched vLLM 0.32.0 rollout server in isolated venv on GPU {vllm_gpu}
        vllm_env = os.environ.copy()
        vllm_env.update(
            {
                "CUDA_VISIBLE_DEVICES": str(vllm_gpu),
                "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
                "VLLM_SERVER_DEV_MODE": "1",
                "VLLM_USE_V2_MODEL_RUNNER": "1",
                "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
                "VLLM_NCCL_SO_PATH": "/opt/vllm-venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2",
                "NCCL_DEBUG": "WARN",
                "NCCL_IB_DISABLE": "1",
                "NCCL_NET": "Socket",
                "NCCL_P2P_LEVEL": "NVL",
                "NCCL_SOCKET_IFNAME": "^docker,veth",
            }
        )
        vllm_cmd = [
            "/opt/vllm-venv/bin/vllm",
            "serve",
            effective_model_path,
            "--served-model-name",
            effective_model_path,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "0.85",
            "--dtype",
            "auto",
            "--weight-transfer-config",
            '{"backend": "nccl"}',
            "--moe-backend",
            "triton",
            "--return-tokens-as-token-ids",
            "--logprobs-mode",
            "processed_logprobs",
            "--enable-prefix-caching",
            "--max-model-len",
            "24576" if is_mistral else "32768",
        ]
        if is_mistral:
            vllm_cmd += ["--limit-mm-per-prompt", '{"image": 0}', "--config-format", "mistral"]
            if model_path.startswith("/"):
                vllm_cmd += ["--load-format", "safetensors", "--tokenizer-mode", "hf"]
        print(f"[online-grpo] Starting vLLM 0.32.0 server on GPU {vllm_gpu}: {' '.join(vllm_cmd)}", flush=True)
        vllm_lfh = vllm_log_path.open("w", encoding="utf-8")
        vllm_proc = subprocess.Popen(
            vllm_cmd,
            env=vllm_env,
            stdout=vllm_lfh,
            stderr=subprocess.STDOUT,
            text=True,
        )

        try:
            t_wait = time.time()
            healthy = False
            while time.time() - t_wait < 240:
                if vllm_proc.poll() is not None:
                    vllm_lfh.flush()
                    tail = vllm_log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                    raise RuntimeError(f"vLLM server exited early with code {vllm_proc.returncode}:\n{tail}")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                        if resp.status == 200:
                            healthy = True
                            break
                except Exception:
                    pass
                time.sleep(2)
            if not healthy:
                vllm_lfh.flush()
                tail = vllm_log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
                raise RuntimeError(f"vLLM server failed to become healthy within 240s:\n{tail}")
            print(f"[online-grpo] vLLM server healthy in {time.time() - t_wait:.1f}s", flush=True)

            # 2. Launch Halo 1.3.0 environmental.py trainer on GPU(s) {trainer_gpus}
            train_env = os.environ.copy()
            train_env.update(
                {
                    "CUDA_VISIBLE_DEVICES": trainer_gpus,
                    "NCCL_DEBUG": "WARN",
                    "NCCL_IB_DISABLE": "1",
                    "NCCL_NET": "Socket",
                    "NCCL_P2P_LEVEL": "NVL",
                    "NCCL_SOCKET_IFNAME": "^docker,veth",
                }
            )
            run_cwd = "/workspace"
            cmd = [
                "torchrun",
                f"--nproc_per_node={trainer_nproc}",
                "-m",
                "swarm_selforg.halo_env.train_env_grpo",
                str(cfg_path),
            ]
            print(f"[online-grpo] Running trainer on GPU(s) {trainer_gpus} (cwd={run_cwd}): {' '.join(cmd)}", flush=True)
            t_train = time.time()
            proc = subprocess.Popen(
                cmd,
                cwd=run_cwd,
                env=train_env,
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
        finally:
            if vllm_proc.poll() is None:
                vllm_proc.terminate()
                try:
                    vllm_proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    vllm_proc.kill()
                    vllm_proc.wait()
            vllm_lfh.close()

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

        if not skip_merge:
            print(f"[online-grpo] Merging LoRA adapter -> {merged_dir} ...", flush=True)
            if is_mistral:
                from transformers import AutoModelForImageTextToText, AutoProcessor

                tok = AutoProcessor.from_pretrained(effective_model_path)
                base = AutoModelForImageTextToText.from_pretrained(effective_model_path, torch_dtype=torch.bfloat16, device_map="cpu")
            else:
                tok = AutoTokenizer.from_pretrained(effective_model_path)
                base = AutoModelForCausalLM.from_pretrained(effective_model_path, torch_dtype=torch.bfloat16, device_map="cpu")
            peft_model = PeftModel.from_pretrained(base, str(adapter_src))
            merged = peft_model.merge_and_unload()
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(merged_dir, safe_serialization=True)
            tok.save_pretrained(merged_dir)
            del merged, peft_model, base
            gc.collect()

        sft_vol.commit()
        total_s = time.time() - t0
        hourly_rate = 4.74 * total_gpus
        summary = {
            "train_s": round(train_s, 1),
            "total_s": round(total_s, 1),
            "est_cost_usd": round(total_s / 3600.0 * hourly_rate, 2),
            "adapter_src": str(adapter_src),
            "final_adapter": str(final_adapter_dir),
            "merged_model": str(merged_dir) if not skip_merge else None,
        }
        print(f"[online-grpo] DONE: {summary}", flush=True)
        return summary

    eval_image = (
        modal.Image.from_registry(VLLM_IMAGE)
        .entrypoint([])
        .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
        .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' peft datasets")
        .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
        .add_local_python_source("swarm_selforg")
    )

    @app.function(
        image=eval_image,
        gpu="H100",
        cpu=6,
        memory=65536,
        timeout=2700,
        volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
    )
    def merge_and_eval_r4(
        base_model_path: str = "/mnt/out/grpo/r3_selfplay/merged",
        adapter_path: str = "/mnt/out/grpo/r4_online/model/checkpoint-20",
        run_dir: str = "/mnt/out/grpo/r4_online",
    ) -> dict[str, Any]:
        import multiprocessing
        import re

        import torch
        from datasets import load_dataset
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from vllm import LLM, SamplingParams

        from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
        from swarm_selforg.core.types import EnvConfig, TaskState
        from swarm_selforg.env import SwarmEnv
        from swarm_selforg.gen.config import TaskGenConfig
        from swarm_selforg.gen.generator import generate
        from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

        t0 = time.time()
        run_root = Path(run_dir)
        final_adapter_dir = run_root / "final"
        merged_dir = run_root / "merged"

        # 1. Merge LoRA adapter -> /mnt/out/grpo/r4_online/merged (if not already merged)
        if not (merged_dir / "config.json").exists():
            src_adapter = Path(adapter_path)
            if not (src_adapter / "adapter_config.json").exists():
                raise RuntimeError(f"Adapter not found at {src_adapter}")
            if final_adapter_dir.exists():
                shutil.rmtree(final_adapter_dir)
            shutil.copytree(src_adapter, final_adapter_dir)
            print(f"[r4-eval] Merging {src_adapter} onto {base_model_path} -> {merged_dir} ...", flush=True)
            tok = AutoTokenizer.from_pretrained(base_model_path)
            base = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16, device_map="cpu")
            peft_model = PeftModel.from_pretrained(base, str(src_adapter))
            merged = peft_model.merge_and_unload()
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(merged_dir, safe_serialization=True)
            tok.save_pretrained(merged_dir)
            del merged, peft_model, base
            gc.collect()
            sft_vol.commit()
            print(f"[r4-eval] Merge complete & committed in {time.time() - t0:.1f}s", flush=True)
        else:
            print(f"[r4-eval] Reusing existing merged model at {merged_dir}", flush=True)

        # 2. Load merged r4_online model ONCE in vLLM
        print(f"[r4-eval] Loading {merged_dir} in vLLM...", flush=True)
        llm = LLM(
            str(merged_dir),
            dtype="bfloat16",
            max_model_len=4096,
            gpu_memory_utilization=0.88,
            enable_prefix_caching=True,
            max_num_batched_tokens=32768,
            seed=0,
        )
        sp_act = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])

        def _run_closed_loop(suite: list[dict], tag: str) -> list[dict]:
            envs, obs_list, done_flags, stats = [], [], [], []
            for spec in suite:
                sc = generate(TaskGenConfig(family=spec["family"], n_agents=spec["N"], p_crash=0.05), spec["seed"])
                env = SwarmEnv(EnvConfig(max_ticks=60))
                obs = env.reset_scenario(sc)
                envs.append(env)
                obs_list.append(obs)
                done_flags.append(False)
                stats.append(
                    {"total_actions": 0, "parse_errors": 0, "denied": 0, "guard_viols": 0, "grants_ok": 0, "reclaims_ok": 0}
                )
            total_prompts = 0
            t_run = time.time()
            for tick in range(60):
                req_msgs, req_idx = [], []
                for ei, env in enumerate(envs):
                    if done_flags[ei]:
                        continue
                    world = env.world
                    for aid in sorted(world.agents):
                        ag = world.agents[aid]
                        if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > world.tick):
                            continue
                        req_msgs.append(
                            [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": user_turn(obs_list[ei][aid])},
                                {"role": "assistant", "content": ACTION_PREFILL},
                            ]
                        )
                        req_idx.append((ei, aid))
                if not req_msgs:
                    break
                total_prompts += len(req_msgs)
                outputs = llm.chat(req_msgs, sp_act, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
                acts_by_env: dict[int, dict[str, str]] = {}
                for (ei, aid), out in zip(req_idx, outputs, strict=True):
                    txt = (ACTION_PREFILL + out.outputs[0].text).strip()
                    txt = txt.splitlines()[0].strip() if txt else "Action: wait"
                    acts_by_env.setdefault(ei, {})[aid] = txt
                for ei, env in enumerate(envs):
                    if done_flags[ei]:
                        continue
                    obs, results, done, _ = env.step(acts_by_env.get(ei, {}))
                    obs_list[ei] = obs
                    done_flags[ei] = done
                    st = stats[ei]
                    for res in results.values():
                        st["total_actions"] += 1
                        if res.status == "parse_error":
                            st["parse_errors"] += 1
                        elif res.status == "denied":
                            st["denied"] += 1
                            if res.code in GUARD_VIOLATION_CODES:
                                st["guard_viols"] += 1
                        elif res.status == "ok":
                            if res.kind == "grant":
                                st["grants_ok"] += 1
                            elif res.kind == "reclaim":
                                st["reclaims_ok"] += 1
                if (tick + 1) % 10 == 0 or all(done_flags):
                    active = sum(not d for d in done_flags)
                    dt = time.time() - t_run
                    print(
                        f"[r4-eval {tag}] tick {tick + 1}/60 | active={active}/{len(envs)} "
                        f"| prompts={total_prompts} ({total_prompts / max(dt, 1e-6):.1f}/s, {dt:.1f}s)",
                        flush=True,
                    )
            ep_rows = []
            for spec, env, st in zip(suite, envs, stats, strict=True):
                world = env.world
                n_tasks = max(1, len(world.tasks))
                n_done = sum(1 for t in world.tasks.values() if t.state == TaskState.DONE)
                evts = env.event_log()
                ep_rows.append(
                    {
                        **spec,
                        "G": n_done / n_tasks,
                        "n_done": n_done,
                        "n_tasks": n_tasks,
                        "ticks": world.tick,
                        "causal_peer_done": sum(1 for e in evts if e.get("type") == "task_done" and e.get("causal_enablers")),
                        "handoffs_committed": sum(1 for e in evts if e.get("type") == "txn_committed"),
                        **st,
                    }
                )
            return ep_rows

        # Eval 1: 50-episode 900000+ rigor suite (identical to modal_rigor_eval.py)
        train_fams = ("pipeline", "fanout_fanin", "layered_random", "diamond_mesh", "scarce_cap")
        held_fams = ("long_chain", "bursty", "skill_scarce")
        rigor_suite: list[dict] = []
        for n_agents, per_fam, base_seed in ((64, 2, 900_000), (256, 2, 901_000)):
            idx = 0
            for fam in train_fams:
                for _ in range(per_fam):
                    rigor_suite.append({"split": "train_fam", "N": n_agents, "family": fam, "seed": base_seed + idx})
                    idx += 1
        for n_agents, per_fam, base_seed in ((8, 4, 902_000), (32, 4, 903_000), (64, 2, 904_000)):
            idx = 0
            for fam in held_fams:
                for _ in range(per_fam):
                    rigor_suite.append({"split": "held_out", "N": n_agents, "family": fam, "seed": base_seed + idx})
                    idx += 1
        rigor_eps = _run_closed_loop(rigor_suite, "rigor900k")

        # Eval 2: N=1024 (3 eps: 701000 pipeline, 701001 scarce_cap, 701002 layered_random)
        n1024_suite = [
            {"split": "train_fam", "N": 1024, "family": "pipeline", "seed": 701_000},
            {"split": "train_fam", "N": 1024, "family": "scarce_cap", "seed": 701_001},
            {"split": "train_fam", "N": 1024, "family": "layered_random", "seed": 701_002},
        ]
        n1024_eps = _run_closed_loop(n1024_suite, "N1024")

        # Eval 3: General retention — GSM8K (100 test) + HumanEval (164)
        t_ret = time.time()
        print("[r4-eval retention] Loading GSM8K (100) and HumanEval (164)...", flush=True)
        gsm_rows = list(load_dataset("openai/gsm8k", "main", split="test").select(range(100)))
        he_rows = list(load_dataset("openai/openai_humaneval", split="test"))
        sp_gen = SamplingParams(n=1, temperature=0.0, max_tokens=512)
        gsm_msgs = [
            [
                {"role": "system", "content": "Solve the math problem step by step and end with '#### <final_number>'."},
                {"role": "user", "content": r["question"]},
            ]
            for r in gsm_rows
        ]
        gsm_texts = [o.outputs[0].text for o in llm.chat(gsm_msgs, sp_gen, use_tqdm=False)]
        he_msgs = [
            [
                {"role": "system", "content": "Complete the Python function accurately. Return only valid Python code."},
                {"role": "user", "content": f"Complete this Python function:\n\n```python\n{r['prompt']}```"},
            ]
            for r in he_rows
        ]
        he_texts = [o.outputs[0].text for o in llm.chat(he_msgs, sp_gen, use_tqdm=False)]

        def _extract_gsm8k_num(text: str) -> str | None:
            m = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
            if m:
                return m[-1].replace(",", "").strip()
            m2 = re.findall(r"\\boxed\{([-+]?[\d,]+(?:\.\d+)?)\}", text)
            if m2:
                return m2[-1].replace(",", "").strip()
            nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
            return nums[-1].replace(",", "").strip() if nums else None

        def _extract_python_code(prompt: str, response: str) -> str:
            blocks = re.findall(r"```(?:python)?\n(.*?)```", response, re.DOTALL)
            body = blocks[0] if blocks else response
            return body if "def " in body else (prompt + body)

        def _exec_check(code: str, test_code: str, entry_point: str, q: multiprocessing.Queue) -> None:
            try:
                ns: dict = {}
                exec(code, ns)  # noqa: S102
                exec(test_code, ns)  # noqa: S102
                ns["check"](ns[entry_point])
                q.put(True)
            except Exception:  # noqa: BLE001
                q.put(False)

        def _run_he(code: str, test_code: str, entry_point: str) -> bool:
            q: multiprocessing.Queue = multiprocessing.Queue()
            p = multiprocessing.Process(target=_exec_check, args=(code, test_code, entry_point, q))
            p.start()
            p.join(3.0)
            if p.is_alive():
                p.terminate()
                p.join()
                return False
            return bool(q.get()) if not q.empty() else False

        gsm_ok = 0
        gsm_leak = 0
        for r, txt in zip(gsm_rows, gsm_texts, strict=True):
            gold = _extract_gsm8k_num(r["answer"])
            pred = _extract_gsm8k_num(txt)
            if pred is not None and gold is not None:
                try:
                    if abs(float(pred) - float(gold)) < 1e-6:
                        gsm_ok += 1
                except ValueError:
                    pass
            if txt.lstrip().startswith("Action:"):
                gsm_leak += 1

        he_ok = 0
        he_leak = 0
        for r, txt in zip(he_rows, he_texts, strict=True):
            if txt.lstrip().startswith("Action:"):
                he_leak += 1
            if _run_he(_extract_python_code(r["prompt"], txt), r["test"], r["entry_point"]):
                he_ok += 1

        retention = {
            "model": "grpo_r4_online",
            "gsm8k_n": len(gsm_rows),
            "gsm8k_ok": gsm_ok,
            "gsm8k_acc": round(gsm_ok / len(gsm_rows), 4),
            "gsm8k_action_leak": round(gsm_leak / len(gsm_rows), 4),
            "humaneval_n": len(he_rows),
            "humaneval_ok": he_ok,
            "humaneval_pass1": round(he_ok / len(he_rows), 4),
            "humaneval_action_leak": round(he_leak / len(he_rows), 4),
            "elapsed_s": round(time.time() - t_ret, 1),
        }

        del llm
        gc.collect()
        torch.cuda.empty_cache()

        total_s = round(time.time() - t0, 1)
        est_usd = round(total_s / 3600.0 * 4.74, 2)
        payload = {
            "model_path": str(merged_dir),
            "adapter_path": adapter_path,
            "total_s": total_s,
            "est_usd": est_usd,
            "rigor_episodes": rigor_eps,
            "n1024_episodes": n1024_eps,
            "retention": retention,
        }
        out_vol_json = run_root / "eval_all.json"
        out_vol_json.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        sft_vol.commit()
        print(f"[r4-eval] DONE in {total_s}s (~${est_usd}) | retention={retention}", flush=True)
        return payload

    @app.local_entrypoint()
    def main(
        mode: str = "train",
        model_path: str = DEFAULT_MODEL,
        adapter_path: str = "/mnt/out/grpo/r4_online/model/checkpoint-20",
        run_dir: str = "/mnt/out/online_grpo/r1",
        dataset_path: str = "",
        seed_start: int = MIN_ONLINE_SEED,
        episodes_per_family: int = 40,
        n_agents_csv: str = "8,16",
        kl_beta: float = 0.05,
        lr: float = 1.0e-6,
        warmup_steps: int = 10,
        max_steps: int = 60,
        per_device_bs: int = 1,
        grad_accum: int = 16,
        num_generations: int = 8,
        sync_weights_every_n_steps: int = 1,
        skip_merge: bool = False,
        dry_run: bool = False,
        eval_out_json: str = "data/grpo_r4_online/eval_all.json",
    ) -> None:
        if mode == "eval-r4":
            res = merge_and_eval_r4.remote(
                base_model_path=model_path,
                adapter_path=adapter_path,
                run_dir=run_dir,
            )
            p = Path(eval_out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res, indent=1), encoding="utf-8")
            print(f"Saved r4 eval results to {p} (total_s={res['total_s']}s, ~${res['est_usd']})")
            return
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
            sync_weights_every_n_steps=sync_weights_every_n_steps,
            skip_merge=skip_merge,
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

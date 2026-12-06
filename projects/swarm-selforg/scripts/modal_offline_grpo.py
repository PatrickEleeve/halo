"""Run 1-epoch Offline GRPO from merged SFT r2 on ONE Modal H100 using the Halo 1.3.0 image.

Usage:
    MODAL_PROFILE=halo modal run scripts/modal_offline_grpo.py

Cost guard: hard timeout (default 40 min -> ~$3.16 max on H100; expected ~15-25 min).
Streams all training stdout/stderr in real time for Modal Dashboard / `modal app logs`.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
HALO_IMAGE = os.environ.get("HALO_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
TIMEOUT_MIN = int(os.environ.get("GRPO_TIMEOUT_MIN", "30"))

app = modal.App("swarm-selforg-offline-grpo-r2")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
)


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=TIMEOUT_MIN * 60,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def train_offline_grpo(
    dataset_path: str = "/mnt/out/grpo/r2_kl08/train.jsonl",
    sft_adapter_path: str = "/mnt/out/r2/final",
    run_dir: str = "/mnt/out/grpo/r2_kl08",
    lr: float = 5.0e-6,
    kl_beta: float = 0.08,
    epochs: float = 1.0,
    max_steps: int = 180,
    per_device_bs: int = 32,
    grad_accum: int = 4,
    merged_base_path: str = "",
) -> dict:
    import torch
    import yaml
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_model_dir = Path(run_dir) / "model"
    final_adapter_dir = Path(run_dir) / "final"
    merged_grpo_dir = Path(run_dir) / "merged"
    log_path = Path(run_dir) / "train.log"

    if out_model_dir.exists():
        import shutil

        if any(out_model_dir.glob("checkpoint-*")) or (out_model_dir / "adapter_config.json").exists():
            raise RuntimeError(f"Fresh output_dir required, but {out_model_dir} already has checkpoints!")
        shutil.rmtree(out_model_dir)

    # 1. Resolve starting model (either already-merged checkpoint or base + SFT LoRA merge)
    if merged_base_path:
        sft_merged_dir = Path(merged_base_path)
        tok = AutoTokenizer.from_pretrained(str(sft_merged_dir))
        assert tok.chat_template, f"Expected chat_template on {sft_merged_dir}"
        print(f"[grpo] Starting directly from merged model {sft_merged_dir}", flush=True)
    else:
        sft_merged_dir = Path("/tmp/sft_r2_merged")
        print(f"[grpo] Merging {BASE_MODEL} + {sft_adapter_path} -> {sft_merged_dir} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        assert tok.chat_template, "Expected chat_template on base tokenizer"
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cpu")
        peft_model = PeftModel.from_pretrained(base, sft_adapter_path)
        merged = peft_model.merge_and_unload()
        sft_merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(sft_merged_dir, safe_serialization=True)
        tok.save_pretrained(sft_merged_dir)
        del merged, peft_model, base
        import gc

        gc.collect()
        print(f"[grpo] SFT merge complete in {time.time() - t0:.1f}s", flush=True)

    # 2. Halo offline GRPO entrypoint in hopper-1.3.0
    script_path = "/workspace/scripts/training/grpo/offline.py"
    if not Path(script_path).exists():
        raise RuntimeError(f"Expected Halo offline GRPO script at {script_path}")
    print(f"[grpo] Using Halo entrypoint: {script_path}", flush=True)

    # 3. Write config YAML matching HANDOFF-next-agent.md §4.3
    cfg = {
        "model_name_or_path": str(sft_merged_dir),
        "dataset": dataset_path,
        "output_dir": str(out_model_dir),
        "advantage_method": "quantile_norm",
        "loss_type": "dapo",
        "initial_min_log_prob": -0.5,
        "kl_beta": kl_beta,
        "max_prompt_length": 1024,
        "max_completion_length": 48,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 15,
        "use_peft": True,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "per_device_train_batch_size": per_device_bs,
        "gradient_accumulation_steps": grad_accum,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "gradient_checkpointing": True,
        "bf16": True,
        "logging_steps": 5,
        "save_strategy": "steps",
        "save_steps": 90,
        "save_total_limit": 2,
        "seed": 0,
    }
    cfg_path = Path("/tmp/offline_grpo_r2.yaml")
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"[grpo] Config:\n{cfg_path.read_text(encoding='utf-8')}", flush=True)

    # 4. Launch torchrun and stream output live
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    run_cwd = "/workspace"
    cmd = ["torchrun", "--nproc_per_node=1", script_path, str(cfg_path)]
    print(f"[grpo] Running (cwd={run_cwd}): {' '.join(cmd)}", flush=True)
    t_train = time.time()
    proc = subprocess.Popen(cmd, cwd=run_cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    with log_path.open("w", encoding="utf-8") as lfh:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lfh.write(line)
    rc = proc.wait()
    train_s = time.time() - t_train
    print(f"[grpo] torchrun exited with code {rc} in {train_s:.1f}s", flush=True)
    if rc != 0:
        sft_vol.commit()
        raise RuntimeError(f"Offline GRPO training failed with exit code {rc}")

    # 5. Locate final saved adapter in out_model_dir (or latest checkpoint) and merge for clean vLLM eval
    adapter_src = out_model_dir
    if not (adapter_src / "adapter_config.json").exists():
        ckpts = sorted(out_model_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if ckpts and (ckpts[-1] / "adapter_config.json").exists():
            adapter_src = ckpts[-1]
    print(f"[grpo] Final adapter source: {adapter_src}", flush=True)

    if not (adapter_src / "adapter_config.json").exists():
        raise RuntimeError(f"Training completed without saving adapter_config.json in {out_model_dir}")
    if (adapter_src / "adapter_config.json").exists():
        import shutil

        if final_adapter_dir.exists():
            shutil.rmtree(final_adapter_dir)
        shutil.copytree(adapter_src, final_adapter_dir)
        print(f"[grpo] Merging GRPO adapter -> {merged_grpo_dir} for direct vLLM eval...", flush=True)
        base2 = AutoModelForCausalLM.from_pretrained(str(sft_merged_dir), torch_dtype=torch.bfloat16, device_map="cpu")
        peft2 = PeftModel.from_pretrained(base2, str(adapter_src))
        merged2 = peft2.merge_and_unload()
        merged_grpo_dir.mkdir(parents=True, exist_ok=True)
        merged2.save_pretrained(merged_grpo_dir, safe_serialization=True)
        tok.save_pretrained(merged_grpo_dir)
        del merged2, peft2, base2
        import gc

        gc.collect()

    sft_vol.commit()
    total_s = time.time() - t0
    est_cost = total_s / 3600.0 * 4.74
    summary = {
        "train_s": round(train_s, 1),
        "total_s": round(total_s, 1),
        "est_cost_usd": round(est_cost, 2),
        "adapter_src": str(adapter_src),
        "final_adapter": str(final_adapter_dir),
        "merged_model": str(merged_grpo_dir),
    }
    print(f"[grpo] DONE: {summary}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    dataset_path: str = "/mnt/out/grpo/r2_kl08/train.jsonl",
    sft_adapter_path: str = "/mnt/out/r2/final",
    run_dir: str = "/mnt/out/grpo/r2_kl08",
    lr: float = 5.0e-6,
    kl_beta: float = 0.08,
    epochs: float = 1.0,
    max_steps: int = 180,
    per_device_bs: int = 32,
    grad_accum: int = 4,
    merged_base_path: str = "",
):
    res = train_offline_grpo.remote(
        dataset_path, sft_adapter_path, run_dir, lr, kl_beta, epochs, max_steps, per_device_bs, grad_accum, merged_base_path
    )
    print(res)

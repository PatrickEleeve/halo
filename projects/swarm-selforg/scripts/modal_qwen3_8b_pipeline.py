"""Stage 0 & 1 for Qwen3-8B same-family scaling comparison: Base eval + 80-step Light-SFT + merge.

Usage:
    MODAL_PROFILE=halo modal run projects/swarm-selforg/scripts/modal_qwen3_8b_pipeline.py
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

BASE_MODEL = "Qwen/Qwen3-8B"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("swarm-selforg-qwen3-8b-sft")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(
        {
            "HF_HOME": "/mnt/hf",
            "TMPDIR": "/tmp",
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(
        REPO_ROOT / "configs" / "halo" / "sft-qwen3-4b-instruct-2507.yaml",
        remote_path="/root/sft-qwen3-base.yaml",
    )
)

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO_ROOT / "src", remote_path="/app/src")
    .add_local_file(REPO_ROOT / "scripts" / "run_submission_eval.py", remote_path="/app/scripts/run_submission_eval.py")
)


@app.function(
    image=train_image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=1800,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def train_and_merge_light_sft(
    max_steps: int = 80,
    learning_rate: float = 2.0e-5,
    warmup_steps: int = 10,
) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_dir = Path("/mnt/out/qwen3_8b/sft_light/model")
    final_dir = Path("/mnt/out/qwen3_8b/sft_light/final")
    merged_dir = Path("/mnt/out/qwen3_8b/sft_light/merged")
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path("/mnt/out/ministral8b/sft_train.jsonl")
    assert data_path.exists(), f"Missing {data_path}"

    import yaml

    cfg = yaml.safe_load(Path("/root/sft-qwen3-base.yaml").read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = BASE_MODEL
    cfg["dataset"] = str(data_path)
    cfg["output_dir"] = str(out_dir)
    cfg["learning_rate"] = learning_rate
    cfg["warmup_steps"] = warmup_steps
    cfg["max_steps"] = max_steps
    cfg["save_steps"] = max_steps
    cfg["report_to"] = "none"
    cfg_path = Path("/tmp/sft_qwen3_8b.yaml")
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "/workspace/scripts/training/sft.py",
        str(cfg_path),
    ]
    print(f"[qwen3-8b-sft] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/workspace", check=True)

    adapter_src = out_dir
    if not (adapter_src / "adapter_config.json").exists():
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        assert ckpts, f"No adapter found in {out_dir}"
        adapter_src = ckpts[-1]

    print(f"[qwen3-8b-sft] Merging LoRA adapter from {adapter_src} -> {merged_dir} ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(base, str(adapter_src))
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    merged = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.save_pretrained(str(merged_dir))
    sft_vol.commit()

    elapsed = round(time.time() - t0, 1)
    print(f"[qwen3-8b-sft] DONE & merged in {elapsed}s -> {merged_dir}", flush=True)
    return {"elapsed_s": elapsed, "merged_dir": str(merged_dir), "final_dir": str(final_dir)}


@app.function(
    image=vllm_image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=1800,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def eval_model_standard8b(model_path: str) -> dict:
    out_path = Path("/tmp/eval_out.json")
    cmd = [
        "python3",
        "/app/scripts/run_submission_eval.py",
        "--model",
        model_path,
        "--suite",
        "standard8b",
        "--seed-offset",
        "0",
        "--out-json",
        str(out_path),
    ]
    print(f"[qwen3-8b-eval] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return json.loads(out_path.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(skip_base_eval: bool = False) -> None:
    h_sft = train_and_merge_light_sft.spawn()
    h_base = None if skip_base_eval else eval_model_standard8b.spawn(BASE_MODEL)

    sft_res = h_sft.get()
    print("QWEN3-8B LIGHT-SFT RESULT:", json.dumps(sft_res, indent=2))
    if h_base is not None:
        base_res = h_base.get()
        out_b = REPO_ROOT / "docs" / "qwen3_8b_base_eval.json"
        out_b.write_text(json.dumps(base_res, indent=2), encoding="utf-8")
        print(f"Saved Base Qwen3-8B eval to {out_b}")

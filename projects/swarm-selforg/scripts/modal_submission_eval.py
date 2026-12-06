"""Run `run_submission_eval.py --compare-base` on Modal 1xH100 using the public Halo vLLM image.

Usage:
    MODAL_PROFILE=halo modal run projects/swarm-selforg/scripts/modal_submission_eval.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("swarm-selforg-submission-eval")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO_ROOT / "src", remote_path="/app/src")
    .add_local_file(REPO_ROOT / "scripts" / "run_submission_eval.py", remote_path="/app/scripts/run_submission_eval.py")
)


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=1200,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def run_compare(suite: str = "standard", seed_offset: int = 0) -> dict:
    out_path = Path("/tmp/submission_eval.json")
    cmd = [
        "python3",
        "/app/scripts/run_submission_eval.py",
        "--model",
        "/mnt/out/grpo/r3_selfplay/merged",
        "--base-model",
        "Qwen/Qwen3-4B-Instruct-2507",
        "--compare-base",
        "--suite",
        suite,
        "--seed-offset",
        str(seed_offset),
        "--out-json",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return json.loads(out_path.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(suite: str = "standard", seed_offset: int = 0) -> None:
    res = run_compare.remote(suite=suite, seed_offset=seed_offset)
    out = REPO_ROOT / "docs" / f"submission_eval_{suite}_s{seed_offset}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out}")

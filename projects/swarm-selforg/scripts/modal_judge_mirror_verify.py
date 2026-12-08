"""Clean Judge-Mirror Verification: simulates the White Circle Halo judge sandbox.

Runs the exact `run.command` from `competition/submission.yaml` inside an unmodified
public Halo vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) with:
  - ZERO Modal checkpoint volumes mounted
  - ZERO extra pip packages installed beyond `modal` (for Modal RPC)
  - Public HuggingFace Hub download of `Patrick34811/swarm-selforg-qwen3-4b-grpo-r4-online`

Usage:
    MODAL_PROFILE=halo modal run projects/swarm-selforg/scripts/modal_judge_mirror_verify.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("swarm-selforg-judge-mirror")

# Zero volumes, zero extra dependencies — pure public Halo vLLM image + repo files
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO_ROOT / "src", remote_path="/workspace/projects/swarm-selforg/src")
    .add_local_file(
        REPO_ROOT / "scripts" / "run_submission_eval.py",
        remote_path="/workspace/projects/swarm-selforg/scripts/run_submission_eval.py",
    )
)


@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=1500)
def run_judge_command(
    model_id: str = "Patrick34811/swarm-selforg-qwen3-4b-grpo-r4-online",
    suite: str = "standard",
) -> int:
    cmd = [
        "python3",
        "/workspace/projects/swarm-selforg/scripts/run_submission_eval.py",
        "--model",
        model_id,
        "--suite",
        suite,
        "--seed-offset",
        "0",
    ]
    print(f"[judge-mirror] Running exact submission command: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", check=True)
    return proc.returncode


@app.local_entrypoint()
def main(
    model_id: str = "Patrick34811/swarm-selforg-qwen3-4b-grpo-r4-online",
    suite: str = "standard",
) -> None:
    rc = run_judge_command.remote(model_id=model_id, suite=suite)
    print(f"[judge-mirror] PASSED with exit code {rc}")

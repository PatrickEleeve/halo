"""Upload `ft-mistral` (`Ministral-3-8B` Zero-SFT Online Env-GRPO) checkpoint & Writeup Space to HuggingFace.

Usage:
    $env:HF_TOKEN="hf_..."
    $env:MODAL_PROFILE="halo"
    modal run projects/swarm-selforg/scripts/modal_push_to_hf_mistral.py --no-private
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

MODEL_REPO = "Patrick34811/swarm-selforg-ministral3-8b-online-grpo"
MODEL_MODAL_DIR = "/mnt/out/ministral8b/online_r2/merged"
SPACE_REPO = "Patrick34811/swarm-selforg-ministral-halo"
WRITEUP_URL = f"https://huggingface.co/spaces/{SPACE_REPO}"
CODE_URL = "https://github.com/PatrickEleeve/halo/tree/ft-mistral"

MODEL_CARD = f"""---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
tags:
  - halo
  - whitecircle-halo-competition
  - ft-mistral
  - grpo
  - online-rl
  - multi-agent
  - self-organization
  - mistral
---

# swarm-selforg-ministral3-8b-online-grpo

This model was trained for the **WhiteCircle Halo Competition** (`ft-mistral` post-training track) using **[Halo](https://github.com/whitecircle/halo) v1.3.0** (`environmental.py` Online Multi-Turn Environmental GRPO) on Modal `H100:2` GPUs.

## Overview

- **Base model:** `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0)
- **Light-SFT + Online Multi-Turn Env-GRPO (`online_r2`):** Surgical 80-step Light-SFT warm-start (0.16 epoch, `lr=2e-5`, `\$0.34`) followed by 45-step Online Multi-Turn Env-GRPO (360 full 60-tick episodes, `beta=0.05`, `lr=5e-6`, `\$7.90`, colocated vLLM 0.32.0 full-weight NCCL sync, LoRA on language tower only; Pixtral vision tower preserved bit-for-bit).
- **Writeup & Interactive Replay:** {WRITEUP_URL}
- **Code & Recipes:** {CODE_URL}

## Key Results (Base vs. Light-SFT + Online Env-GRPO `online_r2`)

- **Headline 10-ep unseen-seed `N=64/256` (`900000+`):** `30.95%` -> **`81.46%` (+50.51 pp / 2.63× Base, `0.000%` parse errors, `0.155%` guard violations)**
  - `train_fam N=64`: `36.56%` -> **`92.60%` (+56.04 pp)** (`100%` on `diamond_mesh`)
  - `train_fam N=256` (8× unseen scale): `25.34%` -> **`70.31%` (+44.97 pp, ~2× `backoff` `36.6%` & `6.3×` budgeted `central-greedy`)**
- **4-Stage Ablation:** Base `30.95%` | Heavy 2-epoch SFT `21.29%` (HumanEval `-12.8 pp`) | Zero-SFT Online GRPO `44.49%` | **Light-SFT (0.16 ep) + Online Env-GRPO `81.46%`**
- **General capability retention (no `Action:` prefill — BOTH IMPROVED):**
  - **GSM8K (100 test):** `75.0%` -> **`88.0%` (+13.0 pp)**, `0.0%` format leak
  - **HumanEval (164 Python `pass@1`):** `81.10%` -> **`83.54%` (+2.44 pp)**, `0.0%` format leak
- **SwarmCodeBench dual-plane Python synthesis:** **100.0% DAG / 100.0% live unit tests** across `N=16, 32, 64, 256, 512, 1024` (**384/384 modules at `N=1,024` in 30 ticks**, `0.00%` parse err).
- **License:** Inherits Apache-2.0 from `mistralai/Ministral-3-8B-Instruct-2512-BF16`.
"""

app = modal.App("swarm-selforg-hf-upload-mistral")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")
image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub>=0.28.0")


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes={"/mnt/out": sft_vol})
def push_mistral_model(hf_token: str, private: bool = True) -> dict:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(MODEL_REPO, repo_type="model", private=private, exist_ok=True)
    merged_dir = Path(MODEL_MODAL_DIR)
    assert merged_dir.exists(), f"Missing {merged_dir}"
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Upload Ministral-3-8B Light-SFT + Online Env-GRPO (online_r2) merged checkpoint (Halo 1.3.0)",
    )
    api.upload_file(
        path_or_fileobj=MODEL_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Add ft-mistral competition model card",
    )
    return {"model_repo": MODEL_REPO, "private": private}


@app.local_entrypoint()
def main(private: bool = True, local_only: bool = False) -> None:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise SystemExit("ERROR: Set HF_TOKEN environment variable (write token) before running.")
    if not local_only:
        res = push_mistral_model.remote(hf_token=hf_token, private=private)
        print(f"Uploaded ft-mistral model: {res}")

    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    space_dir = Path(__file__).resolve().parents[1] / "space_mistral"
    if space_dir.exists():
        print(f"Uploading public ft-mistral Writeup Space {space_dir} -> {SPACE_REPO} ...")
        api.create_repo(SPACE_REPO, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(space_dir),
            repo_id=SPACE_REPO,
            repo_type="space",
            commit_message="Upload ft-mistral Halo competition writeup Space",
        )
        print(f"Done! ft-mistral Writeup Space live at: {WRITEUP_URL}")

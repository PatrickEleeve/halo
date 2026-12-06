"""Upload the final merged checkpoint and full training datasets to HuggingFace Hub directly from Modal.

Usage (requires HF_TOKEN env var with write permission; never hardcode tokens):
    $env:HF_TOKEN="hf_..."
    $env:MODAL_PROFILE="halo"
    modal run projects/swarm-selforg/scripts/modal_push_to_hf.py --private
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

MODEL_REPO = "Patrick34811/swarm-selforg-qwen3-4b-grpo-r4-online"
MODEL_MODAL_DIR = "/mnt/out/grpo/r4_online/merged"
DATASET_REPO = "Patrick34811/swarm-selforg-halo-datasets"
SPACE_REPO = "Patrick34811/swarm-selforg-halo"
WRITEUP_URL = f"https://huggingface.co/spaces/{SPACE_REPO}"
CODE_URL = "https://github.com/PatrickEleeve/halo"

MODEL_CARD = f"""---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
tags:
  - halo
  - whitecircle-halo-competition
  - grpo
  - multi-agent
  - self-organization
  - qwen3
---

# swarm-selforg-qwen3-4b-grpo-r4-online

This model was trained for the **WhiteCircle Halo Competition** (`ft-hf` post-training track) using **[Halo](https://github.com/whitecircle/halo) v1.3.0** (`sft.py` -> `offline.py` GRPO -> `environmental.py` Online Multi-Turn Env-GRPO) on Modal H100 GPUs.

## Overview

- **Base model:** `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0)
- **4-Stage Halo 1.3.0 Pipeline:** SFT warm-start (`r2`) -> Offline GRPO (`r2-fix`, `kl_beta=0.08`, `--keep-invalid`) -> Iterative Self-Play GRPO (`r3_selfplay`) -> **Online Multi-Turn Env-GRPO (`r4_online`, Halo 1.3.0 `environmental.py` + colocated vLLM 0.32.0, 0.000 nats NCCL parity, `beta=0.05`, `lr=3e-6`)**
- **Task:** Zero-broadcast decentralized multi-agent self-organization under strict $O(d)$ local observability, dynamic peer-mesh formation (`offer`/`accept`), atomic capability lending (`grant`/`revoke`), and 5% node crashes (`reclaim`).
- **Interactive Writeup & 7-Scale Visual Replay:** {WRITEUP_URL}
- **Code & Recipes:** {CODE_URL}
- **Training Datasets:** https://huggingface.co/datasets/{DATASET_REPO}

## Key Results

- **Headline 20-episode unseen-seed `N=64/256` completion (`900000+`):** **61.87%** vs **4.75%** base (**13.0× / +57.12 pp**):
  - `train_fam N=256` (10 eps, 4× unseen): **52.85%** (**+6.55 pp over `r3`**, 10/10 `p=0.0020` vs `backoff`/`greedy`/`central-greedy`, grant efficiency **72.3%**).
  - `train_fam N=64` (10 eps): **70.89%** (9/10 `p=0.0215` vs `backoff`, grant efficiency **73.4%**).
- **16× zero-shot scale-up (`train_fam N=1,024`, 3 unseen eps `701000..701002`):** **40.48%** (**+3.18 pp over `r3`**, 3/3 wins vs `backoff` 30.7%, `greedy` 20.4%, and budgeted `central-greedy` 3.3% [**12.3×**]; `central-unbounded` upper bound 88.2%; `0.0033%` parse errors across 184,320 actions; grant efficiency **54.4%**).
- **Unseen held-out topologies (`903000+`/`904000+`):** `held_out N=32` **41.67%** & `held_out N=64` **35.85%** (both beating decentralized `backoff` and `greedy`, 0.000% parse errors).
- **General capability retention (no `Action:` prefill):**
  - **GSM8K (100 test):** Base `93.0%` -> **GRPO r4 `94.0%`** (+1.0 pp), `0.0%` format leak.
  - **HumanEval (164 Python `pass@1`):** Base `86.6%` -> `r3` `84.1%` -> **GRPO r4 `85.37%`** (+1.27 pp recovery over `r3`), `0.0%` format leak.
- **License:** Inherits Apache-2.0 from `Qwen/Qwen3-4B-Instruct-2507`.
"""

DATASET_CARD = f"""---
license: apache-2.0
tags:
  - halo
  - whitecircle-halo-competition
  - grpo
  - sft
  - multi-agent
  - synthetic
---

# swarm-selforg-halo-datasets

Full synthetic training and evaluation datasets for the **WhiteCircle Halo Competition** (`ft-hf` post-training track), trained with **[Halo](https://github.com/whitecircle/halo) v1.3.0**.

## Files

| File | Stage | Source & Seed Range | Description |
|---|---|---|---|
| `sft_train.jsonl` | Stage 1 (SFT) | Deterministic `swarm_selforg` generator (seeds `<= 499999`) | Heuristic-guided warm-start trajectories across `N=8/16/32` |
| `sft_eval.jsonl` | Stage 1 eval | Deterministic `swarm_selforg` generator | Held-out SFT validation split |
| `grpo_r2_train.jsonl` | Stage 2 (Offline GRPO r2-fix) | SFT `r2/final` rollouts on stratified `N=8/16/32` (seeds `500000+`) | 5,100 states × 8 candidate actions scored with `v2_local` PBRS (`--keep-invalid`, `-0.08` format penalty) |
| `grpo_r3_selfplay_train.jsonl` | Stage 3 (Self-Play GRPO r3) | `grpo/r2_kl08/merged` rollouts on `N=8/16/32/64` (seeds `850000+`) | 3,536 states → 2,814 audited GRPO groups (0 disconnect-alt, 75.9% grant-alt `real_use`) |

## Contamination Guarantee

All evaluation seeds (`700000+`, `701000+` for `N=1024`, and `900000+` for the 50-episode statistical confirmation suite) are strictly disjoint from every training seed (`<= 499999`, `500000+`, `850000+`).

- **Model:** https://huggingface.co/{MODEL_REPO}
- **Writeup:** {WRITEUP_URL}
- **Code & Generator:** {CODE_URL}
"""

app = modal.App("swarm-selforg-hf-upload")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.28.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
)


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/mnt/out": sft_vol},
)
def push_model_and_modal_datasets(hf_token: str, private: bool = True) -> dict:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(MODEL_REPO, repo_type="model", private=private, exist_ok=True)
    api.create_repo(DATASET_REPO, repo_type="dataset", private=private, exist_ok=True)

    # 1. Upload merged checkpoint + model card
    merged_dir = Path(MODEL_MODAL_DIR)
    assert merged_dir.exists(), f"Missing {merged_dir}"
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Upload grpo/r4_online/merged checkpoint (Halo 1.3.0 Online Env-GRPO)",
    )
    api.upload_file(
        path_or_fileobj=MODEL_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Add competition model card",
    )

    # 2. Upload GRPO r2-fix and r3-selfplay datasets from Modal volume + dataset card
    for src_path, dst_name in (
        ("/mnt/out/grpo/r2_kl08/train.jsonl", "grpo_r2_train.jsonl"),
        ("/mnt/out/grpo/r3_selfplay/train.jsonl", "grpo_r3_selfplay_train.jsonl"),
    ):
        assert Path(src_path).exists(), f"Missing {src_path}"
        api.upload_file(
            path_or_fileobj=src_path,
            path_in_repo=dst_name,
            repo_id=DATASET_REPO,
            repo_type="dataset",
            commit_message=f"Upload {dst_name}",
        )
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=DATASET_REPO,
        repo_type="dataset",
        commit_message="Add competition dataset card",
    )
    return {"model_repo": MODEL_REPO, "dataset_repo": DATASET_REPO, "private": private}


@app.local_entrypoint()
def main(private: bool = True, local_only: bool = False) -> None:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise SystemExit("ERROR: Set HF_TOKEN environment variable (write token) before running.")
    if not local_only:
        res = push_model_and_modal_datasets.remote(hf_token=hf_token, private=private)
        print(f"Uploaded model & GRPO datasets from Modal: {res}")

    # Also upload local SFT train/eval jsonl and public Writeup Space if present
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    local_data = Path("C:/Developer/swarm-selforg/data")
    if local_data.exists():
        for fname in ("sft_train.jsonl", "sft_eval.jsonl"):
            fpath = local_data / fname
            if fpath.exists():
                print(f"Uploading {fpath} -> {DATASET_REPO}/{fname} ...")
                api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=fname,
                    repo_id=DATASET_REPO,
                    repo_type="dataset",
                    commit_message=f"Upload {fname}",
                )

    space_dir = Path(__file__).resolve().parents[1] / "space"
    if space_dir.exists():
        print(f"Uploading public Writeup Space {space_dir} -> {SPACE_REPO} ...")
        api.create_repo(SPACE_REPO, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(space_dir),
            repo_id=SPACE_REPO,
            repo_type="space",
            commit_message="Upload Halo competition writeup Space",
        )
    print(f"Done! Writeup Space live at: {WRITEUP_URL}")
    print("Remember to switch model & dataset repos to Public before the cutoff (or run with --no-private).")

"""Stage 0 & 1 for `ft-mistral`: Base Ministral-3-8B eval + Halo 1.3.0 SFT warm-start + merge.

Usage:
    MODAL_PROFILE=halo modal run projects/swarm-selforg/scripts/modal_ministral_sft.py
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("swarm-selforg-ministral-sft")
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
        REPO_ROOT / "configs" / "halo" / "sft-ministral3-8b.yaml",
        remote_path="/root/sft-ministral3-8b.yaml",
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
    timeout=3600,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def train_and_merge_sft(
    run_subdir: str = "sft",
    max_steps: int = -1,
    learning_rate: float = 1.0e-4,
    warmup_steps: int = 30,
) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    out_dir = Path(f"/mnt/out/ministral8b/{run_subdir}/model")
    final_dir = Path(f"/mnt/out/ministral8b/{run_subdir}/final")
    merged_dir = Path(f"/mnt/out/ministral8b/{run_subdir}/merged")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Download sft_train.jsonl from our public HF dataset if not already on volume
    data_path = Path("/mnt/out/ministral8b/sft_train.jsonl")
    if not data_path.exists():
        from huggingface_hub import hf_hub_download

        dl = hf_hub_download(
            repo_id="Patrick34811/swarm-selforg-halo-datasets",
            filename="sft_train.jsonl",
            repo_type="dataset",
        )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        data_path.write_bytes(Path(dl).read_bytes())
        sft_vol.commit()
        print(f"[ministral-sft] Downloaded sft_train.jsonl -> {data_path}", flush=True)

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "/workspace/scripts/training/sft.py",
        "/root/sft-ministral3-8b.yaml",
        f"--output_dir={out_dir}",
        f"--learning_rate={learning_rate}",
        f"--warmup_steps={warmup_steps}",
    ]
    if max_steps > 0:
        cmd += [f"--max_steps={max_steps}", f"--save_steps={max_steps}"]
    print(f"[ministral-sft] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd="/workspace", check=True)

    # Find final adapter (either out_dir or latest checkpoint-*)
    adapter_src = out_dir
    if not (adapter_src / "adapter_config.json").exists():
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        assert ckpts, f"No adapter found in {out_dir}"
        adapter_src = ckpts[-1]

    print(f"[ministral-sft] Merging LoRA adapter from {adapter_src} -> {merged_dir} ...", flush=True)
    base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(base, str(adapter_src))
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    merged = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    proc = AutoProcessor.from_pretrained(BASE_MODEL)
    proc.save_pretrained(str(merged_dir))
    sft_vol.commit()

    elapsed = round(time.time() - t0, 1)
    print(f"[ministral-sft] DONE & merged in {elapsed}s -> {merged_dir}", flush=True)
    return {"elapsed_s": elapsed, "merged_dir": str(merged_dir), "final_dir": str(final_dir)}


@app.function(
    image=vllm_image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=1800,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def eval_model_standard(model_path: str) -> dict:
    out_path = Path("/tmp/eval_out.json")
    cmd = [
        "python3",
        "/app/scripts/run_submission_eval.py",
        "--model",
        model_path,
        "--suite",
        "standard",
        "--seed-offset",
        "0",
        "--out-json",
        str(out_path),
    ]
    print(f"[ministral-eval] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return json.loads(out_path.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    skip_base_eval: bool = False,
    run_subdir: str = "sft",
    max_steps: int = -1,
    learning_rate: float = 1.0e-4,
    warmup_steps: int = 30,
) -> None:
    h_sft = train_and_merge_sft.spawn(
        run_subdir=run_subdir,
        max_steps=max_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
    )
    h_base = None if skip_base_eval else eval_model_standard.spawn(BASE_MODEL)

    sft_res = h_sft.get()
    print("SFT RESULT:", json.dumps(sft_res, indent=2))
    if h_base is not None:
        base_res = h_base.get()
        out_b = REPO_ROOT / "docs" / "ministral8b_base_eval.json"
        out_b.write_text(json.dumps(base_res, indent=2), encoding="utf-8")
        print(f"Saved Base Ministral-3-8B eval to {out_b}")

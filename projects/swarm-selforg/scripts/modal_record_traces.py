"""Record 7-scale (N=8..1,024) SwarmCodeBench interactive replay traces for Ministral-3-8B & Qwen3-8B in parallel (~4 min).

Usage:
    MODAL_PROFILE=halo PYTHONPATH=projects/swarm-selforg/src modal run projects/swarm-selforg/scripts/modal_record_traces.py
"""

from __future__ import annotations

import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("swarm-selforg-record-traces")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("swarm_selforg")
    .add_local_file(REPO_ROOT / "scripts" / "run_swarm_code_bench.py", remote_path="/root/run_swarm_code_bench.py")
)


@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=1800, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def record_7scales(model_path: str, tag: str) -> dict[str, Any]:
    import torch
    from vllm import LLM

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from run_swarm_code_bench import run_scale_episode

    t0 = time.time()
    is_mistral = "mistral" in model_path.lower() or "ministral" in model_path.lower()
    load_path = model_path
    if model_path.startswith("/mnt/") and Path(model_path).exists():
        dst = Path("/tmp/trace_stage")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(model_path, dst)
        load_path = str(dst)

    extra_kw: dict[str, Any] = {}
    if is_mistral:
        extra_kw["limit_mm_per_prompt"] = {"image": 0}
        if Path(load_path).exists():
            extra_kw.update({"config_format": "hf", "load_format": "safetensors", "tokenizer_mode": "hf"})

    llm = LLM(
        load_path,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=512,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        seed=0,
        **extra_kw,
    )
    traces: dict[str, Any] = {}
    for n in [8, 16, 32, 64, 256, 512, 1024]:
        m, tr = run_scale_episode(n, llm=llm, model_name=tag, seed=950_000, max_ticks=60, record_trace=True)
        traces[str(n)] = tr
        print(f"[trace:{tag}] N={n:4d} DAG={m['dag_completion_pct']:6.2f}% Tests={m['unit_test_pass_pct']:6.2f}% ticks={m['ticks']}", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {"tag": tag, "traces": traces, "elapsed_s": round(time.time() - t0, 1)}


@app.local_entrypoint()
def main() -> None:
    h_m = record_7scales.spawn("/mnt/out/ministral8b/online_r2/merged", "ministral_r2")
    h_q = record_7scales.spawn("/mnt/out/qwen3_8b/online_r2/merged", "qwen3_8b_r2")
    for res in (h_m.get(), h_q.get()):
        tag = res["tag"]
        tdir = REPO_ROOT / "space_mistral" / "traces" / tag
        tdir.mkdir(parents=True, exist_ok=True)
        for n_str, tr in res["traces"].items():
            (tdir / f"trace_N{n_str}.json").write_text(json.dumps(tr, separators=(",", ":")), encoding="utf-8")
        print(f"Saved 7 traces for {tag} -> {tdir} ({res['elapsed_s']}s)")

"""Modal H100 runner for SwarmCodeBench across all 7 scales (N = 8, 16, 32, 64, 256, 512, 1024).

Compares:
  1. Base `Qwen/Qwen3-4B-Instruct-2507`
  2. Fine-tuned `/mnt/out/grpo/r3_selfplay/merged` (also records compact visualization traces
     to `space/traces/trace_N{N}.json` for every N in [8, 16, 32, 64, 256, 512, 1024])

Usage:
    MODAL_PROFILE=halo PYTHONPATH=src modal run scripts/modal_swarm_code_bench.py
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
OURS_MODEL = "/mnt/out/grpo/r3_selfplay/merged"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
H100_USD_PER_HR = 4.74
ALL_SCALES = [8, 16, 32, 64, 256, 512, 1024]

RUNNER_PATH = Path(__file__).with_name("run_swarm_code_bench.py")

app = modal.App("swarm-code-bench")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("swarm_selforg")
    .add_local_file(str(RUNNER_PATH), remote_path="/root/run_swarm_code_bench.py")
)


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=32768,
    timeout=1200,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def run_model_on_scales(
    model_path: str,
    tag: str,
    scales: list[int],
    record_trace: bool = False,
    seed: int = 950_000,
    max_ticks: int = 60,
) -> dict[str, Any]:
    import torch
    from vllm import LLM

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from run_swarm_code_bench import run_scale_episode

    t0 = time.time()
    print(f"[SwarmCodeBench:{tag}] Loading vLLM model={model_path} for scales={scales}...", flush=True)
    llm = LLM(
        model_path,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=1024,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        seed=0,
    )

    rows: list[dict[str, Any]] = []
    traces: dict[str, dict[str, Any]] = {}

    for n in scales:
        metrics, trace = run_scale_episode(
            n,
            llm=llm,
            model_name=tag,
            seed=seed,
            max_ticks=max_ticks,
            record_trace=record_trace,
        )
        rows.append(metrics)
        if trace is not None:
            traces[str(n)] = trace
        print(
            f"[SwarmCodeBench:{tag}] N={n:4d} | DAG={metrics['dag_completion_pct']:6.2f}% "
            f"({metrics['n_done']:3d}/{metrics['n_tasks']:3d}) "
            f"| Tests={metrics['unit_test_pass_pct']:6.2f}% ({metrics['tests_pass']:3d}/{metrics['n_tasks']:3d}) "
            f"| parse={metrics['parse_err_pct']:4.2f}% guard={metrics['guard_viol_pct']:4.2f}% "
            f"| grants={metrics['grants']:3d} reclaims={metrics['reclaims']:2d} crashes={metrics['crashes']:2d} "
            f"| ticks={metrics['ticks']:2d} ({metrics['elapsed_s']:.1f}s)",
            flush=True,
        )

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    total_s = round(time.time() - t0, 1)
    est_usd = round(total_s / 3600.0 * H100_USD_PER_HR, 3)
    print(f"[SwarmCodeBench:{tag}] DONE in {total_s}s (~${est_usd})", flush=True)
    return {
        "tag": tag,
        "model_path": model_path,
        "scales": scales,
        "total_s": total_s,
        "est_usd": est_usd,
        "results": rows,
        "traces": traces,
    }


@app.local_entrypoint()
def main(
    ours_model: str = "/mnt/out/grpo/r4_online/merged",
    ours_tag: str = "grpo_r4_online",
    ours_scales: str = "8,16,32,64,256,512,1024",
    base_scales: str = "8,16,32,64,256,512,1024",
    skip_base: bool = False,
    out_path: str = "docs/swarm_code_bench_results.json",
    trace_dir: str = "space/traces",
    seed: int = 950_000,
    max_ticks: int = 60,
):
    ours_list = [int(x.strip()) for x in ours_scales.split(",") if x.strip()]
    base_list = [int(x.strip()) for x in base_scales.split(",") if x.strip()]

    h_ours = run_model_on_scales.spawn(
        ours_model,
        ours_tag,
        ours_list,
        record_trace=True,
        seed=seed,
        max_ticks=max_ticks,
    )
    h_base = (
        None
        if skip_base
        else run_model_on_scales.spawn(
            BASE_MODEL,
            "base_qwen3_4b",
            base_list,
            record_trace=False,
            seed=seed,
            max_ticks=max_ticks,
        )
    )

    res_ours = h_ours.get()
    res_base = h_base.get() if h_base is not None else None

    # Write compact visualization trace JSONs for every N
    tdir = Path(trace_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    trace_sizes_kb: dict[str, float] = {}
    for n_str, tr in sorted(res_ours["traces"].items(), key=lambda kv: int(kv[0])):
        payload = json.dumps(tr, separators=(",", ":"))
        tpath = tdir / f"trace_N{n_str}.json"
        tpath.write_text(payload, encoding="utf-8")
        kb = round(len(payload.encode("utf-8")) / 1024.0, 2)
        trace_sizes_kb[n_str] = kb
        print(f"Wrote {tpath} ({kb:.2f} KB)", flush=True)

    total_trace_kb = round(sum(trace_sizes_kb.values()), 2)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    existing_models: dict[str, Any] = {}
    if out.exists():
        try:
            existing_models = json.loads(out.read_text(encoding="utf-8")).get("models", {})
        except Exception:
            existing_models = {}

    if res_base is not None:
        existing_models["base_qwen3_4b"] = {
            "model_path": BASE_MODEL,
            "scales": res_base["scales"],
            "total_s": res_base["total_s"],
            "est_usd": res_base["est_usd"],
            "results": res_base["results"],
        }
    existing_models[ours_tag] = {
        "model_path": ours_model,
        "scales": res_ours["scales"],
        "total_s": res_ours["total_s"],
        "est_usd": res_ours["est_usd"],
        "results": res_ours["results"],
    }

    total_gpu_s = round(sum(m.get("total_s", 0.0) for m in existing_models.values()), 1)
    total_est_usd = round(total_gpu_s / 3600.0 * H100_USD_PER_HR, 3)

    summary_payload = {
        "benchmark": "SwarmCodeBench",
        "seed": seed,
        "max_ticks": max_ticks,
        "p_crash": 0.05,
        "active_trace_model": ours_tag,
        "total_gpu_s": total_gpu_s,
        "est_usd": total_est_usd,
        "trace_sizes_kb": trace_sizes_kb,
        "total_trace_kb": total_trace_kb,
        "models": existing_models,
    }

    out.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nSaved combined results to {out} (run_gpu_s={res_ours['total_s']}s, ~${res_ours['est_usd']}, traces={total_trace_kb} KB)")

    # Print Base vs Ours comparison table
    base_rows = existing_models.get("base_qwen3_4b", {}).get("results", [])
    base_by_n = {r["N"]: r for r in base_rows}
    ours_by_n = {r["N"]: r for r in res_ours["results"]}
    print(f"\n=== SwarmCodeBench: Base Qwen3-4B vs Ours ({ours_tag}) ===")
    print(f"{'N':>5} | {'Base DAG%':>9} | {'Base Test%':>10} | {'Ours DAG%':>9} | {'Ours Test%':>10} | {'Grants':>6} | {'Reclaims':>8} | {'Parse%':>6}")
    print("-" * 82)
    for n in sorted(set(base_by_n) | set(ours_by_n)):
        b = base_by_n.get(n)
        o = ours_by_n.get(n)
        b_dag = f"{b['dag_completion_pct']:8.2f}%" if b else "      N/A"
        b_tst = f"{b['unit_test_pass_pct']:9.2f}%" if b else "       N/A"
        o_dag = f"{o['dag_completion_pct']:8.2f}%" if o else "      N/A"
        o_tst = f"{o['unit_test_pass_pct']:9.2f}%" if o else "       N/A"
        o_gr = f"{o['grants']:6d}" if o else "   N/A"
        o_rc = f"{o['reclaims']:8d}" if o else "     N/A"
        o_pe = f"{o['parse_err_pct']:5.2f}%" if o else "   N/A"
        print(f"{n:5d} | {b_dag} | {b_tst} | {o_dag} | {o_tst} | {o_gr} | {o_rc} | {o_pe}")

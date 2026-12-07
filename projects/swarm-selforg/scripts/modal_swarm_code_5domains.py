"""Modal H100 runner for 5-Domain N=1,024 SwarmCodeBench Generalization (Base vs r4_online).

Evaluates 5 distinct real-world Python software engineering domains at N = 1,024 agents
(384 real dependent Python modules per domain = 1,920 real modules per model):
  1. etl    — Analytics ETL Pipeline
  2. graph  — Directed Graph / Dijkstra & Topological Engine
  3. sql    — In-Memory Relational SQL Query Engine
  4. ledger — Double-Entry Financial Ledger & Risk Audit Engine
  5. search — Inverted Full-Text Search & TF-IDF Ranking Engine

Usage:
    MODAL_PROFILE=halo PYTHONPATH=src modal run scripts/modal_swarm_code_5domains.py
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
OURS_MODEL = "/mnt/out/grpo/r4_online/merged"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
H100_USD_PER_HR = 4.74
DOMAINS = ["etl", "graph", "sql", "ledger", "search"]

RUNNER_PATH = Path(__file__).with_name("run_swarm_code_bench.py")

app = modal.App("swarm-code-bench-5domains-1024")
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
    timeout=1800,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def run_domains_1024(
    model_path: str,
    tag: str,
    domains: list[str],
    base_seed: int = 960_000,
    max_ticks: int = 60,
) -> dict[str, Any]:
    import torch
    from vllm import LLM

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from run_swarm_code_bench import run_scale_episode

    t0 = time.time()
    print(f"[5Domains:{tag}] Loading {model_path} for N=1024 across {domains}...", flush=True)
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
    for i, dom in enumerate(domains):
        metrics, _ = run_scale_episode(
            1024,
            llm=llm,
            model_name=tag,
            seed=base_seed + i,
            max_ticks=max_ticks,
            record_trace=False,
            domain=dom,
        )
        metrics["domain"] = dom
        rows.append(metrics)
        print(
            f"[5Domains:{tag}] domain={dom:6s} N=1024 | DAG={metrics['dag_completion_pct']:6.2f}% "
            f"({metrics['n_done']:3d}/{metrics['n_tasks']:3d}) "
            f"| Tests={metrics['unit_test_pass_pct']:6.2f}% ({metrics['tests_pass']:3d}/{metrics['n_tasks']:3d}) "
            f"| parse={metrics['parse_err_pct']:4.2f}% | grants={metrics['grants']:3d} "
            f"reclaims={metrics['reclaims']:2d} | ticks={metrics['ticks']:2d} ({metrics['elapsed_s']:.1f}s)",
            flush=True,
        )

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    total_s = round(time.time() - t0, 1)
    est_usd = round(total_s / 3600.0 * H100_USD_PER_HR, 3)
    print(f"[5Domains:{tag}] DONE in {total_s}s (~${est_usd})", flush=True)
    return {
        "tag": tag,
        "model_path": model_path,
        "total_s": total_s,
        "est_usd": est_usd,
        "results": rows,
    }


@app.local_entrypoint()
def main(
    out_path: str = "docs/swarm_code_5domains_n1024.json",
    base_seed: int = 960_000,
    only_base_domain: str = "",
) -> None:
    if only_base_domain:
        idx = DOMAINS.index(only_base_domain)
        res = run_domains_1024.remote(BASE_MODEL, "base_qwen3_4b", [only_base_domain], base_seed=base_seed + idx)
        print(json.dumps(res, indent=2))
        return

    h_ours = run_domains_1024.spawn(OURS_MODEL, "grpo_r4_online", DOMAINS, base_seed=base_seed)
    h_base = run_domains_1024.spawn(BASE_MODEL, "base_qwen3_4b", DOMAINS, base_seed=base_seed)

    res_ours = h_ours.get()
    res_base = h_base.get()

    total_gpu_s = round(res_ours["total_s"] + res_base["total_s"], 1)
    total_est_usd = round(total_gpu_s / 3600.0 * H100_USD_PER_HR, 3)

    payload = {
        "benchmark": "SwarmCodeBench-5Domains-N1024",
        "N": 1024,
        "modules_per_domain": 384,
        "total_modules_per_model": 384 * len(DOMAINS),
        "base_seed": base_seed,
        "p_crash": 0.05,
        "total_gpu_s": total_gpu_s,
        "est_usd": total_est_usd,
        "models": {
            "base_qwen3_4b": res_base,
            "grpo_r4_online": res_ours,
        },
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved 5-domain N=1024 results to {out} (total_gpu_s={total_gpu_s}s, ~${total_est_usd})")

    base_by_d = {r["domain"]: r for r in res_base["results"]}
    ours_by_d = {r["domain"]: r for r in res_ours["results"]}
    print("\n=== 5-Domain N=1,024 SwarmCodeBench: Base Qwen3-4B vs Ours (r4_online) ===")
    print(f"{'Domain':>8} | {'Base DAG%':>9} | {'Base Test%':>10} | {'Ours DAG%':>9} | {'Ours Test%':>10} | {'Grants':>6} | {'Reclaims':>8} | {'Ticks':>5}")
    print("-" * 82)
    for dom in DOMAINS:
        b = base_by_d[dom]
        o = ours_by_d[dom]
        print(
            f"{dom:>8} | {b['dag_completion_pct']:8.2f}% | {b['unit_test_pass_pct']:9.2f}% "
            f"| {o['dag_completion_pct']:8.2f}% | {o['unit_test_pass_pct']:9.2f}% "
            f"| {o['grants']:6d} | {o['reclaims']:8d} | {o['ticks']:5d}"
        )

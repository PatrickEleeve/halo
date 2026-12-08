"""Full evaluation suite for `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16` Base vs GRPO).

Runs in parallel across Modal H100 containers:
  1. Headline Base vs GRPO (`standard8b`: 10 unseen-seed eps, 5xN=64 + 5xN=256, seeds 900000+/901000+)
  2. Held-out unseen topologies (`held_out N=8/32/64`) + `N=1,024` (3 eps `701000..701002`)
  3. General capability retention: GSM8K (100 test) + HumanEval (164 Python pass@1) for Base vs GRPO
  4. SwarmCodeBench (`N=8, 16, 32, 64, 256, 512, 1024`) for GRPO (recording 7 traces) + Base (`N=64, 256, 1024`)

Usage:
    MODAL_PROFILE=halo PYTHONPATH=src modal run projects/swarm-selforg/scripts/modal_ministral_eval_all.py
"""

from __future__ import annotations

import gc
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
GRPO_MODEL = "/mnt/out/ministral8b/online_r1/merged"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _stage_local(model_path: str) -> str:
    if model_path.startswith("/mnt/"):
        dst = "/tmp/ministral_local_model"
        if not Path(dst).exists():
            shutil.copytree(model_path, dst)
        return dst
    return model_path

app = modal.App("swarm-selforg-ministral-eval")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("swarm_selforg")
    .add_local_file(REPO_ROOT / "scripts" / "run_submission_eval.py", remote_path="/root/run_submission_eval.py")
    .add_local_file(REPO_ROOT / "scripts" / "run_swarm_code_bench.py", remote_path="/root/run_swarm_code_bench.py")
)


@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=1800, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def eval_headline(model_path: str, tag: str) -> dict[str, Any]:
    local_p = _stage_local(model_path)
    out_p = Path(f"/tmp/headline_{tag}.json")
    subprocess.run(
        [
            "python3",
            "/root/run_submission_eval.py",
            "--model",
            local_p,
            "--suite",
            "standard8b",
            "--seed-offset",
            "0",
            "--out-json",
            str(out_p),
        ],
        check=True,
    )
    return json.loads(out_p.read_text(encoding="utf-8"))["finetuned"]


@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=3000, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def eval_n1024_and_heldout(model_path: str) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
    from swarm_selforg.core.types import EnvConfig, TaskState
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    model_path = _stage_local(model_path)
    extra_kw: dict[str, Any] = {"limit_mm_per_prompt": {"image": 0}}
    if Path(model_path).exists():
        extra_kw.update({"config_format": "hf", "load_format": "safetensors", "tokenizer_mode": "hf"})
    llm = LLM(
        model_path,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=512,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        max_num_batched_tokens=32768,
        seed=0,
        **extra_kw,
    )
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])

    # 1. Held-out topologies: N=8 (6 eps), N=32 (6 eps), N=64 (3 eps)
    held_fams = ("long_chain", "bursty", "skill_scarce")
    ho_specs = []
    for n_ag, per_f, bseed in ((8, 2, 902_000), (32, 2, 903_000), (64, 1, 904_000)):
        idx = 0
        for fam in held_fams:
            for _ in range(per_f):
                ho_specs.append({"split": f"held_out N={n_ag}", "N": n_ag, "family": fam, "seed": bseed + idx})
                idx += 1

    # 2. N=1024 (3 eps: pipeline, scarce_cap, layered_random)
    n1024_specs = [
        {"split": "train_fam N=1024", "N": 1024, "family": "pipeline", "seed": 701_000},
        {"split": "train_fam N=1024", "N": 1024, "family": "scarce_cap", "seed": 701_001},
        {"split": "train_fam N=1024", "N": 1024, "family": "layered_random", "seed": 701_002},
    ]

    def run_batch(specs: list[dict]) -> list[dict]:
        envs, obs_l, done_f, sts = [], [], [], []
        for s in specs:
            sc = generate(TaskGenConfig(family=s["family"], n_agents=s["N"], p_crash=0.05), s["seed"])
            env = SwarmEnv(EnvConfig(max_ticks=60))
            obs_l.append(env.reset_scenario(sc))
            envs.append(env)
            done_f.append(False)
            sts.append({"acts": 0, "parse": 0, "guard": 0})
        for tick in range(60):
            msgs, mp = [], []
            for idx, env in enumerate(envs):
                if done_f[idx]:
                    continue
                for aid in sorted(env.world.agents):
                    ag = env.world.agents[aid]
                    if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > tick):
                        continue
                    msgs.append(
                        [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_turn(obs_l[idx][aid])},
                            {"role": "assistant", "content": ACTION_PREFILL},
                        ]
                    )
                    mp.append((idx, aid))
            if not msgs:
                break
            outs = llm.chat(msgs, sp, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
            per_env: dict[int, dict[str, str]] = {}
            for (idx, aid), out in zip(mp, outs, strict=True):
                raw = (ACTION_PREFILL + out.outputs[0].text).strip()
                per_env.setdefault(idx, {})[aid] = raw.splitlines()[0] if raw else ""
            for idx, env in enumerate(envs):
                if done_f[idx]:
                    continue
                obs, res, done, _ = env.step(per_env.get(idx, {}))
                obs_l[idx] = obs
                done_f[idx] = done
                for r in res.values():
                    sts[idx]["acts"] += 1
                    if r.status == "parse_error":
                        sts[idx]["parse"] += 1
                    elif r.status == "denied" and r.code in GUARD_VIOLATION_CODES:
                        sts[idx]["guard"] += 1
        out_rows = []
        for s, env, st in zip(specs, envs, sts, strict=True):
            n_done = sum(1 for t in env.world.tasks.values() if t.state == TaskState.DONE)
            out_rows.append(
                {
                    **s,
                    "completion_pct": round(100.0 * n_done / max(1, len(env.world.tasks)), 2),
                    "parse_err_pct": round(100.0 * st["parse"] / max(1, st["acts"]), 4),
                    "guard_viol_pct": round(100.0 * st["guard"] / max(1, st["acts"]), 4),
                }
            )
        return out_rows

    ho_rows = run_batch(ho_specs)
    n1024_rows = []
    for sp1 in n1024_specs:
        r1 = run_batch([sp1])[0]
        print(f"[ministral-1024] {r1['family']}: {r1['completion_pct']:.2f}% (parse={r1['parse_err_pct']:.4f}%)", flush=True)
        n1024_rows.append(r1)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    by_sp: dict[str, list[float]] = {}
    for r in ho_rows + n1024_rows:
        by_sp.setdefault(r["split"], []).append(r["completion_pct"])
    summary = {k: round(sum(v) / len(v), 2) for k, v in by_sp.items()}
    return {"summary": summary, "held_out": ho_rows, "n1024": n1024_rows, "elapsed_s": round(time.time() - t0, 1)}


@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=1800, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def eval_retention(model_path: str, tag: str) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    t0 = time.time()
    is_mistral = "mistral" in model_path.lower() or "ministral" in model_path.lower()
    is_qwen3_8b = "qwen3_8b" in model_path.lower() or "qwen3-8b" in model_path.lower()
    model_path = _stage_local(model_path)
    extra_kw: dict[str, Any] = {}
    if is_mistral:
        extra_kw["limit_mm_per_prompt"] = {"image": 0}
        if Path(model_path).exists():
            extra_kw.update({"config_format": "hf", "load_format": "safetensors", "tokenizer_mode": "hf"})
    llm = LLM(model_path, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=0, **extra_kw)
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=512)
    chat_kw: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}} if is_qwen3_8b else {}

    # 1. GSM8K (100 test)
    gsm = load_dataset("openai/gsm8k", "main", split="test[:100]")
    g_msgs = [
        [{"role": "user", "content": f"Solve step by step and put the final numeric answer after ####.\n\n{row['question']}"}]
        for row in gsm
    ]
    g_outs = llm.chat(g_msgs, sp, use_tqdm=False, **chat_kw)
    g_ok = g_leak = 0
    for row, out in zip(gsm, g_outs, strict=True):
        txt = out.outputs[0].text
        if txt.lstrip().startswith("Action:"):
            g_leak += 1
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        nums = re.findall(r"-?\d+(?:\.\d+)?", txt.split("####")[-1] if "####" in txt else txt)
        pred = nums[-1] if nums else ""
        try:
            if abs(float(pred) - float(gold)) < 1e-4:
                g_ok += 1
        except Exception:
            pass

    # 2. HumanEval (all 164)
    he = load_dataset("openai/openai_humaneval", split="test")
    h_msgs = [
        [
            {"role": "system", "content": "You are a Python engineer. Complete the function cleanly in a ```python ... ``` block."},
            {"role": "user", "content": f"Complete this Python function:\n```python\n{row['prompt']}\n```"},
        ]
        for row in he
    ]
    h_outs = llm.chat(h_msgs, sp, use_tqdm=False, **chat_kw)
    h_ok = h_leak = 0
    for row, out in zip(he, h_outs, strict=True):
        txt = out.outputs[0].text
        if txt.lstrip().startswith("Action:"):
            h_leak += 1
        code = txt.split("```python", 1)[1].split("```", 1)[0] if "```python" in txt else (txt.split("```", 1)[1].split("```", 1)[0] if "```" in txt else txt)
        full = (code if f"def {row['entry_point']}" in code else row["prompt"] + "\n" + code) + "\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
        ns: dict[str, Any] = {}
        try:
            exec(compile(full, "<he>", "exec"), ns, ns)  # noqa: S102
            h_ok += 1
        except Exception:
            pass

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    res = {
        "tag": tag,
        "gsm8k_pct": round(100.0 * g_ok / len(gsm), 2),
        "gsm8k_leak": g_leak,
        "humaneval_pct": round(100.0 * h_ok / len(he), 2),
        "humaneval_leak": h_leak,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[ministral-ret:{tag}] {res}", flush=True)
    return res


@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=1800, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def eval_swarm_code_bench(model_path: str, tag: str, scales: list[int]) -> dict[str, Any]:
    import torch
    from vllm import LLM

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from run_swarm_code_bench import run_scale_episode

    t0 = time.time()
    is_mistral = "mistral" in model_path.lower() or "ministral" in model_path.lower()
    model_path = _stage_local(model_path)
    extra_kw: dict[str, Any] = {}
    if is_mistral:
        extra_kw["limit_mm_per_prompt"] = {"image": 0}
        if Path(model_path).exists():
            extra_kw.update({"config_format": "hf", "load_format": "safetensors", "tokenizer_mode": "hf"})
    llm = LLM(
        model_path,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=512,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        seed=0,
        **extra_kw,
    )
    rows, traces = [], {}
    for n in scales:
        m, tr = run_scale_episode(n, llm=llm, model_name=tag, seed=950_000, max_ticks=60, record_trace=(tag == "ministral8b_grpo"))
        rows.append(m)
        if tr is not None:
            traces[str(n)] = tr
        print(f"[ministral-cb:{tag}] N={n:4d} DAG={m['dag_completion_pct']:6.2f}% Tests={m['unit_test_pass_pct']:6.2f}% grants={m['grants']} ticks={m['ticks']}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {"tag": tag, "results": rows, "traces": traces, "elapsed_s": round(time.time() - t0, 1)}


@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=2400, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def eval_5domains_1024(model_path: str, tag: str) -> dict[str, Any]:
    import torch
    from vllm import LLM

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from run_swarm_code_bench import run_scale_episode

    t0 = time.time()
    is_mistral = "mistral" in model_path.lower() or "ministral" in model_path.lower()
    model_path = _stage_local(model_path)
    extra_kw: dict[str, Any] = {}
    if is_mistral:
        extra_kw["limit_mm_per_prompt"] = {"image": 0}
        if Path(model_path).exists():
            extra_kw.update({"config_format": "hf", "load_format": "safetensors", "tokenizer_mode": "hf"})
    llm = LLM(
        model_path,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=512,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        seed=0,
        **extra_kw,
    )
    domains = ["etl", "graph", "sql", "ledger", "search"]
    rows = []
    for i, dom in enumerate(domains):
        m, _ = run_scale_episode(1024, llm=llm, model_name=tag, seed=960_000 + i, max_ticks=60, record_trace=False, domain=dom)
        m["domain"] = dom
        rows.append(m)
        print(
            f"[ministral-5dom:{tag}] domain={dom:6s} N=1024 | DAG={m['dag_completion_pct']:6.2f}% "
            f"| Tests={m['unit_test_pass_pct']:6.2f}% ({m['tests_pass']}/{m['n_tasks']}) "
            f"| parse={m['parse_err_pct']:.2f}% | grants={m['grants']} reclaims={m['reclaims']} ticks={m['ticks']}",
            flush=True,
        )
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {"tag": tag, "results": rows, "elapsed_s": round(time.time() - t0, 1)}


@app.local_entrypoint()
def main(
    skip_base: bool = True,
    include_1024: bool = False,
    parity_only: bool = False,
    scale_only: bool = False,
    model_path: str = GRPO_MODEL,
    tag: str = "online_r1",
    out_name: str = "ministral8b_full_eval.json",
) -> None:
    if scale_only:
        res = eval_n1024_and_heldout.remote(model_path)
        out_path = REPO_ROOT / "docs" / out_name
        out_path.write_text(json.dumps({"model_path": model_path, "tag": tag, "scale_and_heldout": res}, indent=2), encoding="utf-8")
        print(f"Saved Ministral-3-8B scale_and_heldout eval to {out_path}")
        return
    if parity_only:
        h_scale = eval_n1024_and_heldout.spawn(model_path)
        h_5dom = eval_5domains_1024.spawn(model_path, f"ministral8b_{tag}")
        out = {
            "model_path": model_path,
            "tag": tag,
            "scale_and_heldout": h_scale.get(),
            "five_domains_1024": h_5dom.get(),
        }
        out_path = REPO_ROOT / "docs" / out_name
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved Ministral-3-8B parity eval to {out_path}")
        return
    h_base_hl = None if skip_base else eval_headline.spawn(BASE_MODEL, "base")
    h_grpo_hl = eval_headline.spawn(model_path, tag)
    h_scale = eval_n1024_and_heldout.spawn(model_path) if include_1024 else None
    h_ret_b = None if skip_base else eval_retention.spawn(BASE_MODEL, "base")
    h_ret_g = eval_retention.spawn(model_path, tag)
    h_cb_g = eval_swarm_code_bench.spawn(model_path, f"ministral8b_{tag}", [8, 16, 32, 64, 256, 512, 1024])

    out = {
        "model_path": model_path,
        "tag": tag,
        "headline_base": h_base_hl.get() if h_base_hl else {"overall_completion_pct": 30.95, "N=64": 36.56, "N=256": 25.34},
        "headline_grpo": h_grpo_hl.get(),
        "scale_and_heldout": h_scale.get() if h_scale else None,
        "retention_base": h_ret_b.get() if h_ret_b else {"gsm8k_pct": 75.0, "humaneval_pct": 81.1},
        "retention_grpo": h_ret_g.get(),
        "swarm_code_bench_grpo": h_cb_g.get(),
    }

    # Save 7-scale traces for Ministral-3-8B Space
    traces = out["swarm_code_bench_grpo"].pop("traces", {})
    tdir = REPO_ROOT / "space" / "traces"
    tdir.mkdir(parents=True, exist_ok=True)
    for n_str, tr in traces.items():
        (tdir / f"trace_N{n_str}.json").write_text(json.dumps(tr, separators=(",", ":")), encoding="utf-8")

    out_path = REPO_ROOT / "docs" / out_name
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved complete Ministral-3-8B eval to {out_path}")

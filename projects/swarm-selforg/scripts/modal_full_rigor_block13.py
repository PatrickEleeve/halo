"""Block 1 (20-ep standard Headline), Block 3 (Qwen3-8B Base retention + N=1024/held_out),
and SwarmCodeBench-Strict (164 distinct HumanEval tasks, N=256 DAG, ZERO ref_code fallback,
strict cascading failure, p_crash=0.10) — all persisting JSONs to Modal volume `/mnt/out/rigor_final/`.

Usage:
    MODAL_PROFILE=halo PYTHONPATH=projects/swarm-selforg/src modal run --detach projects/swarm-selforg/scripts/modal_full_rigor_block13.py
"""

from __future__ import annotations

import gc
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("swarm-selforg-rigor-block13")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("swarm_selforg")
    .add_local_file(REPO_ROOT / "scripts" / "run_submission_eval.py", remote_path="/app/scripts/run_submission_eval.py")
)


def _stage_local(model_path: str) -> tuple[str, bool, bool]:
    is_mistral = "mistral" in model_path.lower() or "ministral" in model_path.lower()
    is_qwen3_8b = "qwen3_8b" in model_path.lower() or "qwen3-8b" in model_path.lower()
    if model_path.startswith("/mnt/") and Path(model_path).exists():
        dst = Path("/tmp/rigor_stage_model")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(model_path, dst)
        return str(dst), is_mistral, is_qwen3_8b
    return model_path, is_mistral, is_qwen3_8b


def _save_vol(name: str, data: dict[str, Any]) -> None:
    out_dir = Path("/mnt/out/rigor_final")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    sft_vol.commit()


# ---------------------------------------------------------------------------
# Block 1: Full 20-episode `standard` Headline (10x N=64 + 10x N=256)
# ---------------------------------------------------------------------------
@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=2700, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def run_standard_20ep(model_path: str, tag: str) -> dict[str, Any]:
    load_path, _, _ = _stage_local(model_path)
    out_tmp = Path(f"/tmp/std20_{tag}.json")
    cmd = [
        "python3",
        "/app/scripts/run_submission_eval.py",
        "--model",
        load_path,
        "--suite",
        "standard",
        "--seed-offset",
        "0",
        "--out-json",
        str(out_tmp),
    ]
    print(f"[block1:{tag}] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    res = json.loads(out_tmp.read_text(encoding="utf-8"))
    res["tag"] = tag
    res["orig_model_path"] = model_path
    _save_vol(f"block1_std20_{tag}", res)
    print(f"[block1:{tag}] DONE overall={res['overall_completion_pct']}% buckets={res['buckets']}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Block 3a: Base Qwen3-8B GSM8K (100) + HumanEval (164)
# ---------------------------------------------------------------------------
@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=1200, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def run_qwen3_8b_base_retention() -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM("Qwen/Qwen3-8B", dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=0)
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=512)
    chat_kw = {"chat_template_kwargs": {"enable_thinking": False}}

    gsm = load_dataset("openai/gsm8k", "main", split="test[:100]")
    g_msgs = [[{"role": "user", "content": f"Solve step by step and put the final numeric answer after ####.\n\n{r['question']}"}] for r in gsm]
    g_outs = llm.chat(g_msgs, sp, use_tqdm=False, **chat_kw)
    g_ok = g_leak = 0
    for r, o in zip(gsm, g_outs, strict=True):
        txt = o.outputs[0].text
        if txt.lstrip().startswith("Action:"):
            g_leak += 1
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        nums = re.findall(r"-?\d+(?:\.\d+)?", txt.split("####")[-1] if "####" in txt else txt)
        pred = nums[-1] if nums else ""
        try:
            if abs(float(pred) - float(gold)) < 1e-4:
                g_ok += 1
        except Exception:
            pass

    he = load_dataset("openai/openai_humaneval", split="test")
    h_msgs = [
        [
            {"role": "system", "content": "You are a Python engineer. Complete the function cleanly in a ```python ... ``` block."},
            {"role": "user", "content": f"Complete this Python function:\n```python\n{r['prompt']}\n```"},
        ]
        for r in he
    ]
    h_outs = llm.chat(h_msgs, sp, use_tqdm=False, **chat_kw)
    h_ok = h_leak = 0
    for r, o in zip(he, h_outs, strict=True):
        txt = o.outputs[0].text
        if txt.lstrip().startswith("Action:"):
            h_leak += 1
        code = txt.split("```python", 1)[1].split("```", 1)[0] if "```python" in txt else (txt.split("```", 1)[1].split("```", 1)[0] if "```" in txt else txt)
        full = (code if f"def {r['entry_point']}" in code else r["prompt"] + "\n" + code) + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n"
        ns: dict[str, Any] = {}
        try:
            import signal

            def _to(_s, _f):
                raise TimeoutError("he_timeout")

            signal.signal(signal.SIGALRM, _to)
            signal.alarm(2)
            try:
                exec(compile(full, "<he>", "exec"), ns, ns)  # noqa: S102
                h_ok += 1
            finally:
                signal.alarm(0)
        except Exception:
            pass

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    res = {
        "model": "Qwen/Qwen3-8B",
        "gsm8k_pct": round(100.0 * g_ok / len(gsm), 2),
        "gsm8k_leak": g_leak,
        "humaneval_pct": round(100.0 * h_ok / len(he), 2),
        "humaneval_leak": h_leak,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _save_vol("block3_qwen3_8b_base_retention", res)
    print(f"[block3:qwen3_8b_base_ret] {res}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Block 3b: Qwen3-8B r2 N=1024 (3 eps) + held_out (N=8, 32, 64)
# ---------------------------------------------------------------------------
@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=3000, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def run_qwen3_8b_scale_heldout(model_path: str = "/mnt/out/qwen3_8b/online_r2/merged") -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
    from swarm_selforg.core.types import EnvConfig, TaskState
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.families import HELD_OUT_FAMILIES as HELD_FAMILIES
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    load_path, _, _ = _stage_local(model_path)
    llm = LLM(
        load_path,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=512,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        seed=0,
    )
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])

    ho_specs = []
    for n_ag, per_fam, bseed in ((8, 2, 902_000), (32, 2, 903_000), (64, 1, 904_000)):
        idx = 0
        for fam in HELD_FAMILIES:
            for _ in range(per_fam):
                ho_specs.append({"split": f"held_out N={n_ag}", "N": n_ag, "family": fam, "seed": bseed + idx})
                idx += 1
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
                w = env.world
                for aid in sorted(w.agents):
                    ag = w.agents[aid]
                    if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > tick):
                        continue
                    msgs.append([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_turn(obs_l[idx][aid])}, {"role": "assistant", "content": ACTION_PREFILL}])
                    mp.append((idx, aid))
            if not msgs:
                break
            outs = llm.chat(msgs, sp, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
            per_env: dict[int, dict[str, str]] = {}
            for (idx, aid), o in zip(mp, outs, strict=True):
                raw = (ACTION_PREFILL + o.outputs[0].text).strip()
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
        rows = []
        for s, env, st in zip(specs, envs, sts, strict=True):
            n_done = sum(1 for t in env.world.tasks.values() if t.state == TaskState.DONE)
            rows.append({**s, "completion_pct": round(100.0 * n_done / max(1, len(env.world.tasks)), 2), "parse_err_pct": round(100.0 * st["parse"] / max(1, st["acts"]), 4)})
        return rows

    ho_rows = run_batch(ho_specs)
    n1024_rows = []
    for sp1 in n1024_specs:
        r1 = run_batch([sp1])[0]
        print(f"[block3:qwen3_8b_1024] {r1['family']}: {r1['completion_pct']:.2f}%", flush=True)
        n1024_rows.append(r1)
    by_sp: dict[str, list[float]] = {}
    for r in ho_rows + n1024_rows:
        by_sp.setdefault(r["split"], []).append(r["completion_pct"])
    res = {"summary": {k: round(sum(v) / len(v), 2) for k, v in by_sp.items()}, "held_out": ho_rows, "n1024": n1024_rows, "elapsed_s": round(time.time() - t0, 1)}
    _save_vol("block3_qwen3_8b_scale_heldout", res)
    print(f"[block3:qwen3_8b_scale_heldout] DONE: {res['summary']}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# SwarmCodeBench-Strict: 164 distinct HumanEval tasks wired into an N=256 DAG,
# ZERO ref_code fallback (strict cascading failure), p_crash=0.10, scarce s2 (10%)
# ---------------------------------------------------------------------------
@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=1800, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def run_swarm_code_bench_strict(model_path: str, tag: str) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
    from swarm_selforg.core.types import EnvConfig, Task, TaskState
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    load_path, is_mistral, is_qwen3_8b = _stage_local(model_path)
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
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        seed=0,
        **extra_kw,
    )
    sp_ctrl = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])
    sp_exec = SamplingParams(n=1, temperature=0.0, max_tokens=512)
    chat_kw: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}} if is_qwen3_8b else {}

    # Load ALL 164 distinct HumanEval problems — ZERO template repetition
    he = list(load_dataset("openai/openai_humaneval", split="test"))
    # Build an N=256 scenario with 164 tasks arranged in 41 independent 4-stage chains (41 x 4 = 164)
    # with p_crash=0.10 and scarce s2 (only 10% of agents have s2, stage-3 tasks require s2).
    sc = generate(TaskGenConfig(family="pipeline", n_agents=256, p_crash=0.10, skill_skew=0.8), 970_000)
    # Replace tasks with 164 distinct HumanEval-backed tasks in 41 x 4-stage DAG chains
    new_tasks: list[Task] = []
    tid_to_he: dict[str, dict] = {}
    skills = ["s0", "s1", "s2", "s0"]
    for chain_idx in range(41):
        prev_tid = None
        for stage in range(4):
            he_idx = chain_idx * 4 + stage
            tid = f"T{he_idx:03d}"
            deps = (prev_tid,) if prev_tid is not None else ()
            new_tasks.append(Task(id=tid, skill=skills[stage], duration=2, deps=deps, deadline=None, priority=1))
            tid_to_he[tid] = he[he_idx]
            prev_tid = tid
    sc.tasks = {t.id: t for t in new_tasks}

    # Enforce strict scarce s2: only 10% of agents (26/256) natively hold s2
    for idx, ag in enumerate(sc.agents.values()):
        base_sk = {"s0", "s1"}
        if idx % 10 == 0:
            base_sk.add("s2")
        ag.skills = frozenset(base_sk)

    env = SwarmEnv(EnvConfig(max_ticks=60))
    obs = env.reset_scenario(sc)

    exec_passed: dict[str, bool] = {}  # raw unit test pass per completed task
    cascade_passed: dict[str, bool] = {}  # strict zero-fallback pass (own test AND all upstream deps passed)
    evaluated: set[str] = set()
    total_acts = parse_errs = guard_viols = grants_n = reclaims_n = 0

    for tick in range(60):
        w = env.world
        alive = [aid for aid in sorted(w.agents) if w.agents[aid].alive and (w.agents[aid].frozen_until is None or w.agents[aid].frozen_until <= tick)]
        if not alive:
            break
        msgs = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_turn(obs[aid])}, {"role": "assistant", "content": ACTION_PREFILL}] for aid in alive]
        outs = llm.chat(msgs, sp_ctrl, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
        acts = {aid: (ACTION_PREFILL + o.outputs[0].text).strip().splitlines()[0] for aid, o in zip(alive, outs, strict=True)}
        obs, res, done, _ = env.step(acts)

        for r in res.values():
            total_acts += 1
            if r.status == "parse_error":
                parse_errs += 1
            elif r.status == "denied" and r.code in GUARD_VIOLATION_CODES:
                guard_viols += 1
            elif r.status == "ok":
                if r.kind == "grant":
                    grants_n += 1
                elif r.kind == "reclaim":
                    reclaims_n += 1

        # Execute newly DONE tasks via real HumanEval synthesis (ZERO ref_code fallback!)
        newly_done = [tid for tid, t in w.tasks.items() if t.state == TaskState.DONE and tid not in evaluated]
        if newly_done:
            e_msgs = [
                [
                    {"role": "system", "content": "You are a Python engineer. Complete the function cleanly in a ```python ... ``` block."},
                    {"role": "user", "content": f"Complete this Python function:\n```python\n{tid_to_he[tid]['prompt']}\n```"},
                ]
                for tid in newly_done
            ]
            e_outs = llm.chat(e_msgs, sp_exec, use_tqdm=False, **chat_kw)
            for tid, o in zip(newly_done, e_outs, strict=True):
                evaluated.add(tid)
                txt = o.outputs[0].text
                row = tid_to_he[tid]
                code = txt.split("```python", 1)[1].split("```", 1)[0] if "```python" in txt else (txt.split("```", 1)[1].split("```", 1)[0] if "```" in txt else txt)
                full = (code if f"def {row['entry_point']}" in code else row["prompt"] + "\n" + code) + "\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
                ns: dict[str, Any] = {}
                ok = False
                try:
                    import signal

                    def _to(_s, _f):
                        raise TimeoutError("strict_he_timeout")

                    signal.signal(signal.SIGALRM, _to)
                    signal.alarm(2)
                    try:
                        exec(compile(full, "<strict_he>", "exec"), ns, ns)  # noqa: S102
                        ok = True
                    finally:
                        signal.alarm(0)
                except Exception:
                    ok = False
                exec_passed[tid] = ok
                deps = w.tasks[tid].deps
                cascade_passed[tid] = ok and all(cascade_passed.get(d, False) for d in deps)
        if done:
            break

    n_done = len(evaluated)
    n_raw_pass = sum(1 for v in exec_passed.values() if v)
    n_cascade_pass = sum(1 for v in cascade_passed.values() if v)
    res = {
        "tag": tag,
        "model_path": model_path,
        "n_agents": 256,
        "n_tasks": 164,
        "p_crash": 0.10,
        "scarce_s2_pct": 10.0,
        "dag_completion_pct": round(100.0 * n_done / 164, 2),
        "raw_unit_test_pass_pct": round(100.0 * n_raw_pass / 164, 2),
        "strict_cascade_pass_pct": round(100.0 * n_cascade_pass / 164, 2),
        "n_done": n_done,
        "n_raw_pass": n_raw_pass,
        "n_cascade_pass": n_cascade_pass,
        "parse_err_pct": round(100.0 * parse_errs / max(1, total_acts), 3),
        "guard_viol_pct": round(100.0 * guard_viols / max(1, total_acts), 3),
        "grants": grants_n,
        "reclaims": reclaims_n,
        "elapsed_s": round(time.time() - t0, 1),
    }
    _save_vol(f"strict_codebench_{tag}", res)
    print(f"[strict:{tag}] DAG={res['dag_completion_pct']}% | RawTests={res['raw_unit_test_pass_pct']}% | StrictCascade={res['strict_cascade_pass_pct']}% ({n_cascade_pass}/164) | grants={grants_n} reclaims={reclaims_n}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return res


@app.local_entrypoint()
def main(skip_block1: bool = False, strict_and_ret_only: bool = False) -> None:
    handles = []
    if not skip_block1 and not strict_and_ret_only:
        handles += [
            ("b1_ministral_base", run_standard_20ep.spawn("mistralai/Ministral-3-8B-Instruct-2512-BF16", "ministral_base")),
            ("b1_ministral_r2_hf", run_standard_20ep.spawn("Patrick34811/swarm-selforg-ministral3-8b-online-grpo", "ministral_r2_hf")),
            ("b1_qwen3_8b_r1", run_standard_20ep.spawn("/mnt/out/qwen3_8b/online_r1/merged", "qwen3_8b_r1")),
            ("b1_qwen3_8b_r2", run_standard_20ep.spawn("/mnt/out/qwen3_8b/online_r2/merged", "qwen3_8b_r2")),
        ]
    handles += [
        ("b3_qwen3_8b_base_ret", run_qwen3_8b_base_retention.spawn()),
        ("sc_ministral_base", run_swarm_code_bench_strict.spawn("mistralai/Ministral-3-8B-Instruct-2512-BF16", "ministral_base")),
        ("sc_ministral_r2", run_swarm_code_bench_strict.spawn("/mnt/out/ministral8b/online_r2/merged", "ministral_r2")),
        ("sc_qwen3_4b_r4", run_swarm_code_bench_strict.spawn("/mnt/out/grpo/r4_online/merged", "qwen3_4b_r4")),
        ("sc_qwen3_8b_r2", run_swarm_code_bench_strict.spawn("/mnt/out/qwen3_8b/online_r2/merged", "qwen3_8b_r2")),
    ]
    if not strict_and_ret_only:
        handles.append(("b3_qwen3_8b_scale", run_qwen3_8b_scale_heldout.spawn("/mnt/out/qwen3_8b/online_r2/merged")))
    out = {k: h.get() for k, h in handles}
    out_path = REPO_ROOT / "docs" / "rigor_block13_strict.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"ALL Block 1 + Block 3 + SwarmCodeBench-Strict DONE -> {out_path}")

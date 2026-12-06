"""Closed-loop multi-step rollout & ICRN scaling eval on Modal H100 (vLLM, T=0.0 greedy).

Evaluates Base, SFT r2, and GRPO r2-fix across 47 full 60-tick episodes:
  - In-distribution (5 TRAIN_FAMILIES): N=8 (10 eps), N=16 (10 eps), N=32 (10 eps), N=64 (5 eps)
  - Held-out (3 HELD_OUT_FAMILIES): N=8 (6 eps), N=32 (6 eps)
All seeds >= 600000 (strictly disjoint from SFT/GRPO training and offline eval).

Usage:
    MODAL_PROFILE=halo modal run scripts/modal_closed_loop_eval.py
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import modal

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

app = modal.App("swarm-selforg-closed-loop-eval")
hf_vol = modal.Volume.from_name("swarm-selforg-smoke-hf")
sft_vol = modal.Volume.from_name("swarm-selforg-sft")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python')
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/hf", "TMPDIR": "/tmp", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source("swarm_selforg")
)


def build_suite() -> list[dict]:
    """47 deterministic scenarios (horizon=60, p_crash=0.05, seeds 600000+)."""
    train_fams = ("pipeline", "fanout_fanin", "layered_random", "diamond_mesh", "scarce_cap")
    held_fams = ("long_chain", "bursty", "skill_scarce")
    suite: list[dict] = []
    # In-distribution scaling: N=8 (10), N=16 (10), N=32 (10), N=64 (5)
    for n_agents, n_per_fam, base_seed in ((8, 2, 600_000), (16, 2, 601_000), (32, 2, 602_000), (64, 1, 603_000)):
        idx = 0
        for fam in train_fams:
            for _ in range(n_per_fam):
                suite.append({"split": "train_fam", "N": n_agents, "family": fam, "seed": base_seed + idx})
                idx += 1
    # Held-out families: N=8 (6), N=32 (6)
    for n_agents, n_per_fam, base_seed in ((8, 2, 610_000), (32, 2, 611_000)):
        idx = 0
        for fam in held_fams:
            for _ in range(n_per_fam):
                suite.append({"split": "held_out", "N": n_agents, "family": fam, "seed": base_seed + idx})
                idx += 1
    return suite


def _summarize_episodes(ep_rows: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for r in ep_rows:
        key = f"{r['split']}_N{r['N']}"
        groups.setdefault(key, []).append(r)
    out = {}
    for key, rows in sorted(groups.items()):
        n = len(rows)
        tot_acts = sum(r["total_actions"] for r in rows)
        out[key] = {
            "episodes": n,
            "completion_rate": round(sum(r["G"] for r in rows) / n, 4),
            "deadline_miss_rate": round(sum(r["deadline_miss_rate"] for r in rows) / n, 4),
            "avg_ticks": round(sum(r["ticks"] for r in rows) / n, 1),
            "parse_err_rate": round(sum(r["parse_errors"] for r in rows) / max(1, tot_acts), 4),
            "denied_rate": round(sum(r["denied"] for r in rows) / max(1, tot_acts), 4),
            "guard_viol_rate": round(sum(r["guard_viols"] for r in rows) / max(1, tot_acts), 4),
            "grants_ok_per_ep": round(sum(r["grants_ok"] for r in rows) / n, 2),
            "causal_peer_done_per_ep": round(sum(r["causal_peer_done"] for r in rows) / n, 2),
            "handoffs_committed_per_ep": round(sum(r["handoffs_committed"] for r in rows) / n, 2),
            "reclaims_ok_per_ep": round(sum(r["reclaims_ok"] for r in rows) / n, 2),
        }
    return out


def _run_llm_suite(llm, suite: list[dict], lora_req, tag: str, max_ticks: int = 60) -> list[dict]:
    from vllm import SamplingParams

    from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
    from swarm_selforg.core.types import EnvConfig, TaskState
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=24)

    # Initialize all environments in the suite
    envs = []
    obs_list = []
    done_flags = []
    stats = []
    for spec in suite:
        sc = generate(TaskGenConfig(family=spec["family"], n_agents=spec["N"], p_crash=0.05), spec["seed"])
        env = SwarmEnv(EnvConfig(max_ticks=max_ticks))
        obs = env.reset_scenario(sc)
        envs.append(env)
        obs_list.append(obs)
        done_flags.append(False)
        stats.append(
            {
                "total_actions": 0,
                "parse_errors": 0,
                "denied": 0,
                "guard_viols": 0,
                "grants_ok": 0,
                "reclaims_ok": 0,
            }
        )

    total_prompts = 0
    for tick in range(max_ticks):
        # Gather all active agent observations across unfinished episodes
        req_msgs = []
        req_index: list[tuple[int, str]] = []
        for ei, env in enumerate(envs):
            if done_flags[ei]:
                continue
            world = env.world
            for aid in sorted(world.agents):
                ag = world.agents[aid]
                if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > world.tick):
                    continue
                req_msgs.append(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_turn(obs_list[ei][aid])},
                        {"role": "assistant", "content": ACTION_PREFILL},
                    ]
                )
                req_index.append((ei, aid))

        if not req_msgs:
            break

        total_prompts += len(req_msgs)
        outputs = llm.chat(
            req_msgs,
            sp,
            use_tqdm=False,
            lora_request=lora_req,
            continue_final_message=True,
            add_generation_prompt=False,
        )

        # Dispatch actions back to each active env
        acts_by_env: dict[int, dict[str, str]] = {}
        for (ei, aid), out in zip(req_index, outputs, strict=True):
            txt = (ACTION_PREFILL + out.outputs[0].text).strip()
            # Keep only first line in case model emits newline
            txt = txt.splitlines()[0].strip() if txt else "Action: wait"
            acts_by_env.setdefault(ei, {})[aid] = txt

        for ei, env in enumerate(envs):
            if done_flags[ei]:
                continue
            acts = acts_by_env.get(ei, {})
            obs, results, done, _info = env.step(acts)
            obs_list[ei] = obs
            done_flags[ei] = done
            st = stats[ei]
            for res in results.values():
                st["total_actions"] += 1
                if res.status == "parse_error":
                    st["parse_errors"] += 1
                elif res.status == "denied":
                    st["denied"] += 1
                    if res.code in GUARD_VIOLATION_CODES:
                        st["guard_viols"] += 1
                elif res.status == "ok":
                    if res.kind == "grant":
                        st["grants_ok"] += 1
                    elif res.kind == "reclaim":
                        st["reclaims_ok"] += 1

        if (tick + 1) % 10 == 0 or all(done_flags):
            active = sum(not d for d in done_flags)
            elapsed = time.time() - t0
            rate = total_prompts / elapsed if elapsed > 0 else 0.0
            print(
                f"[closed-loop {tag}] tick {tick + 1}/{max_ticks} | active_eps={active}/{len(envs)} "
                f"| prompts={total_prompts} ({rate:.1f}/s, {elapsed:.1f}s)",
                flush=True,
            )

    # Collect per-episode final metrics
    ep_rows = []
    for ei, (spec, env, st) in enumerate(zip(suite, envs, stats, strict=True)):
        world = env.world
        n_tasks = max(1, len(world.tasks))
        n_done = sum(1 for t in world.tasks.values() if t.state == TaskState.DONE)
        dl_tasks = [t for t in world.tasks.values() if t.deadline is not None]
        dl_miss = sum(1 for t in dl_tasks if t.state != TaskState.DONE)
        evts = env.event_log()
        causal_peer_done = sum(1 for e in evts if e.get("type") == "task_done" and e.get("causal_enablers"))
        handoffs_committed = sum(1 for e in evts if e.get("type") == "txn_committed")
        ep_rows.append(
            {
                **spec,
                "G": n_done / n_tasks,
                "n_done": n_done,
                "n_tasks": n_tasks,
                "deadline_miss_rate": (dl_miss / len(dl_tasks)) if dl_tasks else 0.0,
                "ticks": world.tick,
                "causal_peer_done": causal_peer_done,
                "handoffs_committed": handoffs_committed,
                **st,
            }
        )
    print(f"[closed-loop {tag}] finished {len(ep_rows)} eps in {time.time() - t0:.1f}s", flush=True)
    return ep_rows


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=32768,
    timeout=1080,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def run_closed_loop(
    sft_lora: str = "/mnt/out/r2/final",
    grpo_model: str = "/mnt/out/grpo/r2_kl08/merged",
) -> dict:
    import torch
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    t0 = time.time()
    suite = build_suite()
    base_suite = [s for s in suite if s["N"] in (8, 32)]

    # 1. Base (N=8,32) + SFT r2 (full 47 eps) sharing one vLLM engine
    print("[closed-loop] loading Base + SFT r2 LoRA...", flush=True)
    llm = LLM(
        BASE_MODEL,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        enable_lora=True,
        max_lora_rank=64,
        seed=0,
    )
    base_eps = _run_llm_suite(llm, base_suite, lora_req=None, tag="base")
    sft_eps = _run_llm_suite(llm, suite, lora_req=LoRARequest("sft", 1, sft_lora), tag="sft_r2")
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # 2. GRPO r2-fix merged model (full 47 eps)
    print(f"[closed-loop] loading GRPO r2-fix from {grpo_model}...", flush=True)
    llm2 = LLM(
        grpo_model,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        seed=0,
    )
    grpo_eps = _run_llm_suite(llm2, suite, lora_req=None, tag="grpo_r2_fix")
    del llm2
    gc.collect()

    total_s = round(time.time() - t0, 1)
    est_usd = round(total_s / 3600.0 * 4.74, 2)
    print(f"[closed-loop] ALL DONE in {total_s}s (~${est_usd})", flush=True)
    return {
        "total_s": total_s,
        "est_usd": est_usd,
        "summary": {
            "base": _summarize_episodes(base_eps),
            "sft_r2": _summarize_episodes(sft_eps),
            "grpo_r2_fix": _summarize_episodes(grpo_eps),
        },
        "episodes": {
            "base": base_eps,
            "sft_r2": sft_eps,
            "grpo_r2_fix": grpo_eps,
        },
    }


@app.local_entrypoint()
def main(out_path: str = "data/grpo_r2_eval_fix/closed_loop_llm.json"):
    res = run_closed_loop.remote()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1))
    print(f"Saved full closed-loop results to {p} (total_s={res['total_s']}s, ~${res['est_usd']})")

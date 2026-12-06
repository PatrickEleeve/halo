"""N=256 and N=1024 closed-loop scaling evaluation (CPU heuristics + Modal H100 vLLM).

Evaluates GRPO r2-fix (merged), SFT r2 (LoRA), and CPU heuristic baselines
(greedy, backoff, central-greedy, central-unbounded) on the exact same 7 scenarios:
  - N=256: 5 episodes (1 per TRAIN_FAMILIES), seeds 700000..700004
  - N=1024: 2 episodes (pipeline & scarce_cap), seeds 701000..701001
All episodes use max_ticks=60, p_crash=0.05.

Usage:
    # 1. CPU heuristic baselines (local venv):
    .venv/Scripts/python.exe scripts/modal_scale_256_1024.py --cpu-only

    # 2. Modal H100 closed-loop LLM eval (T=0.0 greedy, Action: prefill, max_tokens=24):
    MODAL_PROFILE=halo modal run scripts/modal_scale_256_1024.py
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

try:
    import modal
except ImportError:  # pragma: no cover - allows local .venv --cpu-only without modal installed
    modal = None

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
H100_USD_PER_HR = 4.74

TRAIN_FAMILIES = ("pipeline", "fanout_fanin", "layered_random", "diamond_mesh", "scarce_cap")
N1024_FAMILIES = ("pipeline", "scarce_cap")


def build_scale_suite(sizes: tuple[int, ...] = (256, 1024)) -> list[dict]:
    """7 deterministic scaling scenarios (horizon=60, p_crash=0.05, disjoint seeds 700000+)."""
    suite: list[dict] = []
    if 256 in sizes:
        for idx, fam in enumerate(TRAIN_FAMILIES):
            suite.append({"split": "train_fam", "N": 256, "family": fam, "seed": 700_000 + idx})
    if 1024 in sizes:
        for idx, fam in enumerate(N1024_FAMILIES):
            suite.append({"split": "train_fam", "N": 1024, "family": fam, "seed": 701_000 + idx})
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
        tot_grants = sum(r["grants_ok"] for r in rows)
        tot_causal = sum(r["causal_peer_done"] for r in rows)
        out[key] = {
            "episodes": n,
            "completion_rate": round(sum(r["G"] for r in rows) / n, 4),
            "deadline_miss_rate": round(sum(r["deadline_miss_rate"] for r in rows) / n, 4),
            "avg_ticks": round(sum(r["ticks"] for r in rows) / n, 1),
            "parse_err_rate": round(sum(r["parse_errors"] for r in rows) / max(1, tot_acts), 4),
            "denied_rate": round(sum(r["denied"] for r in rows) / max(1, tot_acts), 4),
            "guard_viol_rate": round(sum(r["guard_viols"] for r in rows) / max(1, tot_acts), 4),
            "grants_ok_per_ep": round(tot_grants / n, 2),
            "causal_peer_done_per_ep": round(tot_causal / n, 2),
            "grant_efficiency": round(tot_causal / tot_grants, 4) if tot_grants > 0 else None,
            "handoffs_committed_per_ep": round(sum(r["handoffs_committed"] for r in rows) / n, 2),
            "reclaims_ok_per_ep": round(sum(r["reclaims_ok"] for r in rows) / n, 2),
        }
    return out


def _collect_episode_row(spec: dict, env, st: dict) -> dict:
    from swarm_selforg.core.types import TaskState

    world = env.world
    n_tasks = max(1, len(world.tasks))
    n_done = sum(1 for t in world.tasks.values() if t.state == TaskState.DONE)
    dl_tasks = [t for t in world.tasks.values() if t.deadline is not None]
    dl_miss = sum(1 for t in dl_tasks if t.state != TaskState.DONE)
    evts = env.event_log()
    causal_peer_done = sum(1 for e in evts if e.get("type") == "task_done" and e.get("causal_enablers"))
    handoffs_committed = sum(1 for e in evts if e.get("type") == "txn_committed")
    return {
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


def _make_cpu_policy(name: str, n_agents: int):
    from swarm_selforg.policies.heuristic import (
        BackoffLocalPolicy,
        CentralGreedyPolicy,
        GreedyLocalPolicy,
    )

    if name == "greedy":
        return GreedyLocalPolicy()
    if name == "backoff":
        return BackoffLocalPolicy()
    if name == "central-greedy":
        return CentralGreedyPolicy(max_assignments_per_tick=12, view_limit=48)
    if name == "central-unbounded":
        return CentralGreedyPolicy(max_assignments_per_tick=max(64, n_agents), view_limit=max(256, 4 * n_agents))
    raise ValueError(f"Unknown CPU policy: {name}")


def run_cpu_baselines(
    suite: list[dict] | None = None,
    policies: tuple[str, ...] = ("greedy", "backoff", "central-greedy", "central-unbounded"),
    max_ticks: int = 60,
) -> dict:
    """Run deterministic CPU heuristic baselines on the exact scaling suite."""
    from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
    from swarm_selforg.core.types import EnvConfig
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.policies.heuristic import policy_ctx

    suite = suite or build_scale_suite()
    t0 = time.time()
    all_episodes: dict[str, list[dict]] = {}
    all_summaries: dict[str, dict] = {}

    for pol_name in policies:
        pt0 = time.time()
        ep_rows: list[dict] = []
        for spec in suite:
            et0 = time.time()
            sc = generate(TaskGenConfig(family=spec["family"], n_agents=spec["N"], p_crash=0.05), spec["seed"])
            env = SwarmEnv(EnvConfig(max_ticks=max_ticks))
            obs = env.reset_scenario(sc)
            policy = _make_cpu_policy(pol_name, spec["N"])
            st = {
                "total_actions": 0,
                "parse_errors": 0,
                "denied": 0,
                "guard_viols": 0,
                "grants_ok": 0,
                "reclaims_ok": 0,
            }
            for _tick in range(max_ticks):
                world = env.world
                ctx = policy_ctx(env)
                acts: dict[str, str] = {}
                for aid in world._agent_ids_sorted:
                    ag = world.agents[aid]
                    if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > world.tick):
                        continue
                    acts[aid] = policy.act(obs.get(aid, ""), aid, ctx)
                obs, results, done, _info = env.step(acts)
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
                if done:
                    break
            row = _collect_episode_row(spec, env, st)
            row["elapsed_s"] = round(time.time() - et0, 2)
            ep_rows.append(row)
            print(
                f"[cpu {pol_name}] N={spec['N']} {spec['family']} seed={spec['seed']} "
                f"G={row['G']:.3f} ({row['n_done']}/{row['n_tasks']}) "
                f"denied={row['denied'] / max(1, row['total_actions']):.3f} "
                f"ticks={row['ticks']} ({row['elapsed_s']}s)",
                flush=True,
            )
        all_episodes[pol_name] = ep_rows
        all_summaries[pol_name] = _summarize_episodes(ep_rows)
        print(f"[cpu {pol_name}] done in {time.time() - pt0:.1f}s", flush=True)

    return {
        "total_s": round(time.time() - t0, 1),
        "summary": all_summaries,
        "episodes": all_episodes,
    }


def _run_llm_suite(llm, suite: list[dict], lora_req, tag: str, max_ticks: int = 60) -> list[dict]:
    from vllm import SamplingParams

    from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
    from swarm_selforg.core.types import EnvConfig
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])

    # Pre-compute exact ChatML prefix/suffix once via tokenizer (identical to llm.chat, zero per-prompt Jinja overhead)
    tok = llm.get_tokenizer()
    sentinel = "__SWARM_OBS_SENTINEL__"
    tmpl = tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": sentinel},
            {"role": "assistant", "content": ACTION_PREFILL},
        ],
        tokenize=False,
        continue_final_message=True,
        add_generation_prompt=False,
    )
    prefix, suffix = tmpl.split(sentinel)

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
        prompts: list[str] = []
        req_index: list[tuple[int, str]] = []
        for ei, env in enumerate(envs):
            if done_flags[ei]:
                continue
            world = env.world
            for aid in world._agent_ids_sorted:
                ag = world.agents[aid]
                if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > world.tick):
                    continue
                prompts.append(prefix + user_turn(obs_list[ei][aid]) + suffix)
                req_index.append((ei, aid))

        if not prompts:
            break

        total_prompts += len(prompts)
        outputs = llm.generate(
            prompts,
            sp,
            use_tqdm=False,
            lora_request=lora_req,
        )

        acts_by_env: dict[int, dict[str, str]] = {}
        for (ei, aid), out in zip(req_index, outputs, strict=True):
            txt = (ACTION_PREFILL + out.outputs[0].text).strip()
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
                f"[scale {tag}] tick {tick + 1}/{max_ticks} | active_eps={active}/{len(envs)} "
                f"| prompts={total_prompts} ({rate:.1f}/s, {elapsed:.1f}s)",
                flush=True,
            )

    ep_rows = [_collect_episode_row(spec, env, st) for spec, env, st in zip(suite, envs, stats, strict=True)]
    print(f"[scale {tag}] finished {len(ep_rows)} eps in {time.time() - t0:.1f}s", flush=True)
    return ep_rows


if modal is not None:
    app = modal.App("swarm-selforg-scale-256-1024")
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

    @app.function(
        image=image,
        gpu="H100",
        cpu=4,
        memory=32768,
        timeout=720,
        volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
    )
    def run_single_model(
        model_path: str,
        tag: str,
        lora_path: str | None = None,
        sizes: list[int] | None = None,
    ) -> dict:
        import torch
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        t0 = time.time()
        suite = build_scale_suite(tuple(sizes) if sizes else (256,))
        use_lora = lora_path is not None
        print(f"[scale {tag}] loading model={model_path} lora={lora_path} eps={len(suite)}...", flush=True)
        llm_kwargs = {
            "dtype": "bfloat16",
            "max_model_len": 2048,
            "max_num_seqs": 1024,
            "max_num_batched_tokens": 32768,
            "gpu_memory_utilization": 0.90,
            "enable_prefix_caching": True,
            "seed": 0,
        }
        if use_lora:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = 64
        llm = LLM(model_path, **llm_kwargs)
        lora_req = LoRARequest(tag, 1, lora_path) if use_lora else None
        eps = _run_llm_suite(llm, suite, lora_req=lora_req, tag=tag)
        del llm
        gc.collect()
        torch.cuda.empty_cache()

        total_s = round(time.time() - t0, 1)
        est_usd = round(total_s / 3600.0 * H100_USD_PER_HR, 2)
        print(f"[scale {tag}] DONE in {total_s}s (~${est_usd})", flush=True)
        return {
            "tag": tag,
            "total_s": total_s,
            "est_usd": est_usd,
            "summary": _summarize_episodes(eps),
            "episodes": eps,
        }

    @app.local_entrypoint()
    def main(
        out_path: str = "data/scale_256_1024/llm_eval.json",
        sft_lora: str = "/mnt/out/r2/final",
        grpo_model: str = "/mnt/out/grpo/r2_kl08/merged",
        models: str = "grpo_r2_fix",
        sizes: str = "256",
    ):
        size_list = [int(x.strip()) for x in sizes.split(",") if x.strip()]
        model_list = [m.strip() for m in models.split(",") if m.strip()]
        handles = {}
        for m in model_list:
            if m == "grpo_r2_fix":
                handles[m] = run_single_model.spawn(grpo_model, "grpo_r2_fix", None, size_list)
            elif m == "sft_r2":
                handles[m] = run_single_model.spawn(BASE_MODEL, "sft_r2", sft_lora, size_list)
            else:
                raise ValueError(f"Unknown model tag: {m}")

        results = {m: h.get() for m, h in handles.items()}
        total_gpu_s = round(sum(r["total_s"] for r in results.values()), 1)
        est_usd = round(total_gpu_s / 3600.0 * H100_USD_PER_HR, 2)
        res = {
            "sizes": size_list,
            "total_gpu_s": total_gpu_s,
            "est_usd": est_usd,
            "per_model_s": {m: r["total_s"] for m, r in results.items()},
            "per_model_usd": {m: r["est_usd"] for m, r in results.items()},
            "summary": {m: r["summary"] for m, r in results.items()},
            "episodes": {m: r["episodes"] for m, r in results.items()},
        }
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res["summary"], indent=1))
        print(f"Saved scaling LLM results to {p} (total_gpu_s={total_gpu_s}s, ~${est_usd})")


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Run N=256/1024 CPU heuristic baselines locally.")
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU heuristic baselines locally.")
    parser.add_argument("--out", type=Path, default=Path("data/scale_256_1024/cpu_baselines.json"))
    args = parser.parse_args()
    if not args.cpu_only:
        parser.error("Pass --cpu-only for local CPU baselines, or run via `MODAL_PROFILE=halo modal run ...`.")
    res = run_cpu_baselines()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1))
    print(f"Saved CPU baselines to {args.out} (total_s={res['total_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

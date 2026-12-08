"""Standalone single-command evaluation script for the Halo Post-Training submission.

Runs with ZERO extra dependencies on the public Halo vLLM image
(``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0``) using pure-Python ``swarm_selforg``.

Usage (single model — for judge rerun on base and fine-tuned checkpoints):
    python3 projects/swarm-selforg/scripts/run_submission_eval.py \
        --model Patrick34811/swarm-selforg-qwen3-4b-grpo-r3 \
        --seed-offset 0

Usage (base + fine-tuned comparison in one command):
    python3 projects/swarm-selforg/scripts/run_submission_eval.py \
        --model Patrick34811/swarm-selforg-qwen3-4b-grpo-r3 \
        --compare-base \
        --seed-offset 0
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from swarm_selforg.core.rules import GUARD_VIOLATION_CODES  # noqa: E402
from swarm_selforg.core.types import EnvConfig, TaskState  # noqa: E402
from swarm_selforg.env import SwarmEnv  # noqa: E402
from swarm_selforg.gen.config import TaskGenConfig  # noqa: E402
from swarm_selforg.gen.generator import generate  # noqa: E402
from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn  # noqa: E402

TRAIN_FAMILIES = ("pipeline", "fanout_fanin", "layered_random", "diamond_mesh", "scarce_cap")
HELD_FAMILIES = ("long_chain", "bursty", "skill_scarce")


def build_suite(suite_name: str, seed_offset: int) -> list[dict]:
    suite: list[dict] = []
    # Standard: 20 unseen-seed episodes (10 x N=64, 10 x N=256)
    per_fam_train = 1 if suite_name == "standard8b" else 2
    for n_agents, per_fam, base_seed in ((64, per_fam_train, 900_000), (256, per_fam_train, 901_000)):
        idx = 0
        for fam in TRAIN_FAMILIES:
            for _ in range(per_fam):
                suite.append(
                    {
                        "split": "train_fam",
                        "N": n_agents,
                        "family": fam,
                        "seed": base_seed + seed_offset * 100 + idx,
                    }
                )
                idx += 1
    if suite_name == "full":
        for n_agents, per_fam, base_seed in ((8, 4, 902_000), (32, 4, 903_000), (64, 2, 904_000)):
            idx = 0
            for fam in HELD_FAMILIES:
                for _ in range(per_fam):
                    suite.append(
                        {
                            "split": "held_out",
                            "N": n_agents,
                            "family": fam,
                            "seed": base_seed + seed_offset * 100 + idx,
                        }
                    )
                    idx += 1
    return suite


def evaluate_model(
    model_path: str,
    suite: list[dict],
    *,
    temperature: float = 0.0,
    max_ticks: int = 60,
    vllm_seed: int = 0,
    gpu_memory_utilization: float = 0.88,
) -> dict:
    import torch
    from vllm import LLM, SamplingParams

    t0 = time.time()
    print(f"[eval] Loading model: {model_path}", flush=True)
    extra_kw: dict = {}
    if "mistral" in model_path.lower() or "ministral" in model_path.lower():
        extra_kw["limit_mm_per_prompt"] = {"image": 0}
        if Path(model_path).exists() and (Path(model_path) / "config.json").exists():
            extra_kw.update({"config_format": "hf", "load_format": "safetensors", "tokenizer_mode": "hf"})
    llm = LLM(
        model_path,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_seqs=1024,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=True,
        max_num_batched_tokens=32768,
        seed=vllm_seed,
        **extra_kw,
    )
    sp = SamplingParams(n=1, temperature=temperature, max_tokens=24, stop=["\n"])

    envs, obs_list, done_flags, stats = [], [], [], []
    for spec in suite:
        sc = generate(TaskGenConfig(family=spec["family"], n_agents=spec["N"], p_crash=0.05), spec["seed"])
        env = SwarmEnv(EnvConfig(max_ticks=max_ticks))
        obs = env.reset_scenario(sc)
        envs.append(env)
        obs_list.append(obs)
        done_flags.append(False)
        stats.append({"acts": 0, "parse_err": 0, "guard_viol": 0})

    for tick in range(max_ticks):
        msgs = []
        mapping = []
        for idx, env in enumerate(envs):
            if done_flags[idx]:
                continue
            world = env.world
            for aid in sorted(world.agents):
                ag = world.agents[aid]
                if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > tick):
                    continue
                msgs.append(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_turn(obs_list[idx][aid])},
                        {"role": "assistant", "content": ACTION_PREFILL},
                    ]
                )
                mapping.append((idx, aid))
        if not msgs:
            break

        outs = llm.chat(
            msgs,
            sp,
            use_tqdm=False,
            continue_final_message=True,
            add_generation_prompt=False,
        )
        per_env_acts: dict[int, dict[str, str]] = {}
        for (idx, aid), out in zip(mapping, outs, strict=True):
            raw = (ACTION_PREFILL + out.outputs[0].text).strip()
            per_env_acts.setdefault(idx, {})[aid] = raw.splitlines()[0] if raw else ""

        if (tick + 1) % 10 == 0 or tick == 0:
            elapsed_t = time.time() - t0
            print(f"[eval] tick {tick + 1:02d}/{max_ticks} | batch={len(msgs)} | elapsed={elapsed_t:.1f}s", flush=True)
        for idx, env in enumerate(envs):
            if done_flags[idx]:
                continue
            obs, results, done, _info = env.step(per_env_acts.get(idx, {}))
            obs_list[idx] = obs
            done_flags[idx] = done
            st = stats[idx]
            for res in results.values():
                st["acts"] += 1
                if res.status == "parse_error":
                    st["parse_err"] += 1
                elif res.status == "denied" and res.code in GUARD_VIOLATION_CODES:
                    st["guard_viol"] += 1

    episodes = []
    by_bucket: dict[str, list[dict]] = {}
    for spec, env, st in zip(suite, envs, stats, strict=True):
        world = env.world
        n_tasks = len(world.tasks)
        n_done = sum(1 for t in world.tasks.values() if t.state == TaskState.DONE)
        comp = n_done / max(1, n_tasks)
        rec = {
            **spec,
            "completion": round(comp, 6),
            "parse_err_rate": round(st["parse_err"] / max(1, st["acts"]), 6),
            "guard_viol_rate": round(st["guard_viol"] / max(1, st["acts"]), 6),
            "acts": st["acts"],
        }
        episodes.append(rec)
        key = f"{spec['split']} N={spec['N']}"
        by_bucket.setdefault(key, []).append(rec)

    bucket_summary = {}
    for key, recs in by_bucket.items():
        bucket_summary[key] = {
            "episodes": len(recs),
            "completion_pct": round(100.0 * sum(r["completion"] for r in recs) / len(recs), 2),
            "parse_err_pct": round(100.0 * sum(r["parse_err_rate"] for r in recs) / len(recs), 3),
            "guard_viol_pct": round(100.0 * sum(r["guard_viol_rate"] for r in recs) / len(recs), 3),
        }

    overall_comp = round(100.0 * sum(r["completion"] for r in episodes) / max(1, len(episodes)), 2)
    overall_parse = round(100.0 * sum(r["parse_err_rate"] for r in episodes) / max(1, len(episodes)), 3)
    overall_guard = round(100.0 * sum(r["guard_viol_rate"] for r in episodes) / max(1, len(episodes)), 3)
    elapsed = round(time.time() - t0, 1)

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_path,
        "elapsed_s": elapsed,
        "overall_completion_pct": overall_comp,
        "overall_parse_err_pct": overall_parse,
        "overall_guard_viol_pct": overall_guard,
        "buckets": bucket_summary,
        "episodes": episodes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Halo Post-Training submission eval (base vs fine-tuned)")
    ap.add_argument("--model", default="Patrick34811/swarm-selforg-qwen3-4b-grpo-r3")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--compare-base", action="store_true", help="Also evaluate --base-model on identical seeds")
    ap.add_argument("--suite", choices=["standard8b", "standard", "full"], default="standard8b")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-ticks", type=int, default=60)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    results: dict[str, dict] = {}
    if args.compare_base:
        with tempfile.TemporaryDirectory() as tmpdir:
            for tag, mpath in (("base", args.base_model), ("finetuned", args.model)):
                tmp_out = Path(tmpdir) / f"{tag}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--model",
                    mpath,
                    "--suite",
                    args.suite,
                    "--seed-offset",
                    str(args.seed_offset),
                    "--temperature",
                    str(args.temperature),
                    "--max-ticks",
                    str(args.max_ticks),
                    "--gpu-memory-utilization",
                    str(args.gpu_memory_utilization),
                    "--out-json",
                    str(tmp_out),
                ]
                subprocess.run(cmd, check=True)
                results[tag] = json.loads(tmp_out.read_text(encoding="utf-8"))["finetuned"]
    else:
        suite = build_suite(args.suite, args.seed_offset)
        results["finetuned"] = evaluate_model(
            args.model,
            suite,
            temperature=args.temperature,
            max_ticks=args.max_ticks,
            vllm_seed=args.seed_offset,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )

    print("\n=== Halo Submission Eval Summary ===")
    for tag, res in results.items():
        print(
            f"[{tag:9s}] {res['model']} | overall={res['overall_completion_pct']:.2f}% "
            f"| parse_err={res['overall_parse_err_pct']:.3f}% "
            f"| guard_viol={res['overall_guard_viol_pct']:.3f}% ({res['elapsed_s']}s)"
        )
        for bname, bstats in res["buckets"].items():
            print(
                f"   - {bname:16s}: {bstats['completion_pct']:6.2f}% "
                f"(parse_err={bstats['parse_err_pct']:.3f}%, guard_viol={bstats['guard_viol_pct']:.3f}%, "
                f"n={bstats['episodes']})"
            )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved JSON results to {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

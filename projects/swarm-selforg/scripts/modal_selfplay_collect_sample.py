"""Collect on-policy self-play closed-loop states and sample k=8 completions in ONE Modal H100 run.

Uses `/mnt/out/grpo/r2_kl08/merged` as ALL N agents in closed-loop rollouts across N=8/16/32/64
(disjoint seeds 850000+, horizon 60, p_crash=0.05) to capture true multi-agent contention states,
then immediately samples k=8 (T=1.0, Action: prefill, max_tokens=48) on the collected states.

Usage:
    MODAL_PROFILE=halo PYTHONPATH=src modal run scripts/modal_selfplay_collect_sample.py
"""

from __future__ import annotations

import json
import pickle
import time
from collections import Counter
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
DEFAULT_MODEL = "/mnt/out/grpo/r2_kl08/merged"

app = modal.App("swarm-selforg-selfplay-r3")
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
    memory=49152,
    timeout=900,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def collect_and_sample(
    model_path: str = DEFAULT_MODEL,
    n_target: int = 4500,
    seed_start: int = 850_000,
    k: int = 8,
    max_tokens: int = 48,
) -> dict:
    from vllm import LLM, SamplingParams

    from swarm_selforg.core.rng import rng
    from swarm_selforg.core.types import EnvConfig
    from swarm_selforg.data.decision_types import (
        DEFAULT_TYPE_WEIGHTS,
        decision_tags,
        primary_type,
    )
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.families import TRAIN_FAMILIES
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.policies.heuristic import DEFAULT_TEAMMATE_MIX, mix_policy_names
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    print(f"[selfplay] Loading {model_path}...", flush=True)
    llm = LLM(
        model_path,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        max_num_batched_tokens=32768,
        seed=0,
    )
    print(f"[selfplay] Model loaded in {time.time() - t0:.1f}s", flush=True)

    # 1. Build 45 self-play episodes across N=8 (10), N=16 (15), N=32 (15), N=64 (5)
    # Focus heavily on N=16/32/64 where multi-agent contention dominates.
    specs: list[dict] = []
    plan = [(8, 2, 0), (16, 3, 1000), (32, 3, 2000), (64, 1, 3000)]
    for n_agents, per_fam, off in plan:
        idx = 0
        for fam in TRAIN_FAMILIES:
            for _ in range(per_fam):
                specs.append({"N": n_agents, "family": fam, "seed": seed_start + off + idx})
                idx += 1

    envs = []
    obs_list = []
    done_flags = []
    mixes = []
    for sp_cfg in specs:
        sc = generate(TaskGenConfig(family=sp_cfg["family"], n_agents=sp_cfg["N"], p_crash=0.05), sp_cfg["seed"])
        env = SwarmEnv(EnvConfig(max_ticks=60))
        obs = env.reset_scenario(sc)
        envs.append(env)
        obs_list.append(obs)
        done_flags.append(False)
        # Heuristic continuation mix for offline branch_rollouts scoring
        mixes.append(mix_policy_names(sc.agents, DEFAULT_TEAMMATE_MIX, sp_cfg["seed"]))

    # Stratified quotas across decision types
    weights = dict(DEFAULT_TYPE_WEIGHTS)
    # Boost contested / grant / handoff / crashed slightly for self-play
    weights["contested"] = weights.get("contested", 1.0) * 1.6
    wsum = sum(weights.values())
    quota = {t: max(10, round(w / wsum * n_target)) for t, w in weights.items() if w > 0}
    counts: Counter = Counter()
    collected: list[dict] = []

    sp_roll = SamplingParams(n=1, temperature=0.2, top_p=0.95, max_tokens=24, stop=["\n"])
    t_roll = time.time()
    total_roll_prompts = 0

    for tick in range(60):
        req_msgs = []
        req_index: list[tuple[int, str]] = []
        # Sample candidate states from active agents before stepping
        for ei, env in enumerate(envs):
            if done_flags[ei]:
                continue
            world = env.world
            pick = rng(specs[ei]["seed"], f"sp_pick:{tick}")
            snap = None
            alive_ids = [
                aid
                for aid in sorted(world.agents)
                if world.agents[aid].alive
                and (world.agents[aid].frozen_until is None or world.agents[aid].frozen_until <= world.tick)
            ]
            # Collect up to 4 candidate agents per episode per tick (to stay fast & diverse)
            if len(collected) < n_target and alive_ids:
                cand_ids = list(alive_ids)
                pick.shuffle(cand_ids)
                taken_ep = 0
                for aid in cand_ids:
                    if taken_ep >= 4 or len(collected) >= n_target:
                        break
                    tags = decision_tags(world, aid)
                    ptype = primary_type(tags)
                    if ptype not in quota or counts[ptype] >= quota[ptype]:
                        continue
                    if snap is None:
                        snap = env.snapshot()
                    counts[ptype] += 1
                    taken_ep += 1
                    collected.append(
                        {
                            "id": f"sp_n{specs[ei]['N']}_{len(collected)}",
                            "family": specs[ei]["family"],
                            "seed": specs[ei]["seed"],
                            "tick": world.tick,
                            "agent": aid,
                            "obs": obs_list[ei][aid],
                            "snapshot": snap,
                            "mix": mixes[ei],
                            "tags": tags,
                            "type": ptype,
                        }
                    )

            for aid in alive_ids:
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
        total_roll_prompts += len(req_msgs)
        outputs = llm.chat(
            req_msgs,
            sp_roll,
            use_tqdm=False,
            continue_final_message=True,
            add_generation_prompt=False,
        )
        acts_by_env: dict[int, dict[str, str]] = {}
        for (ei, aid), out in zip(req_index, outputs, strict=True):
            txt = (ACTION_PREFILL + out.outputs[0].text).strip()
            txt = txt.splitlines()[0].strip() if txt else "Action: wait"
            acts_by_env.setdefault(ei, {})[aid] = txt

        for ei, env in enumerate(envs):
            if done_flags[ei]:
                continue
            obs, _res, done, _info = env.step(acts_by_env.get(ei, {}))
            obs_list[ei] = obs
            done_flags[ei] = done

        if (tick + 1) % 10 == 0 or all(done_flags):
            active = sum(not d for d in done_flags)
            dt = time.time() - t_roll
            print(
                f"[selfplay rollout] tick {tick + 1}/60 | active={active}/{len(envs)} "
                f"| collected={len(collected)}/{n_target} | roll_prompts={total_roll_prompts} ({dt:.1f}s)",
                flush=True,
            )

    print(
        f"[selfplay] Collected {len(collected)} on-policy states in {time.time() - t_roll:.1f}s | "
        f"by_N={dict(Counter(len(s['mix']) for s in collected))} | types={dict(counts)}",
        flush=True,
    )

    # 2. Sample k=8 completions (T=1.0, max_tokens=48) on all collected states in the SAME engine
    sp_k = SamplingParams(n=k, temperature=1.0, top_p=1.0, max_tokens=max_tokens)
    comp_rows = []
    t_samp = time.time()
    chunk = 400
    for i in range(0, len(collected), chunk):
        batch = collected[i : i + chunk]
        msgs = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_turn(s["obs"])},
                {"role": "assistant", "content": ACTION_PREFILL},
            ]
            for s in batch
        ]
        results = llm.chat(
            msgs,
            sp_k,
            use_tqdm=False,
            continue_final_message=True,
            add_generation_prompt=False,
        )
        for s, r in zip(batch, results, strict=True):
            comp_rows.append(
                {
                    "id": s["id"],
                    "texts": [ACTION_PREFILL + o.text for o in r.outputs],
                    "finish": [o.finish_reason for o in r.outputs],
                    "n_tokens": [len(o.token_ids) for o in r.outputs],
                }
            )
        dt = time.time() - t_samp
        print(
            f"[selfplay sample k={k}] {len(comp_rows)}/{len(collected)} states ({dt:.1f}s)",
            flush=True,
        )

    total_s = round(time.time() - t0, 1)
    est_usd = round(total_s / 3600.0 * 4.74, 2)
    print(f"[selfplay] ALL DONE in {total_s}s (~${est_usd})", flush=True)

    # Save directly onto volume as well for fast recovery
    vol_dir = Path("/mnt/out/grpo/r3_selfplay")
    vol_dir.mkdir(parents=True, exist_ok=True)
    (vol_dir / "states.pkl").write_bytes(pickle.dumps(collected, protocol=4))
    with (vol_dir / "completions_T1.0.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in comp_rows)
    sft_vol.commit()

    return {
        "n_states": len(collected),
        "by_N": dict(Counter(len(s["mix"]) for s in collected)),
        "by_type": dict(counts),
        "total_s": total_s,
        "est_usd": est_usd,
        "vol_dir": str(vol_dir),
    }


@app.local_entrypoint()
def main(
    out_dir: str = "data/grpo_r3_selfplay",
    model_path: str = DEFAULT_MODEL,
    n_target: int = 4500,
):
    res = collect_and_sample.remote(model_path=model_path, n_target=n_target)
    print(json.dumps(res, indent=1))
    print(f"Download with: modal volume get swarm-selforg-sft grpo/r3_selfplay/states.pkl {out_dir}/states.pkl")

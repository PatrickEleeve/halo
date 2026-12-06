"""Fresh-seed (900000+) statistical confirmation eval for GRPO r3-selfplay vs paired heuristics.

Evaluates 50 brand-new episodes (strictly disjoint from all training and prior eval seeds):
  - train_fam N=64: 10 eps (2 per family, seeds 900000..900009)
  - train_fam N=256: 10 eps (2 per family, seeds 901000..901009; 4x unseen N for r3, 8x for r2)
  - held_out N=8: 12 eps (4 per held-out family, seeds 902000..902011)
  - held_out N=32: 12 eps (4 per held-out family, seeds 903000..903011)
  - held_out N=64: 6 eps (2 per held-out family, seeds 904000..904005)

Computes exact paired per-seed deltas, win-rates, 95% bootstrap confidence intervals, and
two-sided paired sign-test p-values vs `backoff`, `greedy`, `central-greedy` (12/tick, view 48),
and `central-unbounded` (budget=max(64,N), view=max(256,4N)).

Usage:
    MODAL_PROFILE=halo PYTHONPATH=src modal run scripts/modal_rigor_eval.py
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODEL_PATH = "/mnt/out/grpo/r3_selfplay/merged"

app = modal.App("swarm-selforg-rigor-eval")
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


def build_rigor_suite() -> list[dict]:
    train_fams = ("pipeline", "fanout_fanin", "layered_random", "diamond_mesh", "scarce_cap")
    held_fams = ("long_chain", "bursty", "skill_scarce")
    suite: list[dict] = []
    for n_agents, per_fam, base_seed in ((64, 2, 900_000), (256, 2, 901_000)):
        idx = 0
        for fam in train_fams:
            for _ in range(per_fam):
                suite.append({"split": "train_fam", "N": n_agents, "family": fam, "seed": base_seed + idx})
                idx += 1
    for n_agents, per_fam, base_seed in ((8, 4, 902_000), (32, 4, 903_000), (64, 2, 904_000)):
        idx = 0
        for fam in held_fams:
            for _ in range(per_fam):
                suite.append({"split": "held_out", "N": n_agents, "family": fam, "seed": base_seed + idx})
                idx += 1
    return suite


def _bootstrap_ci95(xs: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    if len(xs) == 1:
        return xs[0], xs[0]
    rng_b = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng_b.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def _sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=1500,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def run_r3_rigor(model_path: str = MODEL_PATH) -> dict:
    from vllm import LLM, SamplingParams

    from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
    from swarm_selforg.core.types import EnvConfig, TaskState
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    print(f"[rigor] Loading {model_path}...", flush=True)
    llm = LLM(
        model_path,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        max_num_batched_tokens=32768,
        seed=0,
    )
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])
    suite = build_rigor_suite()

    envs, obs_list, done_flags, stats = [], [], [], []
    for spec in suite:
        sc = generate(TaskGenConfig(family=spec["family"], n_agents=spec["N"], p_crash=0.05), spec["seed"])
        env = SwarmEnv(EnvConfig(max_ticks=60))
        obs = env.reset_scenario(sc)
        envs.append(env)
        obs_list.append(obs)
        done_flags.append(False)
        stats.append({"total_actions": 0, "parse_errors": 0, "denied": 0, "guard_viols": 0, "grants_ok": 0, "reclaims_ok": 0})

    total_prompts = 0
    t_run = time.time()
    for tick in range(60):
        req_msgs, req_idx = [], []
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
                req_idx.append((ei, aid))
        if not req_msgs:
            break
        total_prompts += len(req_msgs)
        outputs = llm.chat(req_msgs, sp, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
        acts_by_env: dict[int, dict[str, str]] = {}
        for (ei, aid), out in zip(req_idx, outputs, strict=True):
            txt = (ACTION_PREFILL + out.outputs[0].text).strip()
            txt = txt.splitlines()[0].strip() if txt else "Action: wait"
            acts_by_env.setdefault(ei, {})[aid] = txt
        for ei, env in enumerate(envs):
            if done_flags[ei]:
                continue
            obs, results, done, _ = env.step(acts_by_env.get(ei, {}))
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
            dt = time.time() - t_run
            print(
                f"[rigor] tick {tick + 1}/60 | active={active}/{len(envs)} "
                f"| prompts={total_prompts} ({total_prompts / max(dt, 1e-6):.1f}/s, {dt:.1f}s)",
                flush=True,
            )

    ep_rows = []
    for spec, env, st in zip(suite, envs, stats, strict=True):
        world = env.world
        n_tasks = max(1, len(world.tasks))
        n_done = sum(1 for t in world.tasks.values() if t.state == TaskState.DONE)
        evts = env.event_log()
        ep_rows.append(
            {
                **spec,
                "G": n_done / n_tasks,
                "ticks": world.tick,
                "causal_peer_done": sum(1 for e in evts if e.get("type") == "task_done" and e.get("causal_enablers")),
                "handoffs_committed": sum(1 for e in evts if e.get("type") == "txn_committed"),
                **st,
            }
        )
    total_s = round(time.time() - t0, 1)
    est_usd = round(total_s / 3600.0 * 4.74, 2)
    print(f"[rigor] DONE in {total_s}s (~${est_usd})", flush=True)
    return {"total_s": total_s, "est_usd": est_usd, "episodes": ep_rows}


def run_heuristics_local(suite: list[dict]) -> dict[str, list[dict]]:
    from swarm_selforg.core.types import EnvConfig, TaskState
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.policies.heuristic import (
        CentralGreedyPolicy,
        make_policy,
        policy_ctx,
    )

    out: dict[str, list[dict]] = {}
    for name in ("greedy", "backoff", "central-greedy", "central-unbounded"):
        rows = []
        for spec in suite:
            sc = generate(TaskGenConfig(family=spec["family"], n_agents=spec["N"], p_crash=0.05), spec["seed"])
            env = SwarmEnv(EnvConfig(max_ticks=60))
            obs = env.reset_scenario(sc)
            if name == "central-unbounded":
                shared = CentralGreedyPolicy(
                    max_assignments_per_tick=max(64, spec["N"]),
                    view_limit=max(256, 4 * spec["N"]),
                )
                pols = {aid: shared for aid in env.world.agents}
            elif name == "central-greedy":
                shared = CentralGreedyPolicy(max_assignments_per_tick=12, view_limit=48)
                pols = {aid: shared for aid in env.world.agents}
            else:
                pols = {aid: make_policy(name) for aid in env.world.agents}
            done = False
            while not done:
                ctx = policy_ctx(env)
                acts = {aid: pols[aid].act(txt, aid, ctx) for aid, txt in obs.items()}
                obs, _res, done, _ = env.step(acts)
            n_tasks = max(1, len(env.world.tasks))
            n_done = sum(1 for t in env.world.tasks.values() if t.state == TaskState.DONE)
            rows.append({**spec, "G": n_done / n_tasks, "ticks": env.world.tick})
        out[name] = rows
    return out


def compute_paired_stats(r3_eps: list[dict], heur: dict[str, list[dict]]) -> dict:
    groups = sorted({f"{e['split']}_N{e['N']}" for e in r3_eps})
    summary = {}
    for g in groups:
        r3_g = [e for e in r3_eps if f"{e['split']}_N{e['N']}" == g]
        r3_gs = [e["G"] for e in r3_g]
        lo, hi = _bootstrap_ci95(r3_gs)
        tot_acts = sum(e["total_actions"] for e in r3_g)
        entry: dict = {
            "episodes": len(r3_g),
            "r3_mean": round(sum(r3_gs) / len(r3_gs), 4),
            "r3_ci95": [round(lo, 4), round(hi, 4)],
            "r3_parse_err": round(sum(e["parse_errors"] for e in r3_g) / max(1, tot_acts), 4),
            "r3_denied": round(sum(e["denied"] for e in r3_g) / max(1, tot_acts), 4),
            "r3_guard_viol": round(sum(e["guard_viols"] for e in r3_g) / max(1, tot_acts), 4),
            "vs": {},
        }
        for hname, heps in heur.items():
            h_by_seed = {e["seed"]: e["G"] for e in heps if f"{e['split']}_N{e['N']}" == g}
            h_gs = [h_by_seed[e["seed"]] for e in r3_g]
            deltas = [a - b for a, b in zip(r3_gs, h_gs, strict=True)]
            d_lo, d_hi = _bootstrap_ci95(deltas)
            wins = sum(d > 1e-9 for d in deltas)
            losses = sum(d < -1e-9 for d in deltas)
            ties = len(deltas) - wins - losses
            entry["vs"][hname] = {
                "base_mean": round(sum(h_gs) / len(h_gs), 4),
                "delta_mean": round(sum(deltas) / len(deltas), 4),
                "delta_ci95": [round(d_lo, 4), round(d_hi, 4)],
                "win_loss_tie": f"{wins}/{losses}/{ties}",
                "sign_p": round(_sign_test_p(wins, losses), 4),
            }
        summary[g] = entry
    return summary


@app.local_entrypoint()
def main(out_path: str = "data/grpo_r3_selfplay/rigor_eval_900k.json"):
    suite = build_rigor_suite()
    print(f"Launching Modal H100 rigor eval on {len(suite)} fresh-seed (900000+) episodes...", flush=True)
    call = run_r3_rigor.spawn()
    print("Running paired CPU heuristics in parallel while H100 runs...", flush=True)
    t_h = time.time()
    heur = run_heuristics_local(suite)
    print(f"CPU heuristics finished in {time.time() - t_h:.1f}s; waiting for H100...", flush=True)
    res = call.get()
    paired = compute_paired_stats(res["episodes"], heur)
    payload = {"total_s": res["total_s"], "est_usd": res["est_usd"], "paired_summary": paired, "r3_episodes": res["episodes"], "heuristics": heur}
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(paired, indent=1))
    print(f"Saved rigor eval to {p} (total_s={res['total_s']}s, ~${res['est_usd']})")

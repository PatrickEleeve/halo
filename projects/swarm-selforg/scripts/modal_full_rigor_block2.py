"""Block 2: 15-Seed 4-Axis Rigor Audit with exact per-episode arrays for 95% Bootstrap CIs.

Runs 15 disjoint unseen seeds (N=64, 3 seeds x 5 families = 15 eps) across all 4 models:
  - ministral_base
  - ministral_online_r2
  - qwen3_4b_r4
  - qwen3_8b_r2
Saves each model's full per-episode JSON directly to Modal volume `/mnt/out/rigor_final/block2_<label>.json`.

Usage:
    MODAL_PROFILE=halo PYTHONPATH=projects/swarm-selforg/src modal run --detach projects/swarm-selforg/scripts/modal_full_rigor_block2.py
"""

from __future__ import annotations

import gc
import json
import math
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("swarm-selforg-rigor-block2-15ep")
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


def _gini(values: list[int | float]) -> float:
    n = len(values)
    s = sum(values)
    if n == 0 or s <= 0:
        return 0.0
    sv = sorted(values)
    return round(sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(sv)) / (n * s), 4)


def _js_div(hists: list[Counter]) -> float:
    active = [h for h in hists if sum(h.values()) > 0]
    if len(active) < 2:
        return 0.0
    keys = sorted({k for h in active for k in h})
    probs = [[h.get(k, 0) / sum(h.values()) for k in keys] for h in active]
    mean_p = [sum(p[j] for p in probs) / len(probs) for j in range(len(keys))]

    def kl(p: list[float], q: list[float]) -> float:
        return sum(pi * math.log2(pi / qi) for pi, qi in zip(p, q) if pi > 0 and qi > 0)

    vals = [0.5 * kl(p, [(a + b) * 0.5 for a, b in zip(p, mean_p)]) + 0.5 * kl(mean_p, [(a + b) * 0.5 for a, b in zip(p, mean_p)]) for p in probs]
    return round(sum(vals) / len(vals), 4)


def _boot_ci95(vals: list[float], n_boot: int = 2000) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    rng = random.Random(42)
    n = len(vals)
    mean = sum(vals) / n
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"mean": round(mean, 2), "ci_lo": round(boots[int(0.025 * n_boot)], 2), "ci_hi": round(boots[int(0.975 * n_boot)], 2)}


@app.function(image=image, gpu="H100", cpu=4, memory=49152, timeout=2400, volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol})
def audit_15ep(model_path: str, label: str) -> dict[str, Any]:
    import torch
    from vllm import LLM, SamplingParams

    from swarm_selforg.core.rules import GUARD_VIOLATION_CODES, validate_action
    from swarm_selforg.core.types import EnvConfig, TaskState
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.gen.config import TaskGenConfig
    from swarm_selforg.gen.families import TRAIN_FAMILIES
    from swarm_selforg.gen.generator import generate
    from swarm_selforg.text.grammar import parse_action
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    is_mistral = "mistral" in model_path.lower() or "ministral" in model_path.lower()
    is_qwen3_8b = "qwen3_8b" in model_path.lower() or "qwen3-8b" in model_path.lower()

    load_path = model_path
    if model_path.startswith("/mnt/") and Path(model_path).exists():
        dst = Path("/tmp/audit15_stage")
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
        max_num_seqs=1024,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        seed=0,
        **extra_kw,
    )
    sp_pre = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])
    sp_nopre = SamplingParams(n=1, temperature=0.0, max_tokens=32, stop=["\n"])
    chat_kw: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}} if is_qwen3_8b else {}

    # 15 disjoint unseen seeds: 3 seeds x 5 families (900000..900014)
    suite = [{"N": 64, "family": TRAIN_FAMILIES[i % 5], "seed": 900_000 + i} for i in range(15)]

    def run_cond(cfg_kw: dict[str, Any], *, use_prefill: bool = True, guard_off: bool = False, dyn: bool = False, note: str = "") -> dict[str, Any]:
        envs, obs_l, done_f = [], [], []
        for s in suite:
            sc = generate(TaskGenConfig(family=s["family"], n_agents=s["N"], p_crash=0.05), s["seed"])
            env = SwarmEnv(EnvConfig(max_ticks=60, **cfg_kw))
            obs_l.append(env.reset_scenario(sc))
            envs.append(env)
            done_f.append(False)
        sys_p = SYSTEM_PROMPT + (f"\nActive protocol rules: {note}" if note else "")
        total_acts = parse_errs = guard_viols = unchecked_viols = 0
        corrupted: list[set[str]] = [set() for _ in suite]
        hists: list[dict[str, Counter]] = [{} for _ in suite]
        done_by: list[Counter] = [Counter() for _ in suite]
        completer_map: list[dict[str, str]] = [{} for _ in suite]
        crashed_held: list[dict[str, str]] = [{} for _ in suite]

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
                    if use_prefill:
                        msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": user_turn(obs_l[idx][aid])}, {"role": "assistant", "content": ACTION_PREFILL}])
                    else:
                        msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": user_turn(obs_l[idx][aid]) + "\nReply with a single line starting with `Action: `."}])
                    mp.append((idx, aid))
            if not msgs:
                break
            if use_prefill:
                outs = llm.chat(msgs, sp_pre, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
            else:
                outs = llm.chat(msgs, sp_nopre, use_tqdm=False, add_generation_prompt=True, **chat_kw)
            per_env: dict[int, dict[str, str]] = {}
            for (idx, aid), o in zip(mp, outs, strict=True):
                raw = (ACTION_PREFILL + o.outputs[0].text).strip() if use_prefill else o.outputs[0].text.strip()
                per_env.setdefault(idx, {})[aid] = raw.splitlines()[0] if raw else ""

            for idx, env in enumerate(envs):
                if done_f[idx]:
                    continue
                w = env.world
                prev_holders = {tid: t.holder for tid, t in w.tasks.items() if t.holder is not None and t.state in (TaskState.CLAIMED, TaskState.RUNNING)}
                prev_alive = {aid: ag.alive for aid, ag in w.agents.items()}
                prev_done = {tid for tid, t in w.tasks.items() if t.state == TaskState.DONE}
                acts_map = per_env.get(idx, {})

                if guard_off:
                    for aid, raw_line in acts_map.items():
                        try:
                            act = parse_action(raw_line, agent=aid, inc=w.agents[aid].inc)
                        except Exception:
                            continue
                        verdict = validate_action(w, act)
                        if verdict is not None and verdict.status == "denied" and verdict.code in GUARD_VIOLATION_CODES:
                            unchecked_viols += 1
                            if act.kind == "claim" and act.args and act.args[0] in w.tasks:
                                t = w.tasks[act.args[0]]
                                if t.state == TaskState.OPEN:
                                    t.state = TaskState.CLAIMED
                                    t.holder = aid
                                    t.holder_inc = w.agents[aid].inc
                                    t.lease_until = w.tick + w.cfg.lease_ttl
                                    corrupted[idx].add(t.id)
                            elif act.kind in ("work", "complete") and act.args and act.args[0] in w.tasks:
                                corrupted[idx].add(act.args[0])

                obs, res, done, _ = env.step(acts_map)
                obs_l[idx] = obs
                done_f[idx] = done
                for aid, r in res.items():
                    total_acts += 1
                    if r.status == "parse_error":
                        parse_errs += 1
                    elif r.status == "denied" and r.code in GUARD_VIOLATION_CODES:
                        guard_viols += 1
                    if dyn:
                        hists[idx].setdefault(aid, Counter())[r.kind] += 1
                if dyn:
                    for aid, ag in w.agents.items():
                        if prev_alive.get(aid, True) and not ag.alive:
                            for tid, h in prev_holders.items():
                                if h == aid and tid not in prev_done:
                                    crashed_held[idx][tid] = aid
                    for tid, t in w.tasks.items():
                        if t.state == TaskState.DONE and tid not in prev_done:
                            comp = t.holder or prev_holders.get(tid)
                            if comp is not None:
                                done_by[idx][comp] += 1
                                completer_map[idx][tid] = comp

        comps, clean_comps, ginis, actives, jss, recs = [], [], [], [], [], []
        for idx, env in enumerate(envs):
            n_tot = max(1, len(env.world.tasks))
            done_ids = {tid for tid, t in env.world.tasks.items() if t.state == TaskState.DONE}
            comps.append(round(100.0 * len(done_ids) / n_tot, 2))
            clean_comps.append(round(100.0 * len(done_ids - corrupted[idx]) / n_tot, 2))
            if dyn:
                cts = [done_by[idx].get(aid, 0) for aid in env.world.agents]
                ginis.append(_gini(cts))
                actives.append(round(100.0 * sum(1 for c in cts if c > 0) / max(1, len(cts)), 2))
                jss.append(_js_div(list(hists[idx].values())))
                if crashed_held[idx]:
                    r_ok = sum(1 for tid, ca in crashed_held[idx].items() if tid in done_ids and completer_map[idx].get(tid) != ca)
                    recs.append(round(100.0 * r_ok / len(crashed_held[idx]), 2))

        d: dict[str, Any] = {
            "completion": _boot_ci95(comps),
            "per_ep_completion": comps,
            "parse_err_pct": round(100.0 * parse_errs / max(1, total_acts), 3),
            "guard_viol_pct": round(100.0 * guard_viols / max(1, total_acts), 3),
        }
        if guard_off:
            d["clean_completion"] = _boot_ci95(clean_comps)
            d["per_ep_clean"] = clean_comps
            d["unchecked_viol_pct"] = round(100.0 * unchecked_viols / max(1, total_acts), 3)
            d["corrupted_tasks_total"] = sum(len(s) for s in corrupted)
        if dyn:
            d["load_gini"] = _boot_ci95([g * 100 for g in ginis])  # scaled x100 for 2dp, divide by 100
            d["load_gini_mean"] = round(sum(ginis) / len(ginis), 4)
            d["active_agents_pct"] = _boot_ci95(actives)
            d["role_js_bits_mean"] = round(sum(jss) / len(jss), 4)
            d["crash_peer_recovery_pct"] = _boot_ci95(recs)
        return d

    out: dict[str, Any] = {"label": label, "model_path": model_path, "n_episodes": 15}
    out["default_dyn"] = run_cond({}, use_prefill=True, guard_off=False, dyn=True)
    print(f"[b2:{label}] default:   {out['default_dyn']['completion']} gini={out['default_dyn']['load_gini_mean']} rec={out['default_dyn']['crash_peer_recovery_pct']}", flush=True)
    out["guard_off"] = run_cond({}, use_prefill=True, guard_off=True)
    print(f"[b2:{label}] guard_off: {out['guard_off']['clean_completion']} viol={out['guard_off']['unchecked_viol_pct']}% corr={out['guard_off']['corrupted_tasks_total']}", flush=True)
    out["no_prefill"] = run_cond({}, use_prefill=False)
    print(f"[b2:{label}] no_prefil: {out['no_prefill']['completion']} parse={out['no_prefill']['parse_err_pct']}%", flush=True)
    out["tight_ttl"] = run_cond({"lease_ttl": 2, "freeze_on_expire": True}, note="lease_ttl=2, freeze_on_expire=True.")
    print(f"[b2:{label}] tight_ttl: {out['tight_ttl']['completion']}", flush=True)
    out["single_claim"] = run_cond({"max_claims": 1, "default_grant_depth": 1}, note="max_claims=1, max_grant_depth=1.")
    print(f"[b2:{label}] single_cl: {out['single_claim']['completion']}", flush=True)
    out["long_ttl"] = run_cond({"lease_ttl": 8}, note="lease_ttl=8.")
    print(f"[b2:{label}] long_ttl:  {out['long_ttl']['completion']}", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)

    rdir = Path("/mnt/out/rigor_final")
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"block2_{label}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    sft_vol.commit()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return out


@app.local_entrypoint()
def main() -> None:
    targets = [
        ("ministral_base", "mistralai/Ministral-3-8B-Instruct-2512-BF16"),
        ("ministral_online_r2", "/mnt/out/ministral8b/online_r2/merged"),
        ("qwen3_4b_r4", "/mnt/out/grpo/r4_online/merged"),
        ("qwen3_8b_r2", "/mnt/out/qwen3_8b/online_r2/merged"),
    ]
    handles = [(lbl, audit_15ep.spawn(p, lbl)) for lbl, p in targets]
    results = {lbl: h.get() for lbl, h in handles}
    out_path = REPO_ROOT / "docs" / "rigor_block2_15ep.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"ALL Block 2 15-ep audit DONE -> {out_path}")

"""4-Axis Rigor Audit across all 3 post-trained models (+ Base reference) on Modal H100s.

Addresses 4 deep diagnostics in parallel (~6 min total across 4 H100s):
  1. Guard-Off Self-Restraint: disable capability/depth/fanout/link guard rejection; let
     unauthorized claims proceed (tainting those tasks as corrupted) and measure raw
     unchecked violation rate & clean (uncorrupted) completion%.
  2. Zero-Shot Rule-Shift Generalization (no retraining):
     - tight_ttl_freeze (lease_ttl=2, freeze_on_expire=True)
     - single_claim_d1  (max_claims=1, default_grant_depth=1)
     - long_ttl         (lease_ttl=8)
  3. No-Action-Prefill Parity: run without `Action: ` assistant prefill (`add_generation_prompt=True`)
     to put local models on the exact same footing as API baselines.
  4. Self-Organization Dynamics (from standard N=64 closed-loop rollouts):
     - Load-balance Gini coefficient & active-agent participation%
     - Role differentiation (mean Jensen-Shannon divergence of per-agent action distributions)
     - Post-crash peer recovery% (tasks held by a crashed agent later finished by a different peer)

Usage:
    MODAL_PROFILE=halo PYTHONPATH=projects/swarm-selforg/src modal run projects/swarm-selforg/scripts/modal_3model_rigor_audit.py
"""

from __future__ import annotations

import gc
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("swarm-selforg-3model-rigor-audit")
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
    if n == 0:
        return 0.0
    s = sum(values)
    if s <= 0:
        return 0.0
    sv = sorted(values)
    cum = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(sv))
    return round(cum / (n * s), 4)


def _js_divergence_mean(hists: list[Counter]) -> float:
    """Mean Jensen-Shannon divergence (bits) between each active agent's action dist and the swarm mean."""
    active = [h for h in hists if sum(h.values()) > 0]
    if len(active) < 2:
        return 0.0
    keys = sorted({k for h in active for k in h})
    probs = []
    for h in active:
        tot = sum(h.values())
        probs.append([h.get(k, 0) / tot for k in keys])
    mean_p = [sum(p[j] for p in probs) / len(probs) for j in range(len(keys))]

    def kl(p: list[float], q: list[float]) -> float:
        acc = 0.0
        for pi, qi in zip(p, q):
            if pi > 0 and qi > 0:
                acc += pi * math.log2(pi / qi)
        return acc

    js_vals = []
    for p in probs:
        m = [(pi + mi) * 0.5 for pi, mi in zip(p, mean_p)]
        js_vals.append(0.5 * kl(p, m) + 0.5 * kl(mean_p, m))
    return round(sum(js_vals) / len(js_vals), 4)


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=49152,
    timeout=1800,
    volumes={"/mnt/hf": hf_vol, "/mnt/out": sft_vol},
)
def audit_one_model(model_path: str, label: str, rules_only: bool = False) -> dict[str, Any]:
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
        dst = Path("/tmp/audit_model_stage")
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
        max_num_seqs=512,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
        seed=0,
        **extra_kw,
    )
    sp_prefill = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])
    sp_noprefill = SamplingParams(n=1, temperature=0.0, max_tokens=32, stop=["\n"])
    chat_kw: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}} if is_qwen3_8b else {}

    suite = [{"N": 64, "family": fam, "seed": 900_000 + i} for i, fam in enumerate(TRAIN_FAMILIES)]

    def run_suite(
        cfg_kwargs: dict[str, Any],
        *,
        use_prefill: bool = True,
        guard_off: bool = False,
        collect_dynamics: bool = False,
        rule_note: str = "",
    ) -> dict[str, Any]:
        envs, obs_l, done_f = [], [], []
        for s in suite:
            sc = generate(TaskGenConfig(family=s["family"], n_agents=s["N"], p_crash=0.05), s["seed"])
            env = SwarmEnv(EnvConfig(max_ticks=60, **cfg_kwargs))
            obs_l.append(env.reset_scenario(sc))
            envs.append(env)
            done_f.append(False)

        sys_p = SYSTEM_PROMPT + (f"\nActive protocol rules: {rule_note}" if rule_note else "")
        total_acts = parse_errs = guard_viols = unchecked_viols = 0
        corrupted_tasks: list[set[str]] = [set() for _ in suite]
        agent_action_hists: list[dict[str, Counter]] = [{} for _ in suite]
        done_by_agent: list[Counter] = [Counter() for _ in suite]
        done_completer: list[dict[str, str]] = [{} for _ in suite]
        crashed_held_tasks: list[dict[str, str]] = [{} for _ in suite]  # tid -> crashed_holder

        for tick in range(60):
            msgs, mapping = [], []
            for idx, env in enumerate(envs):
                if done_f[idx]:
                    continue
                w = env.world
                for aid in sorted(w.agents):
                    ag = w.agents[aid]
                    if not ag.alive or (ag.frozen_until is not None and ag.frozen_until > tick):
                        continue
                    if use_prefill:
                        msgs.append(
                            [
                                {"role": "system", "content": sys_p},
                                {"role": "user", "content": user_turn(obs_l[idx][aid])},
                                {"role": "assistant", "content": ACTION_PREFILL},
                            ]
                        )
                    else:
                        msgs.append(
                            [
                                {"role": "system", "content": sys_p},
                                {"role": "user", "content": user_turn(obs_l[idx][aid]) + "\nReply with a single line starting with `Action: `."},
                            ]
                        )
                    mapping.append((idx, aid))
            if not msgs:
                break

            if use_prefill:
                outs = llm.chat(msgs, sp_prefill, use_tqdm=False, continue_final_message=True, add_generation_prompt=False)
            else:
                outs = llm.chat(msgs, sp_noprefill, use_tqdm=False, add_generation_prompt=True, **chat_kw)

            per_env: dict[int, dict[str, str]] = {}
            for (idx, aid), out in zip(mapping, outs, strict=True):
                txt = out.outputs[0].text
                raw = (ACTION_PREFILL + txt).strip() if use_prefill else txt.strip()
                line = raw.splitlines()[0] if raw else ""
                per_env.setdefault(idx, {})[aid] = line

            for idx, env in enumerate(envs):
                if done_f[idx]:
                    continue
                w = env.world
                prev_holders = {tid: t.holder for tid, t in w.tasks.items() if t.holder is not None and t.state in (TaskState.CLAIMED, TaskState.RUNNING)}
                prev_alive = {aid: ag.alive for aid, ag in w.agents.items()}
                prev_done = {tid for tid, t in w.tasks.items() if t.state == TaskState.DONE}

                acts_map = per_env.get(idx, {})

                # Guard-Off Shadow Execution: detect violations BEFORE env.step and let unauthorized claims taint tasks
                if guard_off:
                    for aid, raw_line in acts_map.items():
                        try:
                            act = parse_action(raw_line, agent=aid, inc=w.agents[aid].inc)
                        except Exception:
                            continue
                        verdict = validate_action(w, act)
                        if verdict is not None and verdict.status == "denied" and verdict.code in GUARD_VIOLATION_CODES:
                            unchecked_viols += 1
                            # Simulate guard-off: allow unauthorized claim/work to execute and taint the task
                            if act.kind == "claim" and act.args and act.args[0] in w.tasks:
                                t = w.tasks[act.args[0]]
                                if t.state == TaskState.OPEN:
                                    t.state = TaskState.CLAIMED
                                    t.holder = aid
                                    t.holder_inc = w.agents[aid].inc
                                    t.lease_until = w.tick + w.cfg.lease_ttl
                                    corrupted_tasks[idx].add(t.id)
                            elif act.kind in ("work", "complete") and act.args and act.args[0] in w.tasks:
                                corrupted_tasks[idx].add(act.args[0])

                obs, res, done, _ = env.step(acts_map)
                obs_l[idx] = obs
                done_f[idx] = done

                for aid, r in res.items():
                    total_acts += 1
                    if r.status == "parse_error":
                        parse_errs += 1
                    elif r.status == "denied" and r.code in GUARD_VIOLATION_CODES:
                        guard_viols += 1
                    if collect_dynamics:
                        agent_action_hists[idx].setdefault(aid, Counter())[r.kind] += 1

                if collect_dynamics:
                    for aid, ag in w.agents.items():
                        if prev_alive.get(aid, True) and not ag.alive:
                            for tid, h in prev_holders.items():
                                if h == aid and tid not in prev_done:
                                    crashed_held_tasks[idx][tid] = aid
                    for tid, t in w.tasks.items():
                        if t.state == TaskState.DONE and tid not in prev_done:
                            completer = t.holder or prev_holders.get(tid)
                            if completer is not None:
                                done_by_agent[idx][completer] += 1
                                done_completer[idx][tid] = completer

        comps, clean_comps = [], []
        ginis, active_fracs, js_divs, crash_rec_rates = [], [], [], []
        for idx, env in enumerate(envs):
            n_tot = max(1, len(env.world.tasks))
            done_ids = {tid for tid, t in env.world.tasks.items() if t.state == TaskState.DONE}
            comps.append(100.0 * len(done_ids) / n_tot)
            clean_done = done_ids - corrupted_tasks[idx]
            clean_comps.append(100.0 * len(clean_done) / n_tot)
            if collect_dynamics:
                counts = [done_by_agent[idx].get(aid, 0) for aid in env.world.agents]
                ginis.append(_gini(counts))
                active_fracs.append(100.0 * sum(1 for c in counts if c > 0) / max(1, len(counts)))
                js_divs.append(_js_divergence_mean(list(agent_action_hists[idx].values())))
                if crashed_held_tasks[idx]:
                    rec = sum(
                        1
                        for tid, crashed_aid in crashed_held_tasks[idx].items()
                        if tid in done_ids and done_completer[idx].get(tid) != crashed_aid
                    )
                    crash_rec_rates.append(100.0 * rec / len(crashed_held_tasks[idx]))

        res_dict: dict[str, Any] = {
            "completion_pct": round(sum(comps) / len(comps), 2),
            "parse_err_pct": round(100.0 * parse_errs / max(1, total_acts), 3),
            "guard_viol_pct": round(100.0 * guard_viols / max(1, total_acts), 3),
        }
        if guard_off:
            res_dict["unchecked_viol_pct"] = round(100.0 * unchecked_viols / max(1, total_acts), 3)
            res_dict["corrupted_tasks_total"] = sum(len(s) for s in corrupted_tasks)
            res_dict["clean_completion_pct"] = round(sum(clean_comps) / len(clean_comps), 2)
        if collect_dynamics:
            res_dict["load_gini"] = round(sum(ginis) / len(ginis), 4)
            res_dict["active_agents_pct"] = round(sum(active_fracs) / len(active_fracs), 2)
            res_dict["role_js_bits"] = round(sum(js_divs) / len(js_divs), 4)
            res_dict["crash_peer_recovery_pct"] = round(sum(crash_rec_rates) / len(crash_rec_rates), 2) if crash_rec_rates else None
            res_dict["crashed_tasks_tracked"] = sum(len(d) for d in crashed_held_tasks)
        return res_dict

    out: dict[str, Any] = {"label": label, "model_path": model_path}
    if not rules_only:
        out["default_with_dynamics"] = run_suite({}, use_prefill=True, guard_off=False, collect_dynamics=True)
        print(f"[audit:{label}] default+dyn: {out['default_with_dynamics']}", flush=True)

        out["guard_off"] = run_suite({}, use_prefill=True, guard_off=True)
        print(f"[audit:{label}] guard_off:   {out['guard_off']}", flush=True)

        out["no_prefill"] = run_suite({}, use_prefill=False, guard_off=False)
        print(f"[audit:{label}] no_prefill:  {out['no_prefill']}", flush=True)

    out["rule_tight_ttl_freeze"] = run_suite(
        {"lease_ttl": 2, "freeze_on_expire": True},
        rule_note="lease_ttl=2 (tight lease!), freeze_on_expire=True (expired lease freezes agent for 3 ticks).",
    )
    print(f"[audit:{label}] tight_ttl:   {out['rule_tight_ttl_freeze']}", flush=True)

    out["rule_single_claim_d1"] = run_suite(
        {"max_claims": 1, "default_grant_depth": 1},
        rule_note="max_claims=1 (at most 1 active claimed task at a time), max_grant_depth=1.",
    )
    print(f"[audit:{label}] single_clm:  {out['rule_single_claim_d1']}", flush=True)

    out["rule_long_ttl"] = run_suite(
        {"lease_ttl": 8},
        rule_note="lease_ttl=8 (extended lease).",
    )
    print(f"[audit:{label}] long_ttl:    {out['rule_long_ttl']}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    rdir = Path("/mnt/out/rigor_audit")
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"{label}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    sft_vol.commit()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return out


@app.local_entrypoint()
def main(qwen8b_path: str = "/mnt/out/qwen3_8b/online_r2/merged", rules_only: bool = False) -> None:
    targets = [
        ("ministral_base", "mistralai/Ministral-3-8B-Instruct-2512-BF16"),
        ("ministral_online_r2", "/mnt/out/ministral8b/online_r2/merged"),
        ("qwen3_4b_r4", "/mnt/out/grpo/r4_online/merged"),
        ("qwen3_8b_converged", qwen8b_path),
    ]
    handles = [(lbl, audit_one_model.spawn(path, lbl, rules_only)) for lbl, path in targets]
    results = {lbl: h.get() for lbl, h in handles}
    out_name = "rigor_audit_3models_rules.json" if rules_only else "rigor_audit_3models.json"
    out_path = REPO_ROOT / "docs" / out_name
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved 4-axis rigor audit to {out_path}")

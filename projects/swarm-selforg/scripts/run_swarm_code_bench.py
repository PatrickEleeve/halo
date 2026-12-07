"""SwarmCodeBench runner: Control Plane + Execution Plane multi-scale coding benchmark (N=8..1024).

At every tick:
  (a) Batch all alive agents' control-plane prompts (`ACTION_PREFILL = "Action: "`,
      `max_tokens=24`, `temperature=0.0`) in one `llm.chat(...)` call.
  (b) Step `SwarmEnv(EnvConfig(max_ticks=60))`.
  (c) For every newly completed DAG task, batch all execution-plane Python synthesis prompts
      (NO `Action:` prefill, `max_tokens=384`, `temperature=0.0`) in one `llm.chat(...)`,
      extract code, and run live isolated `verify_python_module(...)`. If it passes, store
      generated code; if it fails, record FAIL and fall back to `ref_code` ONLY for
      downstream dependency execution while accurately counting real unit-test pass rate.

Usage:
    # Local CPU dry-run (verifies 100% of ref_code unit tests + scarce s2 + 5% crashes):
    python scripts/run_swarm_code_bench.py --dry-run

    # Single-GPU vLLM run:
    python scripts/run_swarm_code_bench.py --model /mnt/out/grpo/r3_selfplay/merged --scales 8,16,32,64,256,512,1024
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from swarm_selforg.bench.swarm_code_bench import (
    SCALE_TO_SERVICES,
    CodeTaskSpec,
    build_swarm_code_scenario,
    extract_python_block,
    layout_circle_coords,
    verify_python_module,
)
from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
from swarm_selforg.core.types import EnvConfig, TaskState
from swarm_selforg.env import SwarmEnv
from swarm_selforg.policies.heuristic import make_policy, policy_ctx
from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

ALL_SCALES: tuple[int, ...] = (8, 16, 32, 64, 256, 512, 1024)
ACTIVE_VERBS = frozenset(
    {"claim", "work", "complete", "grant", "revoke", "offer", "accept", "propose_handoff", "sign_txn", "reclaim"}
)
EXEC_SYSTEM_PROMPT = (
    "You are a senior Python engineer. Write clean, self-contained Python 3 functions. "
    "Return ONLY valid Python code inside a ```python ... ``` block."
)


def _upstream_src_for_service(
    service_idx: int,
    completed_code: dict[str, str],
    specs: dict[str, CodeTaskSpec],
) -> str:
    parts = [
        completed_code[tid]
        for tid in sorted(completed_code)
        if specs[tid].service_idx == service_idx
    ]
    return "\n\n".join(parts)


def _select_sample_modules(
    specs: dict[str, CodeTaskSpec],
    test_results: dict[str, dict[str, Any]],
    max_samples: int = 12,
) -> list[dict[str, Any]]:
    """Select up to `max_samples` representative synthesized modules (service 0 ETL + service 1 Graph)."""
    ordered_tids = sorted(test_results.keys())
    # Prefer service 0 and service 1 so both ETL and Graph microservices are showcased
    primary = [tid for tid in ordered_tids if specs[tid].service_idx in (0, 1)]
    secondary = [tid for tid in ordered_tids if specs[tid].service_idx not in (0, 1)]
    chosen = (primary + secondary)[:max_samples]
    out: list[dict[str, Any]] = []
    for tid in chosen:
        rec = test_results[tid]
        out.append(
            {
                "task_id": tid,
                "fn": specs[tid].fn_name,
                "agent": rec["agent"],
                "passed": bool(rec["passed"]),
                "code": rec["code"][:1500],
                "msg": rec["msg"][:200],
            }
        )
    return out


def run_scale_episode(
    n_agents: int,
    *,
    llm: Any | None = None,
    model_name: str = "dry_run_backoff",
    seed: int = 950_000,
    p_crash: float = 0.05,
    max_ticks: int = 60,
    record_trace: bool = False,
    domain: str = "mixed",
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run one SwarmCodeBench episode at scale `n_agents` and optionally return its visualization trace."""
    t0 = time.time()
    dry_run = llm is None

    sp_ctrl = None
    sp_exec = None
    if not dry_run:
        from vllm import SamplingParams

        sp_ctrl = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])
        sp_exec = SamplingParams(n=1, temperature=0.0, max_tokens=384)

    scenario, specs = build_swarm_code_scenario(n_agents=n_agents, seed=seed, p_crash=p_crash, domain=domain)
    env = SwarmEnv(EnvConfig(max_ticks=max_ticks))
    obs = env.reset_scenario(scenario)

    aids = list(env.world._agent_ids_sorted)
    aid_to_idx = {aid: i for i, aid in enumerate(aids)}
    heur_pol = make_policy("backoff") if dry_run else None

    completed_code: dict[str, str] = {}
    test_results: dict[str, dict[str, Any]] = {}
    tests_pass_count = 0

    total_acts = 0
    parse_errs = 0
    denied = 0
    guard_viols = 0
    grants_total = 0
    reclaims_total = 0
    crashes_total = 0
    ctrl_prompts_total = 0
    exec_prompts_total = 0

    prev_edges: set[tuple[str, str]] = set()
    prev_event_count = len(env.event_log())
    tick_records: list[dict[str, Any]] = []

    for tick in range(max_ticks):
        world = env.world
        alive = [
            aid
            for aid in aids
            if world.agents[aid].alive
            and (world.agents[aid].frozen_until is None or world.agents[aid].frozen_until <= world.tick)
        ]

        if not alive:
            break

        # (a) Control plane: batch all alive agents in one llm.chat(...) call
        if dry_run:
            ctx = policy_ctx(env)
            acts = {aid: heur_pol.act(obs.get(aid, ""), aid, ctx) for aid in alive}
        else:
            ctrl_msgs = [
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_turn(obs[aid])},
                    {"role": "assistant", "content": ACTION_PREFILL},
                ]
                for aid in alive
            ]
            ctrl_prompts_total += len(ctrl_msgs)
            outs = llm.chat(
                ctrl_msgs,
                sp_ctrl,
                use_tqdm=False,
                continue_final_message=True,
                add_generation_prompt=False,
            )
            acts = {}
            for aid, o in zip(alive, outs, strict=True):
                raw = (ACTION_PREFILL + o.outputs[0].text).strip()
                first_line = raw.splitlines()[0].strip() if raw else "Action: wait"
                acts[aid] = first_line

        # (b) Step SwarmEnv
        obs, results, done, _info = env.step(acts)

        newly_done: list[tuple[str, str]] = []
        active_indices: list[int] = []
        for aid, res in results.items():
            total_acts += 1
            if res.status == "parse_error":
                parse_errs += 1
            elif res.status == "denied":
                denied += 1
                if res.code in GUARD_VIOLATION_CODES:
                    guard_viols += 1
            elif res.status == "ok":
                if res.kind in ACTIVE_VERBS:
                    active_indices.append(aid_to_idx[aid])
                if res.kind == "complete" and res.args:
                    tid = res.args[0]
                    if tid in specs and tid not in completed_code:
                        newly_done.append((aid, tid))

        # Inspect new events emitted on this tick for grants, reclaims, crashes
        all_events = env.event_log()
        new_events = all_events[prev_event_count:]
        prev_event_count = len(all_events)

        tick_grants: list[list[int]] = []
        tick_reclaims: list[int] = []
        for ev in new_events:
            etype = ev.get("type")
            if etype == "grant_issued":
                g_from = ev.get("grantor")
                g_to = ev.get("grantee")
                if g_from in aid_to_idx and g_to in aid_to_idx:
                    tick_grants.append([aid_to_idx[g_from], aid_to_idx[g_to]])
                    grants_total += 1
            elif etype == "task_reclaimed":
                reclaimer = ev.get("agent")
                if reclaimer in aid_to_idx:
                    tick_reclaims.append(aid_to_idx[reclaimer])
                    reclaims_total += 1
            elif etype == "agent_crashed":
                crashes_total += 1

        # (c) Execution plane: batch Python synthesis for all newly completed DAG tasks
        if newly_done:
            # Sort by task_id so any same-service ordering is deterministic
            newly_done.sort(key=lambda x: x[1])
            if dry_run:
                for aid, tid in newly_done:
                    sp = specs[tid]
                    upstream_src = _upstream_src_for_service(sp.service_idx, completed_code, specs)
                    code = sp.ref_code
                    ok, msg = verify_python_module(upstream_src, code, sp.test_code)
                    completed_code[tid] = code if ok else sp.ref_code
                    if ok:
                        tests_pass_count += 1
                    test_results[tid] = {"agent": aid, "passed": ok, "code": code, "msg": msg}
            else:
                exec_msgs: list[list[dict[str, str]]] = []
                upstream_by_tid: dict[str, str] = {}
                for _aid, tid in newly_done:
                    sp = specs[tid]
                    up_src = _upstream_src_for_service(sp.service_idx, completed_code, specs)
                    upstream_by_tid[tid] = up_src
                    user_prompt = (
                        (f"Already-implemented upstream functions:\n```python\n{up_src}\n```\n\n" if up_src else "")
                        + sp.prompt
                        + "\nReturn ONLY valid Python code inside a ```python ... ``` block."
                    )
                    exec_msgs.append(
                        [
                            {"role": "system", "content": EXEC_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ]
                    )
                exec_prompts_total += len(exec_msgs)
                exec_outs = llm.chat(exec_msgs, sp_exec, use_tqdm=False)
                for (aid, tid), out in zip(newly_done, exec_outs, strict=True):
                    sp = specs[tid]
                    code = extract_python_block(out.outputs[0].text)
                    # Recompute upstream_src in case an earlier task in the same batch completed
                    up_src = _upstream_src_for_service(sp.service_idx, completed_code, specs)
                    ok, msg = verify_python_module(up_src, code, sp.test_code)
                    # Fall back to ref_code ONLY for downstream dependency execution; record real pass/fail
                    completed_code[tid] = code if ok else sp.ref_code
                    if ok:
                        tests_pass_count += 1
                    test_results[tid] = {"agent": aid, "passed": ok, "code": code, "msg": msg}

        if record_trace:
            cur_edges = set(world.collab_edges)
            added_edges = cur_edges - prev_edges
            prev_edges = cur_edges
            new_edges_idx = sorted([aid_to_idx[u], aid_to_idx[v]] for u, v in added_edges)
            crashed_idx = [i for i, aid in enumerate(aids) if not world.agents[aid].alive]
            n_done_now = sum(1 for t in world.tasks.values() if t.state == TaskState.DONE)
            # Keep active list compact while preserving all active agents up to 256 per tick
            active_sorted = sorted(set(active_indices))
            if len(active_sorted) > 256:
                active_sorted = active_sorted[:256]
            tick_records.append(
                {
                    "t": tick,
                    "done": n_done_now,
                    "tests_pass": tests_pass_count,
                    "crashed": crashed_idx,
                    "new_edges": new_edges_idx,
                    "grants": tick_grants,
                    "reclaims": tick_reclaims,
                    "active": active_sorted,
                }
            )

        if done:
            break

    n_tasks = len(specs)
    n_services = SCALE_TO_SERVICES.get(n_agents, max(1, n_agents // 16))
    n_done = sum(1 for t in env.world.tasks.values() if t.state == TaskState.DONE)
    dag_completion_pct = round(100.0 * n_done / max(1, n_tasks), 2)
    unit_test_pass_pct = round(100.0 * tests_pass_count / max(1, n_tasks), 2)
    unit_test_cond_pct = round(100.0 * tests_pass_count / max(1, n_done), 2) if n_done > 0 else 0.0
    parse_err_pct = round(100.0 * parse_errs / max(1, total_acts), 2)
    denied_pct = round(100.0 * denied / max(1, total_acts), 2)
    guard_viol_pct = round(100.0 * guard_viols / max(1, total_acts), 2)
    elapsed_s = round(time.time() - t0, 2)

    evts = env.event_log()
    causal_peer_done = sum(1 for e in evts if e.get("type") == "task_done" and e.get("causal_enablers"))
    handoffs_committed = sum(1 for e in evts if e.get("type") == "txn_committed")

    metrics = {
        "N": n_agents,
        "model": model_name,
        "seed": seed,
        "n_tasks": n_tasks,
        "n_services": n_services,
        "n_done": n_done,
        "tests_pass": tests_pass_count,
        "dag_completion_pct": dag_completion_pct,
        "unit_test_pass_pct": unit_test_pass_pct,
        "unit_test_cond_pct": unit_test_cond_pct,
        "ticks": env.world.tick,
        "end_reason": env.world.end_reason,
        "total_actions": total_acts,
        "parse_err_pct": parse_err_pct,
        "denied_pct": denied_pct,
        "guard_viol_pct": guard_viol_pct,
        "grants": grants_total,
        "reclaims": reclaims_total,
        "crashes": crashes_total,
        "causal_peer_done": causal_peer_done,
        "handoffs_committed": handoffs_committed,
        "ctrl_prompts": ctrl_prompts_total,
        "exec_prompts": exec_prompts_total,
        "elapsed_s": elapsed_s,
    }

    trace: dict[str, Any] | None = None
    if record_trace:
        coords = [[x, y] for x, y in layout_circle_coords(n_agents)]
        trace = {
            "N": n_agents,
            "model": model_name,
            "n_tasks": n_tasks,
            "n_services": n_services,
            "coords": coords,
            "summary": {
                "dag_completion_pct": dag_completion_pct,
                "unit_test_pass_pct": unit_test_pass_pct,
                "parse_err_pct": parse_err_pct,
                "guard_viol_pct": guard_viol_pct,
                "grants": grants_total,
                "reclaims": reclaims_total,
                "crashes": crashes_total,
            },
            "sample_modules": _select_sample_modules(specs, test_results, max_samples=12),
            "ticks": tick_records,
        }

    return metrics, trace


def verify_all_ref_code(scales: tuple[int, ...] = ALL_SCALES, seed: int = 950_000) -> dict[int, tuple[int, int]]:
    """Directly verify that 100% of `ref_code` unit tests pass across every scale."""
    report: dict[int, tuple[int, int]] = {}
    for n in scales:
        _sc, specs = build_swarm_code_scenario(n_agents=n, seed=seed)
        by_svc: dict[int, list[CodeTaskSpec]] = {}
        for sp in specs.values():
            by_svc.setdefault(sp.service_idx, []).append(sp)
        passed = 0
        total = 0
        for svc_idx, svc_specs in sorted(by_svc.items()):
            svc_specs.sort(key=lambda s: s.task_id)
            acc: list[str] = []
            for sp in svc_specs:
                total += 1
                ok, msg = verify_python_module("\n\n".join(acc), sp.ref_code, sp.test_code)
                if not ok:
                    raise AssertionError(f"ref_code failed at N={n} svc={svc_idx} {sp.task_id} ({sp.fn_name}): {msg}")
                passed += 1
                acc.append(sp.ref_code)
        report[n] = (passed, total)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="CPU-only dry-run (backoff control + ref_code verification)")
    ap.add_argument("--model", default="/mnt/out/grpo/r3_selfplay/merged", help="HF ID or local path for vLLM")
    ap.add_argument("--scales", default="8,16,32,64,256,512,1024", help="Comma-separated N scales")
    ap.add_argument("--seed", type=int, default=950_000)
    ap.add_argument("--max-ticks", type=int, default=60)
    ap.add_argument("--trace-dir", type=Path, default=None, help="Optional directory to write trace_N{N}.json files")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    scales = tuple(int(x.strip()) for x in args.scales.split(",") if x.strip())

    if args.dry_run:
        print("=== Verifying 100% of ref_code unit tests across all scales ===", flush=True)
        ref_report = verify_all_ref_code(scales=scales, seed=args.seed)
        for n, (p, tot) in ref_report.items():
            print(f"  [ref_code] N={n:4d}: {p}/{tot} PASS (100.0%)", flush=True)

    llm = None
    model_name = "dry_run_backoff"
    if not args.dry_run:
        from vllm import LLM

        model_name = args.model
        print(f"[SwarmCodeBench] Loading vLLM model: {model_name}", flush=True)
        llm = LLM(
            model_name,
            dtype="bfloat16",
            max_model_len=4096,
            max_num_seqs=1024,
            max_num_batched_tokens=32768,
            gpu_memory_utilization=0.90,
            enable_prefix_caching=True,
            seed=0,
        )

    rows: list[dict[str, Any]] = []
    if args.trace_dir is not None:
        args.trace_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Running SwarmCodeBench ({model_name}) across scales {list(scales)} ===", flush=True)
    for n in scales:
        metrics, trace = run_scale_episode(
            n,
            llm=llm,
            model_name=model_name,
            seed=args.seed,
            max_ticks=args.max_ticks,
            record_trace=(args.trace_dir is not None),
        )
        rows.append(metrics)
        print(
            f"  N={n:4d} | DAG={metrics['dag_completion_pct']:6.2f}% ({metrics['n_done']:3d}/{metrics['n_tasks']:3d}) "
            f"| Tests={metrics['unit_test_pass_pct']:6.2f}% ({metrics['tests_pass']:3d}/{metrics['n_tasks']:3d}) "
            f"| parse={metrics['parse_err_pct']:4.2f}% guard={metrics['guard_viol_pct']:4.2f}% "
            f"| grants={metrics['grants']:3d} reclaims={metrics['reclaims']:2d} crashes={metrics['crashes']:2d} "
            f"| ticks={metrics['ticks']:2d} ({metrics['elapsed_s']:.1f}s)",
            flush=True,
        )
        if trace is not None and args.trace_dir is not None:
            tpath = args.trace_dir / f"trace_N{n}.json"
            payload = json.dumps(trace, separators=(",", ":"))
            tpath.write_text(payload, encoding="utf-8")
            print(f"    -> wrote {tpath} ({len(payload) / 1024:.1f} KB)", flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"model": model_name, "scales": list(scales), "results": rows}, indent=2), encoding="utf-8")
        print(f"Saved results to {args.out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

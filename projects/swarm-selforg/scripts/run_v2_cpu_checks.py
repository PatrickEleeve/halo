"""Run v2 round-3 CPU verification checks and write docs/v2-cpu-checks.md.

Usage:
    python scripts/run_v2_cpu_checks.py --out docs/v2-cpu-checks.md --n-states 300
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import Counter
from pathlib import Path

from swarm_selforg import EnvConfig, SwarmEnv, TaskGenConfig, generate
from swarm_selforg.core.rng import rng
from swarm_selforg.data.llm_offline import (
    collect_states,
    legal_actions,
    score_group,
    score_states,
)
from swarm_selforg.policies.heuristic import (
    CentralGreedyPolicy,
    make_policy,
    policy_ctx,
)
from swarm_selforg.reward.shaping import (
    ShapingCfg,
    local_subgraph_potential,
    pre_state,
    step_dphi,
    v2_local_reward,
)

# Unified horizon across all N and both Table 1 & Table 2 (covers critical path ~23 and max_ticks_auto ~60).
UNIFIED_HORIZON = 60

# Mapping from decision type -> target verb(s) expected to rank above group median (L5).
DECISION_TYPE_TARGET_VERBS: dict[str, tuple[str, ...]] = {
    "txn_pending": ("sign_txn",),
    "holder_crashed": ("reclaim",),
    "can_revoke": ("revoke",),
    "hoarding": ("release",),
    "ready_to_complete": ("complete",),
    "can_grant": ("grant",),
    "can_handoff": ("propose_handoff",),
    "offer_received": ("accept",),
    "idle_with_options": ("claim",),
    "contested": ("claim",),
    "routine_holding": ("work",),
}


def _load_qwen3_tokenizer():
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
        return tok, "Qwen/Qwen3-4B-Instruct-2507 (real tokenizer)"
    except (ImportError, OSError, ValueError):
        return None, "chars/3.5 fallback"


def _count_tokens(text: str, tok) -> float:
    if tok is not None:
        return float(len(tok.encode(text).ids))
    return len(text) / 3.5


def _eval_episode_v2(scenario, policy_name: str, env_cfg: EnvConfig, *, compute_v2: bool = True) -> dict:
    env = SwarmEnv(env_cfg)
    obs = env.reset_scenario(scenario)
    policy = make_policy(policy_name)
    cfg = ShapingCfg()
    phi0 = {aid: local_subgraph_potential(env.world, aid, cfg) for aid in env.world.agents} if compute_v2 else {}
    recs = {aid: [] for aid in env.world.agents}
    done = False
    while not done:
        ctx = policy_ctx(env)
        if compute_v2:
            pres = {aid: pre_state(env.world, aid) for aid in env.world.agents}
            pre_blob = env.world.snapshot()
        actions = {aid: policy.act(text, aid, ctx) for aid, text in obs.items()}
        obs, results, done, _info = env.step(actions)
        if compute_v2:
            for aid in env.world.agents:
                d = step_dphi(pre_blob, pres[aid]["subgraph"], env.world, aid, cfg)
                recs[aid].append({"pre": pres[aid], "result": results.get(aid), "step_dphi": d})
    events = env.event_log()
    v2_mean = None
    if compute_v2:
        v2_scores = []
        for aid in env.world.agents:
            phi1 = local_subgraph_potential(env.world, aid, cfg)
            r, _ = v2_local_reward(recs[aid], events, aid, phi0[aid], phi1, cfg, online=False)
            v2_scores.append(r)
        v2_mean = statistics.mean(v2_scores)
    score = env.score()
    return {
        "G": score.G,
        "C": score.C,
        "v2_mean": v2_mean,
        "ticks": env.world.tick,
        "grants": score.metrics.n_grants_issued,
        "collabs": score.metrics.n_collab_accepted,
        "txn_prop": score.metrics.n_txn_proposed,
        "txn_comm": score.metrics.n_txn_committed,
    }


def run_per_seed_exploit_check(horizon: int = UNIFIED_HORIZON) -> list[dict]:
    """Coop (backoff) vs idle vs spam per seed at N=8, 32, 256 using one unified horizon."""
    rows = []
    configs = [
        (8, "layered_random", (0, 1, 2)),
        (8, "scarce_cap", (0, 1, 2)),
        (32, "layered_random", (0, 1)),
        (32, "scarce_cap", (0, 1)),
        (256, "scarce_cap", (0, 1)),
    ]
    for n, fam, seeds in configs:
        for seed in seeds:
            scen = generate(TaskGenConfig(family=fam, n_agents=n, task_per_agent=2.0, p_crash=0.02), seed)
            compute_v2 = n <= 32
            res_map = {}
            for pol in ("backoff", "idle", "spam"):
                res_map[pol] = _eval_episode_v2(
                    scen,
                    pol,
                    EnvConfig(max_ticks=horizon, fanout_cap=2),
                    compute_v2=compute_v2,
                )
            rows.append({"n": n, "family": fam, "seed": seed, "res": res_map})
    return rows


def run_central_vs_decentralized_curve(tok, horizon: int = UNIFIED_HORIZON) -> list[dict]:
    """Central orchestrator (capacity-limited + managed memory) vs decentralized backoff across N=8..1024."""
    rows = []
    # Review r3: 2 seeds at N=32 (seeds 0,1 are the two WORST of 20 for backoff: 0.47/0.32 vs mean 0.65) was not
    # representative, so N<=32 uses 8 seeds (cheap) and the large N keep few seeds (variance is small there).
    seeds_by_n = {8: tuple(range(8)), 32: tuple(range(8)), 256: (0, 1, 2), 1024: (0, 1)}
    for n, seeds in seeds_by_n.items():
        entry: dict = {"n": n, "seeds": len(seeds)}
        # `central-unbounded` = same dispatcher with budget=view=N: separates "central policy quality" from the
        # arbitrary constant 12/tick budget that drives the central-vs-decentralized crossover.
        for pol in ("central-greedy", "central-unbounded", "backoff"):
            cs, gs, ms_list, tok_means, tok_maxes = [], [], [], [], []
            grants_sum = txn_p_sum = txn_c_sum = 0
            for seed in seeds:
                scen = generate(TaskGenConfig(family="scarce_cap", n_agents=n, task_per_agent=2.0, p_crash=0.02), seed=seed)
                env = SwarmEnv(EnvConfig(max_ticks=horizon, fanout_cap=2))
                obs = env.reset_scenario(scen)
                if pol == "central-unbounded":
                    policy = CentralGreedyPolicy(max_assignments_per_tick=n, view_limit=n)
                else:
                    policy = make_policy(pol)
                tok_lens = [_count_tokens(t, tok) for t in list(obs.values())[: min(32, n)]]
                t0 = time.perf_counter()
                done = False
                while not done:
                    ctx = policy_ctx(env)
                    actions = {aid: policy.act(text, aid, ctx) for aid, text in obs.items()}
                    obs, _res, done, _info = env.step(actions)
                    if obs and pol == "backoff" and env.world.tick % 10 == 0:
                        tok_lens.extend(_count_tokens(t, tok) for t in list(obs.values())[: min(32, n)])
                dt = time.perf_counter() - t0
                ticks = max(1, env.world.tick)
                score = env.score()
                cs.append(score.C)
                gs.append(score.G)
                ms_list.append(1000.0 * dt / ticks)
                tok_means.append(statistics.mean(tok_lens))
                tok_maxes.append(max(tok_lens))
                grants_sum += score.metrics.n_grants_issued
                txn_p_sum += score.metrics.n_txn_proposed
                txn_c_sum += score.metrics.n_txn_committed
            entry[pol] = {
                "G": statistics.mean(gs),
                "C": statistics.mean(cs),
                "C_sd": statistics.pstdev(cs),
                "C_min": min(cs),
                "C_max": max(cs),
                "ms_per_tick": statistics.mean(ms_list),
                "obs_tok_mean": statistics.mean(tok_means),
                "obs_tok_max": max(tok_maxes),
                "grants": grants_sum,
                "txn_prop": txn_p_sum,
                "txn_comm": txn_c_sum,
            }
        rows.append(entry)
    return rows


def _sample_candidates_per_verb(s: dict, max_per_verb: int = 2) -> list[str]:
    """Sample up to ``max_per_verb`` legal candidates per verb so no verb is truncated out."""
    all_legal = legal_actions(s)
    by_verb: dict[str, list[str]] = {}
    for text in all_legal:
        verb = text.removeprefix("Action:").strip().split()[0]
        by_verb.setdefault(verb, []).append(text)
    r = rng(s["seed"], f"per_verb:{s['tick']}:{s['agent']}")
    selected: list[str] = []
    for verb in sorted(by_verb):
        items = list(by_verb[verb])
        r.shuffle(items)
        selected.extend(items[:max_per_verb])
    return selected


def run_argmax_and_spread_check(n_states: int = 300) -> dict:
    """Stratified legal/surrogate candidates (up to 2 per verb) reporting both sole-top and L5 above-median coverage."""
    states = collect_states(
        n_states=n_states,
        n_agents=8,
        stratify=True,
        min_legal_spread=0.0,
        rule="v2_local",
        probe_k=5,
        per_type_per_episode=3,
        p_crash=0.05,
    )
    sole_top_verbs: Counter = Counter()
    tied_top_verbs: Counter = Counter()
    present_verbs: Counter = Counter()
    # L5: per decision-type above-median coverage when target verb is legal
    l5_total: Counter = Counter()
    l5_above_med: Counter = Counter()
    l5_at_or_above_med: Counter = Counter()
    l5_tied_wait: Counter = Counter()

    all_spreads: list[float] = []
    zero_var = 0
    tied_top = 0
    viol_abs = 0.0
    total_abs = 0.0
    surrogate_comps = {}

    for s in states:
        cands = _sample_candidates_per_verb(s, max_per_verb=2)
        surrogate_comps[s["id"]] = {"texts": cands, "finish": ["stop"] * len(cands), "n_tokens": [4] * len(cands)}
        if len(cands) < 2:
            zero_var += 1
            all_spreads.append(0.0)
            continue
        branches, rewards = score_group(s, cands, "v2_local", probe_k=5)
        verbs = [c.removeprefix("Action:").strip().split()[0] for c in cands]
        for v in set(verbs):
            present_verbs[v] += 1
        sp = max(rewards) - min(rewards)
        all_spreads.append(sp)
        if sp < 1e-6:
            zero_var += 1
        else:
            mx = max(rewards)
            med = statistics.median(rewards)
            top_verbs = {verbs[i] for i, r in enumerate(rewards) if abs(r - mx) <= 1e-9}
            if len(top_verbs) == 1:
                sole_top_verbs[next(iter(top_verbs))] += 1
            else:
                tied_top += 1
                for v in top_verbs:
                    tied_top_verbs[v] += 1
            # L5: check target verb(s) for this state's decision type
            dtype = s.get("type")
            targets = DECISION_TYPE_TARGET_VERBS.get(dtype or "", ())
            for tv in targets:
                tv_rewards = [r for v, r in zip(verbs, rewards) if v == tv]
                if tv_rewards:
                    key = f"{dtype} -> {tv}"
                    l5_total[key] += 1
                    best_tv = max(tv_rewards)
                    if best_tv > med + 1e-9:
                        l5_above_med[key] += 1
                    if best_tv >= med - 1e-9:
                        l5_at_or_above_med[key] += 1
                    # Lookahead masking: the fixed continuation policy often performs the verb one tick later, so
                    # "do it now" and "wait" can be exactly equal (e.g. hoarding->release). Not a reward defect.
                    wait_r = [r for v, r in zip(verbs, rewards) if v == "wait"]
                    if wait_r and abs(max(tv_rewards) - wait_r[0]) <= 1e-9:
                        l5_tied_wait[key] += 1
        for b in branches:
            vp = b.get("v2_parts")
            if vp:
                viol_abs += abs(vp["viol_pen"])
                total_abs += abs(vp["main_done"]) + abs(vp["dphi"]) + abs(vp["viol_pen"]) + abs(vp["other_pen"])

    kept_rows, stats = score_states(states, surrogate_comps, rule="v2_local", probe_k=5, n_alt=3, quantile_drop=0.12)
    sorted_sp = sorted(all_spreads)

    def pct(p: float) -> float:
        if not sorted_sp:
            return 0.0
        idx = min(len(sorted_sp) - 1, int(len(sorted_sp) * p))
        return sorted_sp[idx]

    return {
        "n_states": len(states),
        "non_zero_groups": len(states) - zero_var,
        "zero_var_rate": zero_var / max(1, len(states)),
        "tied_top_groups": tied_top,
        "tied_top_rate": tied_top / max(1, len(states) - zero_var),
        "sole_top_verbs": sole_top_verbs,
        "tied_top_verbs": tied_top_verbs,
        "present_verbs": present_verbs,
        "l5_total": l5_total,
        "l5_above_med": l5_above_med,
        "l5_at_or_above_med": l5_at_or_above_med,
        "l5_tied_wait": l5_tied_wait,
        "spread_min": pct(0.0),
        "spread_p10": pct(0.10),
        "spread_p25": pct(0.25),
        "spread_median": pct(0.50),
        "spread_mean": statistics.mean(all_spreads) if all_spreads else 0.0,
        "spread_p90": pct(0.90),
        "spread_max": pct(1.0),
        "viol_share": (viol_abs / total_abs) if total_abs > 0 else 0.0,
        "kept_after_q12": len(kept_rows),
        "quantile_cutoff": stats.get("quantile_cutoff"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("docs/v2-cpu-checks.md"))
    ap.add_argument("--n-states", type=int, default=300)
    ap.add_argument("--horizon", type=int, default=UNIFIED_HORIZON)
    args = ap.parse_args(argv)

    tok, tok_label = _load_qwen3_tokenizer()
    per_seed = run_per_seed_exploit_check(args.horizon)
    curve = run_central_vs_decentralized_curve(tok, args.horizon)
    argmax_info = run_argmax_and_spread_check(args.n_states)

    lines = [
        "# v2 Round-3 CPU Verification Checks",
        "",
        "Generated by:",
        "```bash",
        f"python scripts/run_v2_cpu_checks.py --out {args.out} --n-states {args.n_states} --horizon {args.horizon}",
        "```",
        f"Unified horizon across all N and all tables: **{args.horizon} ticks** (covers critical path ~23 and `max_ticks_auto`).  ",
        f"Tokenizer used for observation size: **{tok_label}**.",
        "",
        f"## 1. Per-Seed Exploit-Bot Check (`backoff` vs `idle` vs `spam`, N=8 / 32 / 256, horizon={args.horizon})",
        "",
        "| N | Family | Seed | `backoff` C / G / v2 | `idle` C / G / v2 | `spam` C / G / v2 | `backoff > spam`? |",
        "|---:|---|---:|---|---|---|---|",
    ]
    tot_prop = tot_comm = 0
    for row in per_seed:
        b, idl, sp = row["res"]["backoff"], row["res"]["idle"], row["res"]["spam"]
        tot_prop += b["txn_prop"]
        tot_comm += b["txn_comm"]
        b_v2 = f"{b['v2_mean']:.4f}" if b["v2_mean"] is not None else "n/a"
        i_v2 = f"{idl['v2_mean']:.4f}" if idl["v2_mean"] is not None else "n/a"
        s_v2 = f"{sp['v2_mean']:.4f}" if sp["v2_mean"] is not None else "n/a"
        beats = b["C"] > sp["C"] and b["G"] > sp["G"] and (b["v2_mean"] is None or b["v2_mean"] > sp["v2_mean"])
        lines.append(
            f"| {row['n']} | `{row['family']}` | {row['seed']} | "
            f"{b['C']:.3f} / {b['G']:.3f} / {b_v2} | "
            f"{idl['C']:.3f} / {idl['G']:.3f} / {i_v2} | "
            f"{sp['C']:.3f} / {sp['G']:.3f} / {s_v2} | "
            f"{'PASS' if beats else 'FAIL'} |"
        )

    txn_rate = (tot_comm / tot_prop) if tot_prop > 0 else 0.0
    lines += [
        "",
        f"- **Countersigned handoff completion rate (`backoff` across seeds)**: {tot_comm}/{tot_prop} ({txn_rate:.1%}).",
        "",
        f"## 2. Central Orchestrator (Capacity-Limited) vs Decentralized `backoff` Curve (8 -> 1024, horizon={args.horizon})",
        "",
        "> The central-vs-decentralized crossover is set by the *assumed* dispatcher budget (12 assignments/tick, view 48), not by the env:",
        "> `central-unbounded` (same policy, budget=view=N) stays >0.9 at every N. Report the budget with any claim built on this curve.",
        "",
        "| N | Seeds | `central-greedy` (12/tick, view 48) C / G | `central-unbounded` (budget=view=N) C / G | `backoff` C / G | `backoff` C sd (min-max) | `backoff` ms/tick | Obs tokens (mean / max) | `backoff` Grants | `backoff` Txn Comm/Prop |",
        "|---:|---:|---|---|---|---|---:|---|---:|---|",
    ]
    for r in curve:
        c, b, cu = r["central-greedy"], r["backoff"], r["central-unbounded"]
        lines.append(
            f"| {r['n']} | {r['seeds']} | {c['C']:.3f} / {c['G']:.3f} | {cu['C']:.3f} / {cu['G']:.3f} | "
            f"{b['C']:.3f} / {b['G']:.3f} | {b['C_sd']:.3f} ({b['C_min']:.2f}-{b['C_max']:.2f}) | "
            f"{b['ms_per_tick']:.1f} | {b['obs_tok_mean']:.1f} / {b['obs_tok_max']:.1f} | "
            f"{b['grants']} | {b['txn_comm']}/{b['txn_prop']} |"
        )

    cutoff_str = f"`{argmax_info['quantile_cutoff']:.5f}`" if argmax_info["quantile_cutoff"] is not None else "n/a"
    lines += [
        "",
        f"## 3. Per-Verb `argmax` Coverage (No Verb Tie-Break, Outcome-Based Potential Only, n={argmax_info['n_states']})",
        "",
        "> Note: Uses stratified legal/scripted surrogate candidates (up to 2 legal candidates per verb, no LLM) on CPU.",
        "",
        f"- States evaluated: **{argmax_info['n_states']}** (non-zero-var: **{argmax_info['non_zero_groups']}**, zero-var rate: **{argmax_info['zero_var_rate']:.1%}**)",
        f"- Cross-verb tied-top groups: **{argmax_info['tied_top_groups']}** ({argmax_info['tied_top_rate']:.1%})",
        f"- Groups kept after `quantile_drop=0.12`: **{argmax_info['kept_after_q12']}** (cutoff: {cutoff_str})",
        (
            f"- Within-group spread (`max - min`): min={argmax_info['spread_min']:.4f}, p10={argmax_info['spread_p10']:.4f}, "
            f"p25={argmax_info['spread_p25']:.4f}, median={argmax_info['spread_median']:.4f}, mean={argmax_info['spread_mean']:.4f}, "
            f"p90={argmax_info['spread_p90']:.4f}, max={argmax_info['spread_max']:.4f}"
        ),
        f"- Guard-violation term share in reward magnitude: **{argmax_info['viol_share']:.2%}**",
        "",
        "### 3a. Full Sole-Top Table",
        "",
        "| Verb | Present in groups | Sole-top count | Sole-top share | Tied-top count |",
        "|---|---:|---:|---:|---:|",
    ]
    denom = max(1, argmax_info["non_zero_groups"])
    all_verbs = sorted(
        argmax_info["present_verbs"],
        key=lambda v: (-argmax_info["sole_top_verbs"][v], -argmax_info["present_verbs"][v], v),
    )
    for verb in all_verbs:
        cnt = argmax_info["sole_top_verbs"][verb]
        lines.append(
            f"| `{verb}` | {argmax_info['present_verbs'][verb]} | {cnt} | {cnt / denom:.1%} | {argmax_info['tied_top_verbs'][verb]} |"
        )

    lines += [
        "",
        "### 3b. Decision-Type Above-Median Coverage (L5 Proposed Metric)",
        "",
        "| Decision Type -> Target Verb | Applicable groups | Strictly > median | >= median | == `wait` (lookahead-masked) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in sorted(argmax_info["l5_total"]):
        tot = argmax_info["l5_total"][key]
        gt = argmax_info["l5_above_med"][key]
        ge = argmax_info["l5_at_or_above_med"][key]
        tw = argmax_info["l5_tied_wait"][key]
        lines.append(f"| `{key}` | {tot} | {gt}/{tot} ({gt / tot:.1%}) | {ge}/{tot} ({ge / tot:.1%}) | {tw}/{tot} ({tw / tot:.1%}) |")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

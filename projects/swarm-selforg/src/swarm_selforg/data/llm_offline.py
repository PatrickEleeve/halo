"""LLM-sampled candidates for Offline GRPO (v2 primitives + local-subgraph rewards)."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import statistics
from collections import Counter
from pathlib import Path

from swarm_selforg.core.rng import rng
from swarm_selforg.core.rules import validate_action
from swarm_selforg.core.types import EnvConfig
from swarm_selforg.data.decision_types import (
    DEFAULT_TYPE_WEIGHTS,
    PRIMARY_ORDER,
    decision_tags,
    primary_type,
)
from swarm_selforg.env import SwarmEnv
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.families import TRAIN_FAMILIES
from swarm_selforg.gen.generator import generate
from swarm_selforg.policies.heuristic import (
    DEFAULT_TEAMMATE_MIX,
    make_policy,
    mix_policy_names,
    policy_ctx,
)
from swarm_selforg.reward.shaping import ShapingCfg, unmet_demand
from swarm_selforg.runner.branch import branch_rollouts
from swarm_selforg.text.grammar import ParseError, format_action, parse_action
from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

ENV_CFG = {"max_ticks": 30, "lease_ttl": 4, "max_claims": 2}
DEFAULT_SEED_START = 100_000

REWARD_RULES = ("end", "dphi", "dphi_local", "v2_local")
DEFAULT_RULE = "v2_local"
DEFAULT_PROBE_K = 5


def make_prompt(obs: str) -> list[dict]:
    """Canonical chat prompt: assistant reply must be ``Action: <verb> <args>``."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_turn(obs)}]


def canonical_completion(text: str) -> str:
    """``Action:<ws>x`` -> ``Action: x``; text without an ``Action:`` line is left alone."""
    text = text.strip()
    m = re.match(r"^Action:\s*(.*)$", text, re.DOTALL)
    return "Action: " + m.group(1) if m else text


def _make_policies_fn(s: dict, continuation: str = "backoff"):
    def make_policies():
        pols = {aid: make_policy(n) for aid, n in s["mix"].items()}
        pols[s["agent"]] = make_policy(continuation)
        return pols

    return make_policies


def _env_at(s: dict) -> SwarmEnv:
    env = SwarmEnv(EnvConfig(**ENV_CFG))
    env.restore(s["snapshot"])
    return env


def legal_actions(s: dict) -> list[str]:
    """Legal v2 actions of the focal agent at the branch state (verified against validate_action)."""
    env = _env_at(s)
    ctx = policy_ctx(env)
    world = env.world
    focal = s["agent"]
    agent = world.agents[focal]
    inc = agent.inc
    my_caps = ctx["caps_by_agent"][focal]

    raw_cands: list[str] = [format_action("wait")]

    # Task verbs on held tasks
    held = ctx["held_by_agent"].get(focal, [])
    for t in held:
        if t.progress >= t.duration:
            raw_cands.append(format_action("complete", t.id))
        else:
            raw_cands.append(format_action("work", t.id))
        raw_cands.append(format_action("release", t.id))

    # Claim & reclaim
    if len(held) < world.cfg.max_claims:
        for t in ctx["ready_tasks"]:
            if t.skill in my_caps:
                raw_cands.append(format_action("claim", t.id))
        for t in ctx["reclaimable_tasks"]:
            if t.holder != focal and t.skill in my_caps:
                raw_cands.append(format_action("reclaim", t.id))

    # Collab offers / accept / disconnect
    for peer in world.pending_offers_to(focal):
        raw_cands.append(format_action("accept", peer))
    collab = sorted(world.collab_neighbors(focal))
    for peer in collab:
        raw_cands.append(format_action("disconnect", peer))
    peers = world.local_visible_peers(focal)
    for peer in peers:
        if peer not in collab:
            raw_cands.append(format_action("offer", peer))

    # Delegation grant / revoke
    for cap in sorted(my_caps):
        dk = world.delegable_depth(focal, cap)
        if dk >= 1:
            for peer in peers[:4]:
                raw_cands.append(format_action("grant", peer, cap, 1 if dk >= 2 else 0))
    for g in world.active_outgoing_grants(focal):
        raw_cands.append(format_action("revoke", g.grantee, g.cap))

    # Countersigned txns (two-party handoff)
    if world.cfg.enable_txn:
        for tx_id in sorted(world.txns, key=lambda x: int(x[2:])):
            tx = world.txns[tx_id]
            if tx.target == focal and tx.expires_tick > world.tick:
                raw_cands.append(format_action("sign_txn", tx.id))
                raw_cands.append(format_action("drop_txn", tx.id))
            elif tx.proposer == focal and tx.expires_tick > world.tick:
                raw_cands.append(format_action("drop_txn", tx.id))
        for t in held[:2]:
            for peer in peers[:3]:
                raw_cands.append(format_action("propose_handoff", peer, t.id))

    # Filter strictly through core guards so every returned action is genuinely legal
    legal: list[str] = []
    seen: set[str] = set()
    for text in raw_cands:
        if text in seen:
            continue
        seen.add(text)
        try:
            act = parse_action(text, agent=focal, inc=inc)
        except ParseError:
            continue
        if validate_action(world, act) is None:
            legal.append(text)
    return legal


def scripted_actions(s: dict) -> dict[str, str]:
    env = _env_at(s)
    obs, ctx = env.observe(), policy_ctx(env)
    return {
        n: make_policy(n).act(obs[s["agent"]], s["agent"], ctx) or format_action("wait")
        for n in ("greedy", "backoff")
    }


def _is_useful_grant_alt(world, peer: str, cap: str, demand: dict[str, int]) -> bool:
    """Check §3.3 usefulness criteria before injecting a ``grant`` into ``alternates``:
    1. Peer does not currently hold ``cap`` (neither base skill nor effective cap);
    2. ``cap`` has positive unmet demand;
    3. Peer has free claim capacity OR holds a matching-skill task while lacking ``cap``.
    """
    agent = world.agents.get(peer)
    if agent is None or not world.is_agent_active(peer):
        return False
    if cap in agent.skills or world.has_cap(peer, cap):
        return False
    if demand.get(cap, 0) <= 0:
        return False
    if world.holder_count(peer) < world.cfg.max_claims:
        return True
    return any(
        t.holder == peer and t.skill == cap and t.state.value in ("claimed", "running")
        for t in world.tasks.values()
    )


def _allow_alt(text: str, world, demand: dict[str, int]) -> bool:
    parts = text.removeprefix("Action:").strip().split()
    if not parts:
        return False
    verb = parts[0]
    # §3.4: never inject disconnect as an alternate
    if verb == "disconnect":
        return False
    # §3.3: only inject grant alternates that pass usefulness check
    if verb == "grant":
        if len(parts) < 3:
            return False
        return _is_useful_grant_alt(world, parts[1], parts[2], demand)
    return True


def alternates(s: dict, taken: set[str], n_alt: int) -> list[tuple[str, str]]:
    """Up to ``n_alt`` tiered legal actions not already among ``taken``:
    Tier 1: strong heuristic (greedy / backoff);
    Tier 2: suboptimal legal action (seeded shuffle);
    Tier 3: wait or different legal target.

    Filters out ``disconnect`` (§3.4) and useless ``grant`` actions (§3.3) from ALL sources
    while leaving ``legal_actions(s)`` intact for model sampling.
    """
    if n_alt <= 0:
        return []
    env = _env_at(s)
    world = env.world
    demand = unmet_demand(world)
    scripted = scripted_actions(s)
    legal = [a for a in legal_actions(s) if _allow_alt(a, world, demand)]
    legal_set = set(legal)
    pool: list[tuple[str, str]] = []
    for name in ("greedy", "backoff"):
        act = canonical_completion(scripted[name])
        if act in legal_set and _allow_alt(act, world, demand):
            pool.append((name, act))

    non_wait = [a for a in legal if a not in {p[1] for p in pool} and a != "Action: wait"]
    rng(s["seed"], f"alt:{s['tick']}:{s['agent']}").shuffle(non_wait)
    if non_wait:
        pool.append(("legal", non_wait[0]))
    if "Action: wait" in legal_set and "Action: wait" not in {p[1] for p in pool}:
        pool.append(("wait_alt", "Action: wait"))
    for a in non_wait[1:]:
        pool.append(("legal", a))

    out: list[tuple[str, str]] = []
    seen = set(taken)
    for src, text in pool:
        text = canonical_completion(text)
        if text not in seen:
            seen.add(text)
            out.append((src, text))
        if len(out) == n_alt:
            break
    return out


def group_rewards(rule: str, branches: list[dict]) -> list[float]:
    """Difference-style / v2-local rewards of one group."""
    if rule == "end":
        gs = [b["G"] for b in branches]
        mg = sum(gs) / len(gs)
        return [g - mg + b["local"] for g, b in zip(gs, branches)]
    if rule == "v2_local":
        return [b["v2_r"] for b in branches]
    ds = [b["dphi"] for b in branches]
    md = sum(ds) / len(ds)
    if rule == "dphi":
        return [d - md for d in ds]
    if rule == "dphi_local":
        return [d - md + b["S_k"] for d, b in zip(ds, branches)]
    raise ValueError(f"unknown reward rule {rule!r}; choose from {REWARD_RULES}")


def score_group(s: dict, texts: list[str], rule: str, probe_k: int, shaping: ShapingCfg | None = None):
    if rule == "v2_local":
        branches = branch_rollouts(
            s["snapshot"],
            s["agent"],
            texts,
            _make_policies_fn(s),
            probe_k=probe_k,
            shaping=shaping,
            adaptive_lookahead=True,
            early_stop=True,
        )
    else:
        branches = branch_rollouts(
            s["snapshot"],
            s["agent"],
            texts,
            _make_policies_fn(s),
            probe_k=None if rule == "end" else probe_k,
            shaping=shaping,
        )
    return branches, group_rewards(rule, branches)


def _spread(xs: list[float]) -> float:
    return max(xs) - min(xs) if xs else 0.0


def collect_states(
    *,
    n_states: int,
    families: tuple[str, ...] = TRAIN_FAMILIES,
    seed_start: int = DEFAULT_SEED_START,
    n_agents: int = 8,
    per_episode: int = 10,
    idle_keep: float = 0.1,
    mix: dict | None = None,
    stratify: bool = False,
    type_weights: dict | None = None,
    min_legal_spread: float = 0.0,
    rule: str = DEFAULT_RULE,
    probe_k: int = DEFAULT_PROBE_K,
    per_type_per_episode: int = 2,
    max_episodes: int | None = None,
    p_crash: float = 0.03,
) -> list[dict]:
    """Collect informative branch points from heuristic-mix episodes."""
    mix = mix or DEFAULT_TEAMMATE_MIX
    weights = {t: type_weights.get(t, 0.0) for t in PRIMARY_ORDER} if type_weights else dict(DEFAULT_TYPE_WEIGHTS)
    wsum = sum(weights.values())
    quota = {t: max(1, round(w / wsum * n_states)) for t, w in weights.items() if w > 0}
    counts: Counter = Counter()
    max_episodes = max_episodes or 2 * math.ceil(n_states / 10) + 40
    states: list[dict] = []
    episode = 0
    while len(states) < n_states:
        family = families[episode % len(families)]
        seed = seed_start + episode
        relaxed = episode >= max_episodes
        episode += 1
        scenario = generate(TaskGenConfig(family=family, n_agents=n_agents, p_crash=p_crash), seed)
        env = SwarmEnv(EnvConfig(**ENV_CFG))
        obs = env.reset_scenario(scenario)
        names = mix_policy_names(scenario.agents, mix, seed)
        policies = {aid: make_policy(n) for aid, n in names.items()}
        pick = rng(seed, "llm_offline_pick")
        found: list[dict] = []
        done = False
        while not done:
            ctx = policy_ctx(env)
            snapshot = None
            for aid in sorted(env.world.agents):
                agent = env.world.agents[aid]
                if not agent.alive or (agent.frozen_until is not None and agent.frozen_until > env.world.tick):
                    continue
                if not stratify and not (_interesting(ctx, aid) or pick.random() < idle_keep):
                    continue
                if snapshot is None:
                    snapshot = env.snapshot()
                tags = decision_tags(env.world, aid) if stratify else []
                found.append(
                    {
                        "family": family,
                        "seed": seed,
                        "tick": env.world.tick,
                        "agent": aid,
                        "obs": obs[aid],
                        "snapshot": snapshot,
                        "mix": names,
                        "tags": tags,
                        "type": primary_type(tags) if stratify else None,
                    }
                )
            actions = {aid: policies[aid].act(text, aid, ctx) for aid, text in obs.items()}
            obs, _results, done, _info = env.step(actions)
        pick.shuffle(found)
        if not stratify:
            states.extend(found[:per_episode])
            continue
        per_type: Counter = Counter()
        for cand in found:
            t = cand["type"]
            if len(states) >= n_states or per_type[t] >= per_type_per_episode:
                continue
            if not relaxed and (t not in quota or counts[t] >= quota[t]):
                continue
            if t != "nothing_to_do" and min_legal_spread > 0:
                legal = legal_actions(cand)
                _b, rs = score_group(cand, legal, rule, probe_k)
                cand["legal_spread"] = _spread(rs)
                if cand["legal_spread"] < min_legal_spread:
                    continue
            per_type[t] += 1
            counts[t] += 1
            states.append(cand)
    states = states[:n_states]
    for i, st in enumerate(states):
        st["id"] = i
    return states


def write_states(states: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "states.pkl", "wb") as fh:
        pickle.dump(states, fh, protocol=4)
    with open(out_dir / "prompts.jsonl", "w", encoding="utf-8") as fh:
        for st in states:
            row = {"id": st["id"], "messages": make_prompt(st["obs"]), "prefill": ACTION_PREFILL}
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")


def _interesting(ctx: dict, agent_id: str) -> bool:
    world = ctx["world"]
    caps = ctx["caps_by_agent"][agent_id]
    if ctx["held_by_agent"].get(agent_id):
        return True
    if world.pending_offers_to(agent_id):
        return True
    if world.cfg.enable_txn and any(tx.target == agent_id for tx in world.txns.values()):
        return True
    return any(t.skill in caps for t in ctx["ready_tasks"])


def _parse_ok(text: str) -> bool:
    try:
        parse_action(text, agent="A00", inc=0)
        return True
    except ParseError:
        return False


def _pstdev(xs: list[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def score_states(
    states: list[dict],
    completions: dict[int, dict],
    *,
    min_spread: float = 1e-6,
    quantile_drop: float = 0.0,
    sampler_meta: dict | None = None,
    rule: str = DEFAULT_RULE,
    probe_k: int = DEFAULT_PROBE_K,
    n_alt: int = 0,
    drop_invalid: bool = True,
    shaping: ShapingCfg | None = None,
) -> tuple[list[dict], dict]:
    scored_rows: list[tuple[float, dict]] = []
    group_stats = []
    n_cands = n_parse_fail = n_denied = n_len_cut = n_unique_sum = n_alt_total = n_branched = 0
    first_codes: Counter = Counter()
    viol_abs_sum = 0.0
    total_abs_sum = 0.0
    tokens = 0
    for s in states:
        comp = completions.get(s["id"])
        if not comp or not comp["texts"]:
            continue
        raw = [canonical_completion(t) for t in comp["texts"]]
        n_cands += len(raw)
        n_parse_fail += sum(not _parse_ok(t) for t in raw)
        n_len_cut += sum(f == "length" for f in comp.get("finish", []))
        tokens += sum(comp.get("n_tokens", []))
        texts = [t for t in raw if _parse_ok(t)] if drop_invalid else raw
        alts = alternates(s, set(texts), n_alt)
        cands = texts + [t for _src, t in alts]
        srcs = ["llm"] * len(texts) + [src for src, _t in alts]
        if len(cands) < 2:
            continue
        branches, rewards = score_group(s, cands, rule, probe_k, shaping)
        gs = [b["G"] for b in branches]
        n_alt_total += len(alts)
        n_branched += len(cands)
        n_denied += sum(b["first_status"] not in (None, "ok", "pending") for b in branches)
        n_unique_sum += len(set(cands))
        for b in branches:
            first_codes[f"{b['first_status']}:{b['first_code']}"] += 1
            vp = b.get("v2_parts")
            if vp:
                viol_abs_sum += abs(vp["viol_pen"])
                total_abs_sum += abs(vp["main_done"]) + abs(vp["dphi"]) + abs(vp["viol_pen"]) + abs(vp["other_pen"])
        spread = _spread(rewards)
        llm_rewards = [r for r, src in zip(rewards, srcs) if src == "llm"]
        group_stats.append(
            {
                "id": s["id"],
                "type": s.get("type"),
                "mean_r": sum(rewards) / len(rewards),
                "std_r": _pstdev(rewards),
                "spread_r": spread,
                "llm_spread_r": _spread(llm_rewards),
                "mean_g": sum(gs) / len(gs),
                "unique": len(set(cands)),
                "zero_var": spread < min_spread,
                "r_llm": statistics.mean(llm_rewards) if llm_rewards else None,
                "r_alt": statistics.mean(r for r, src in zip(rewards, srcs) if src != "llm") if alts else None,
            }
        )
        if spread < min_spread or not all(math.isfinite(r) for r in rewards):
            continue
        scored_rows.append(
            (
                spread,
                {
                    "prompt": make_prompt(s["obs"]),
                    "completions": [[{"role": "assistant", "content": t}] for t in cands],
                    "rewards": rewards,
                    "meta": {
                        "id": s["id"],
                        "N": len(s["mix"]),
                        "family": s["family"],
                        "seed": s["seed"],
                        "tick": s["tick"],
                        "agent": s["agent"],
                        "type": s.get("type"),
                        "cont": "mix+backoff",
                        "rule": rule,
                        "probe_k": probe_k,
                        "src": srcs,
                        "G": gs,
                        "first_code": [b["first_code"] for b in branches],
                        **(sampler_meta or {}),
                    },
                },
            )
        )

    # Quantile-based low-spread filtering (drop bottom quantile_drop of non-zero-var groups)
    quantile_cutoff = None
    if quantile_drop > 0.0 and scored_rows:
        spreads_sorted = sorted(sp for sp, _r in scored_rows)
        cut_idx = min(len(spreads_sorted) - 1, int(len(spreads_sorted) * quantile_drop))
        quantile_cutoff = spreads_sorted[cut_idx]
        rows = [r for sp, r in scored_rows if sp >= quantile_cutoff]
    else:
        rows = [r for _sp, r in scored_rows]

    n = len(group_stats)

    def mean_of(key):
        xs = [g[key] for g in group_stats if g[key] is not None]
        return statistics.mean(xs) if xs else None

    by_type: dict = {}
    for t in sorted({g["type"] for g in group_stats if g["type"]}):
        gt = [g for g in group_stats if g["type"] == t]
        by_type[t] = {"groups": len(gt), "zero_var": round(sum(g["zero_var"] for g in gt) / len(gt), 3)}
    stats = {
        "reward_rule": rule,
        "groups_scored": n,
        "groups_kept": len(rows),
        "quantile_drop": quantile_drop,
        "quantile_cutoff": quantile_cutoff,
        "frac_zero_variance": (sum(g["zero_var"] for g in group_stats) / n) if n else None,
        "frac_zero_variance_llm_only": (sum(g["llm_spread_r"] < min_spread for g in group_stats) / n) if n else None,
        "reward_group_mean": mean_of("mean_r"),
        "reward_within_group_std_mean": mean_of("std_r"),
        "reward_within_group_spread_mean": mean_of("spread_r"),
        "reward_within_group_spread_median": statistics.median(g["spread_r"] for g in group_stats) if n else None,
        "violation_term_share": (viol_abs_sum / total_abs_sum) if total_abs_sum > 0 else 0.0,
        "G_mean": mean_of("mean_g"),
        "reward_mean_llm": mean_of("r_llm"),
        "reward_mean_alt": mean_of("r_alt"),
        "candidates_sampled": n_cands,
        "parse_failure_rate_sampled": n_parse_fail / n_cands if n_cands else None,
        "length_cut_rate_sampled": n_len_cut / n_cands if n_cands else None,
        "alts_per_group": n_alt_total / n if n else None,
        "denied_rate_of_branched": n_denied / max(1, n_branched),
        "unique_per_group_mean": n_unique_sum / n if n else None,
        "first_result_codes": dict(first_codes.most_common(12)),
        "by_type": by_type,
        "completion_tokens": tokens,
    }
    return rows, stats


def _load_meta(arg: str) -> dict:
    if arg.lstrip().startswith("{"):
        return json.loads(arg)
    with open(arg, encoding="utf-8") as fh:
        return json.load(fh)


def _add_rule_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--reward-rule", choices=REWARD_RULES, default=DEFAULT_RULE)
    ap.add_argument("--probe-k", type=int, default=DEFAULT_PROBE_K, help="window (ticks) for dphi / S_k / v2_local")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--n-states", type=int, required=True)
    c.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    c.add_argument("--n", type=int, default=8)
    c.add_argument("--per-episode", type=int, default=10)
    c.add_argument("--stratify", action="store_true", help="quotas over decision types + decision-matters gate")
    c.add_argument("--min-legal-spread", type=float, default=0.005)
    _add_rule_args(c)
    s = sub.add_parser("score")
    s.add_argument("--states", type=Path, required=True)
    s.add_argument("--completions", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--stats", type=Path, required=True)
    s.add_argument("--min-spread", type=float, default=1e-6)
    s.add_argument("--quantile-drop", type=float, default=0.12, help="drop bottom fraction of non-zero-var groups by spread")
    s.add_argument("--n-alt", type=int, default=0, help="legal scripted/random alternatives added to every group")
    s.add_argument("--keep-invalid", action="store_true", help="keep unparsable sampled completions in the groups")
    s.add_argument("--sampler-meta", default="{}", help="JSON string or path to a JSON file")
    _add_rule_args(s)
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        states = collect_states(
            n_states=args.n_states,
            seed_start=args.seed_start,
            n_agents=args.n,
            per_episode=args.per_episode,
            stratify=args.stratify,
            min_legal_spread=args.min_legal_spread if args.stratify else 0.0,
            rule=args.reward_rule,
            probe_k=args.probe_k,
        )
        write_states(states, args.out_dir)
        print(f"wrote {len(states)} states to {args.out_dir}")
        print(json.dumps(Counter(st.get("type") for st in states), indent=1, default=str))
        return 0
    with open(args.states, "rb") as fh:
        states = pickle.load(fh)
    comps = {}
    with open(args.completions, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            comps[row["id"]] = row
    rows, stats = score_states(
        states,
        comps,
        min_spread=args.min_spread,
        quantile_drop=args.quantile_drop,
        sampler_meta=_load_meta(args.sampler_meta),
        rule=args.reward_rule,
        probe_k=args.probe_k,
        n_alt=args.n_alt,
        drop_invalid=not args.keep_invalid,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n" for r in rows)
    args.stats.write_text(json.dumps(stats, indent=1, sort_keys=True))
    print(json.dumps(stats, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

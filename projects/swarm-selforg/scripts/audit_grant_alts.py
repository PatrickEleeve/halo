"""Classify grant sole-tops in a scored offline-GRPO dataset as real use vs artifact.

A grant sole-top is *real use* when the grantee lacked the cap at the branch
state and then claimed, worked, or completed a matching-skill task inside the
scoring window (or the focal agent is a causal enabler of that completion).

Usage:
    PYTHONPATH=src python scripts/audit_grant_alts.py \\
        --states path/to/states.pkl --jsonl path/to/scored.jsonl \\
        [--workers 7] [--out grant_alt_audit.json]

``--states`` may be given more than once. ``meta.id`` in the JSONL should
match ``id`` in the pickle. Common prefixes ``pilot_`` and ``full_`` are
stripped when an exact match is missing.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import swarm_selforg.data.llm_offline as lo
from swarm_selforg.core.types import EnvConfig, TaskState
from swarm_selforg.env import SwarmEnv
from swarm_selforg.policies.heuristic import policy_ctx
from swarm_selforg.reward.shaping import ShapingCfg, lookahead_for_action

PREFIXES = ("pilot_", "full_")
USE_EVENTS = frozenset({"task_claimed", "task_progress", "task_done"})


def verb_of(text: str) -> str:
    parts = text.replace("Action:", "", 1).split()
    return parts[0] if parts else "?"


def parse_grant(text: str) -> tuple[str, str] | None:
    parts = text.replace("Action:", "", 1).split()
    if len(parts) < 3 or parts[0] != "grant":
        return None
    return parts[1], parts[2]


def resolve_id(meta_id: str, states: dict[str, dict]) -> str | None:
    if meta_id in states:
        return meta_id
    for prefix in PREFIXES:
        if meta_id.startswith(prefix) and meta_id[len(prefix) :] in states:
            return meta_id[len(prefix) :]
    return None


def group_k(texts: list[str], probe_k: int = 5) -> int:
    cfg = ShapingCfg()
    return max(
        (lookahead_for_action(t, cfg, override_k=probe_k) for t in texts),
        default=probe_k,
    )


def unmet_demand(world) -> dict[str, int]:
    """Unmet demand: OPEN ready tasks, plus held tasks whose holder lacks the cap.

    This is the demand set the reward fix should use for ``cap_cov``. The
    classifier itself keys real-use off what the grantee does, not this set.
    """
    demand: dict[str, int] = {}
    for task in world.tasks.values():
        if not world.deps_done(task):
            continue
        if task.deadline is not None and task.deadline <= world.tick:
            continue
        is_open = task.state == TaskState.OPEN and task.holder is None
        is_blocked_hold = (
            task.state in (TaskState.CLAIMED, TaskState.RUNNING)
            and task.holder is not None
            and not world.has_cap(task.holder, task.skill)
        )
        if is_open or is_blocked_hold:
            demand[task.skill] = demand.get(task.skill, 0) + 1
    return demand


def inspect_grant(state: dict, peer: str, cap: str) -> dict[str, Any]:
    env = SwarmEnv(EnvConfig())
    env.restore(state["snapshot"])
    world = env.world
    agent = world.agents.get(peer)
    held = [
        t
        for t in world.tasks.values()
        if t.holder == peer and t.state in (TaskState.CLAIMED, TaskState.RUNNING)
    ]
    blocked = [t for t in held if t.skill == cap and not world.has_cap(peer, cap)]
    open_n = unmet_demand(world).get(cap, 0)
    matching_open = sum(
        1
        for t in world.tasks.values()
        if t.state == TaskState.OPEN
        and t.holder is None
        and t.skill == cap
        and world.deps_done(t)
        and (t.deadline is None or t.deadline > world.tick)
    )
    already = bool(agent is not None and world.has_cap(peer, cap))
    has_base = bool(agent is not None and cap in agent.skills)
    full = len(held) >= world.cfg.max_claims
    return {
        "already_has_cap": already,
        "has_base": has_base,
        "unmet": open_n,
        "matching_open": matching_open,
        "slots_full": full,
        "blocked_hold": bool(blocked),
        "active": bool(agent is not None and world.is_agent_active(peer)),
    }


def used_in_window(state: dict, action: str, win_k: int, peer: str, cap: str) -> dict:
    lo.ENV_CFG["max_ticks"] = 60
    env = SwarmEnv(EnvConfig())
    env.restore(state["snapshot"])
    policies = lo._make_policies_fn(state)()
    focal = state["agent"]
    obs = env.observe()
    skill_of = {t.id: t.skill for t in env.world.tasks.values()}
    t0 = env.world.tick
    n0 = len(env.event_log())
    first = None
    done = False
    records = 0
    while not done:
        ctx = policy_ctx(env)
        actions = {aid: policies[aid].act(text, aid, ctx) for aid, text in obs.items()}
        if records == 0 and env.world.tick == t0:
            actions[focal] = action
        obs, results, done, _info = env.step(actions)
        if first is None:
            res = results.get(focal)
            first = None if res is None else (res.status, res.code)
        records += 1
        if done or env.world.tick - t0 >= win_k:
            break
    events = env.event_log()[n0:]
    uses = []
    for event in events:
        typ = event.get("type")
        tid = event.get("task")
        aid = event.get("agent")
        skill = skill_of.get(tid) if tid else None
        if typ == "task_done":
            uses.append(
                {
                    "type": typ,
                    "agent": aid,
                    "skill": skill,
                    "matches": aid == peer and skill == cap,
                    "focal_enabler": focal in (event.get("causal_enablers") or ()),
                }
            )
        elif typ in USE_EVENTS and aid == peer and skill == cap:
            uses.append({"type": typ, "agent": aid, "skill": skill, "matches": True})
    end_held = [
        {"id": t.id, "progress": t.progress, "state": t.state.value}
        for t in env.world.tasks.values()
        if t.holder == peer
        and t.skill == cap
        and t.state in (TaskState.CLAIMED, TaskState.RUNNING)
    ]
    used = any(u.get("matches") for u in uses) or any(
        u.get("focal_enabler") and u.get("skill") == cap and u["type"] == "task_done"
        for u in uses
    ) or bool(end_held)
    return {"used": used, "uses": uses, "end_held": end_held, "first": first}


def classify(pre: dict, used: bool) -> str:
    if pre["already_has_cap"] or pre["has_base"]:
        return "redundant"
    if used:
        return "real_use"
    usable = pre["active"] and (
        (pre["matching_open"] > 0 and not pre["slots_full"]) or pre["blocked_hold"]
    )
    if pre["unmet"] <= 0 and pre["matching_open"] <= 0:
        return "stale_or_no_demand"
    if usable:
        return "unused_usable"
    return "unused_dead_end"


def sole_top(texts: list[str], srcs: list[str], rewards: list[float]):
    mx = max(rewards)
    tops = [(t, s) for t, s, x in zip(texts, srcs, rewards, strict=True) if x >= mx - 1e-9]
    if len({t for t, _s in tops}) == 1:
        return tops[0]
    return None


# Worker globals filled by init().
_STATES: dict[str, dict] = {}


def _init(states: dict[str, dict]) -> None:
    global _STATES
    lo.ENV_CFG["max_ticks"] = 60
    _STATES = states


def _job(payload: dict) -> dict:
    state = _STATES[payload["sid"]]
    action = payload["action"]
    parsed = parse_grant(action)
    if parsed is None:
        return {**payload, "label": "not_grant", "error": "unparsed"}
    peer, cap = parsed
    pre = inspect_grant(state, peer, cap)
    roll = used_in_window(state, action, payload["win_k"], peer, cap)
    label = classify(pre, roll["used"])
    return {
        "id": payload["id"],
        "src": payload["src"],
        "action": action,
        "N": payload.get("N"),
        "family": payload.get("family"),
        "type": payload.get("type"),
        "label": label,
        "used": roll["used"],
        "pre": pre,
    }


def load_states(path: Path) -> dict[str, dict]:
    raw = pickle.loads(path.read_bytes())
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items()}
    return {str(s["id"]): s for s in raw}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("Usage:", 1)[0].strip())
    parser.add_argument(
        "--states",
        required=True,
        nargs="+",
        type=Path,
        help="one or more states.pkl files from collect",
    )
    parser.add_argument("--jsonl", required=True, type=Path, help="scored GRPO jsonl")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None, help="optional JSON report")
    args = parser.parse_args(argv)

    lo.ENV_CFG["max_ticks"] = 60
    states: dict[str, dict] = {}
    for path in args.states:
        states.update(load_states(path))
    rows = [json.loads(line) for line in args.jsonl.open()]
    n_groups = len(rows)
    grant_jobs = []
    sole_verb: Counter[str] = Counter()
    grant_src: Counter[str] = Counter()
    missing = 0
    for row in rows:
        texts = [c[0]["content"] for c in row["completions"]]
        srcs = list(row["meta"]["src"])
        rewards = list(row["rewards"])
        if len(texts) != len(srcs) or len(texts) != len(rewards):
            continue
        top = sole_top(texts, srcs, rewards)
        if top is None:
            continue
        text, src = top
        sole_verb[verb_of(text)] += 1
        if verb_of(text) != "grant":
            continue
        grant_src[src] += 1
        sid = resolve_id(str(row["meta"]["id"]), states)
        if sid is None:
            missing += 1
            continue
        grant_jobs.append(
            {
                "id": row["meta"]["id"],
                "sid": sid,
                "action": text,
                "src": src,
                "win_k": group_k(texts),
                "N": row["meta"].get("N"),
                "family": row["meta"].get("family"),
                "type": row["meta"].get("type"),
            }
        )

    needed = {j["sid"]: states[j["sid"]] for j in grant_jobs}
    if args.workers <= 1 or len(grant_jobs) < 2:
        _init(needed)
        results = [_job(j) for j in grant_jobs]
    else:
        with Pool(args.workers, initializer=_init, initargs=(needed,)) as pool:
            results = pool.map(_job, grant_jobs, chunksize=4)

    labels = Counter(r["label"] for r in results)
    n_grant = sum(grant_src.values())
    n_real = labels.get("real_use", 0)
    n_alt = sum(v for k, v in grant_src.items() if k != "llm")
    n_alt_real = sum(1 for r in results if r["src"] != "llm" and r["label"] == "real_use")
    n_llm = grant_src.get("llm", 0)
    n_llm_real = sum(1 for r in results if r["src"] == "llm" and r["label"] == "real_use")
    classified = len(results)
    report = {
        "groups": n_groups,
        "sole_top_verb": dict(sole_verb.most_common()),
        "grant_sole_top": n_grant,
        "grant_sole_top_share": round(n_grant / n_groups, 4) if n_groups else None,
        "grant_sole_top_by_src": dict(grant_src),
        "classified": classified,
        "missing_states": missing,
        "labels": dict(labels),
        "real_use_share_of_grant_tops": (
            round(n_real / classified, 4) if classified else None
        ),
        "grant_alt_sole_top": n_alt,
        "real_use_share_of_grant_alt_tops": (
            round(n_alt_real / n_alt, 4) if n_alt else None
        ),
        "llm_grant_sole_top": n_llm,
        "real_use_share_of_llm_grant_tops": (
            round(n_llm_real / n_llm, 4) if n_llm else None
        ),
    }
    print(json.dumps(report, indent=1))
    if args.out is not None:
        payload = {"summary": report, "rows": results}
        args.out.write_text(json.dumps(payload, indent=1))
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

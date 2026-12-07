"""SFT dataset generation, filtering, verb-quota balancing, seed splitting, and stats reporting.

Implements the round-3 SFT data specification (docs/HANDOFF-sft-data.md):
- Sources: teacher_decentral (~60%), best_of_k (~25%), teacher_central (~15%, unbounded central paired with local obs).
- Strict pre-quota filtering: valid parse/guard/step, no idle-wait, no zero-demand grant or grant<->revoke cycling,
  no non-local central actions.
- Verb caps (claim/work/wait/offer <= 12%), rare-verb floors (grant/revoke/release/sign_txn/drop_txn/propose_handoff/
  accept/reclaim/complete >= 4%, target 4-6%), and decision-type stratification toward DEFAULT_TYPE_WEIGHTS.
- Strictly disjoint seed partitions for train, held-out eval (5%), and reserved 100-state post-SFT eval.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from swarm_selforg.core.rng import rng, stable_hex
from swarm_selforg.core.rules import validate_action
from swarm_selforg.core.types import EnvConfig, TaskState
from swarm_selforg.data.decision_types import (
    DEFAULT_TYPE_WEIGHTS,
    PRIMARY_ORDER,
    decision_tags,
    primary_type,
)
from swarm_selforg.data.llm_offline import (
    canonical_completion,
    legal_actions,
    score_group,
)
from swarm_selforg.env import SwarmEnv
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.families import TRAIN_FAMILIES
from swarm_selforg.gen.generator import generate
from swarm_selforg.policies.heuristic import (
    CentralGreedyPolicy,
    GreedyLocalPolicy,
    _free_ready_tasks,
    _reclaimable_tasks,
    make_policy,
    policy_ctx,
)
from swarm_selforg.text.grammar import ParseError, format_action, parse_action
from swarm_selforg.text.prompts import SYSTEM_PROMPT, user_turn

DEFAULT_TRAIN_SEED_START = 0
DEFAULT_EVAL_SEED_START = 100_000
DEFAULT_HOLDOUT_EVAL_SEED_START = 200_000

COMMON_VERB_CAPS: dict[str, float] = {
    "claim": 0.12,
    "work": 0.12,
    "wait": 0.12,
    "offer": 0.12,
}

RARE_VERB_FLOORS: dict[str, tuple[float, float]] = {
    "grant": (0.04, 0.06),
    "revoke": (0.04, 0.06),
    "release": (0.04, 0.06),
    "sign_txn": (0.04, 0.06),
    "drop_txn": (0.04, 0.06),
    "propose_handoff": (0.04, 0.06),
    "accept": (0.04, 0.06),
    "reclaim": (0.04, 0.06),
    "complete": (0.04, 0.06),
}

OTHER_VERB_CAPS: dict[str, float] = {
    "send": 0.04,
    "disconnect": 0.06,
}

DEFAULT_SOURCE_MIX: dict[str, float] = {
    "teacher_decentral": 0.60,
    "best_of_k": 0.25,
    "teacher_central": 0.15,
}


@dataclass
class SFTConfig:
    n_train: int = 8000
    n_eval: int = 400
    horizon: int = 60
    n_agents: tuple[int, ...] = (8, 16, 32)
    families: tuple[str, ...] = TRAIN_FAMILIES
    source_mix: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SOURCE_MIX))
    seed: int = 0
    train_seed_start: int = DEFAULT_TRAIN_SEED_START
    eval_seed_start: int = DEFAULT_EVAL_SEED_START
    holdout_eval_seed_start: int = DEFAULT_HOLDOUT_EVAL_SEED_START
    p_crash: float = 0.05
    probe_k: int = 5
    quantile_drop: float = 0.12
    cycle_window: int = 3


def validate_seed_partitions(
    train_start: int,
    eval_start: int,
    holdout_start: int,
    train_used: set[int] | None = None,
    eval_used: set[int] | None = None,
) -> None:
    """Assert that train, eval, and reserved 100-state holdout seed blocks are strictly disjoint."""
    if not (0 <= train_start < eval_start < holdout_start):
        raise ValueError(
            f"seed partitions must satisfy 0 <= train ({train_start}) < eval ({eval_start}) < holdout ({holdout_start})"
        )
    if train_used and any(s < train_start or s >= eval_start for s in train_used):
        raise ValueError("train seeds overlapped eval/holdout partition")
    if eval_used and any(s < eval_start or s >= holdout_start for s in eval_used):
        raise ValueError("eval seeds overlapped train/holdout partition")
    if train_used and eval_used and (train_used & eval_used):
        raise ValueError("train and eval seeds intersect")


def _active_caps(world) -> set[str]:
    return {
        t.skill
        for t in world.tasks.values()
        if t.state in (TaskState.OPEN, TaskState.CLAIMED, TaskState.RUNNING)
        and world.deps_done(t)
        and (t.deadline is None or t.deadline > world.tick)
    }


def _locally_visible_matching_free_task(world, agent_id: str, obs_text: str) -> bool:
    caps = world.effective_caps(agent_id)
    for t in world.tasks.values():
        if (
            t.state == TaskState.OPEN
            and t.holder is None
            and world.deps_done(t)
            and (t.deadline is None or t.deadline > world.tick)
            and t.skill in caps
            and t.id in obs_text
        ):
            return True
    return False


def _is_action_locally_grounded(action, obs_text: str, world) -> bool:
    """Check that a teacher_central action can be issued solely from the agent's local observation."""
    kind = action.kind
    if kind in ("claim", "reclaim"):
        return bool(action.args) and action.args[0] in obs_text
    if kind in ("grant", "offer", "propose_handoff", "send"):
        peer = action.args[0] if action.args else ""
        if peer not in obs_text:
            return False
        return not (kind == "propose_handoff" and len(action.args) >= 2 and action.args[1] not in obs_text)
    if kind in ("work", "complete", "release", "accept", "disconnect", "revoke", "sign_txn", "drop_txn"):
        return all(str(a) in obs_text for a in action.args[:2])
    return True


def filter_sample(
    *,
    world,
    agent_id: str,
    obs_text: str,
    action_text: str,
    step_status: str | None,
    source: str,
    recent_grant_ops: dict[tuple[str, str, str], tuple[str, int]],
    cycle_window: int = 3,
) -> tuple[str | None, str | None, str | None]:
    """Validate one candidate SFT sample against all §5 filters.

    Returns ``(canonical_action, verb, drop_reason)``. ``drop_reason`` is ``None`` iff accepted.
    """
    canon = canonical_completion(action_text)
    if "\n" in canon or not canon.startswith("Action: "):
        return None, None, "format_invalid"
    agent = world.agents[agent_id]
    try:
        parsed = parse_action(canon, agent=agent_id, inc=agent.inc)
    except ParseError:
        return None, None, "parse_error"

    if validate_action(world, parsed) is not None:
        return None, None, "guard_denied"
    if step_status is not None and step_status not in ("ok", "pending"):
        return None, None, "step_denied"

    verb = parsed.kind

    # Filter 2: idle agent with a locally visible capability-matching free task doing wait
    if verb == "wait":
        held = [
            t
            for t in world.tasks.values()
            if t.holder == agent_id and t.state in (TaskState.CLAIMED, TaskState.RUNNING)
        ]
        if not held and _locally_visible_matching_free_task(world, agent_id, obs_text):
            return None, None, "idle_wait"

    # Filter 3: zero-demand grant or short-window grant<->revoke cycle
    if verb == "grant":
        peer, cap, _del = parsed.args
        active = _active_caps(world)
        if cap not in active:
            return None, None, "zero_demand_grant"
        if world.has_cap(peer, cap):
            return None, None, "redundant_grant"
        prev = recent_grant_ops.get((agent_id, peer, cap))
        if prev is not None and prev[0] == "revoke" and world.tick - prev[1] <= cycle_window:
            return None, None, "grant_revoke_cycle"
    elif verb == "revoke":
        peer, cap = parsed.args
        prev = recent_grant_ops.get((agent_id, peer, cap))
        if prev is not None and prev[0] == "grant" and world.tick - prev[1] <= cycle_window:
            return None, None, "grant_revoke_cycle"

    # Filter 4: central teacher action must be grounded in the agent's local observation
    if source == "teacher_central" and not _is_action_locally_grounded(parsed, obs_text, world):
        return None, None, "central_non_local"

    return canon, verb, None


def make_sft_row(
    *,
    obs_text: str,
    action_text: str,
    source: str,
    n_agents: int,
    family: str,
    seed: int,
    tick: int,
    agent_id: str,
    decision_type: str,
    verb: str,
) -> dict[str, Any]:
    """Build one canonical SFT JSONL row matching §6 schema."""
    canon = canonical_completion(action_text)
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_turn(obs_text)},
            {"role": "assistant", "content": canon},
        ],
        "source": source,
        "N": int(n_agents),
        "family": family,
        "seed": int(seed),
        "tick": int(tick),
        "agent_id": agent_id,
        "decision_type": decision_type,
        "verb": verb,
    }


def dedup_key(row: dict[str, Any]) -> str:
    user_txt = row["prompt"][1]["content"]
    asst_txt = row["prompt"][2]["content"]
    return hashlib.sha256((user_txt + "\n" + asst_txt).encode("utf-8")).hexdigest()


class _SeededDecentralTeacher(GreedyLocalPolicy):
    """Decentralized teacher with seeded random tie-breaking on equivalent legal targets."""

    def __init__(self, base_kind: str, teacher_seed: int, *, encourage_rare: bool = False):
        self.base_kind = base_kind
        self.teacher_seed = teacher_seed
        self.encourage_rare = encourage_rare
        self._inner = make_policy(base_kind)

    def act(self, obs_text: str, agent_id: str, ctx: dict[str, Any]) -> str:
        world = ctx["world"]
        agent = world.agents[agent_id]
        if not agent.alive or (agent.frozen_until is not None and agent.frozen_until > world.tick):
            return format_action("wait")
        r = rng(self.teacher_seed, f"dt:{world.tick}:{agent_id}")

        mine = ctx.get("held_by_agent", {}).get(agent_id, [])
        # When encourage_rare is active, prioritize stale-grant cleanup (zero active demand, not cycling)
        # and realistic drop_txn / sign_txn responses so rare verbs reach their 4-6% SFT floor cleanly.
        if self.encourage_rare:
            out_grants = world.active_outgoing_grants(agent_id)
            if out_grants:
                active = _active_caps(world)
                for g in out_grants:
                    issued_tick = g.expiry - world.cfg.grant_lease_ttl
                    if g.cap not in active and world.tick - issued_tick > 3:
                        return format_action("revoke", g.grantee, g.cap)
            if world.cfg.enable_txn:
                for tx_id in sorted(world.txns, key=lambda x: int(x[2:])):
                    tx = world.txns[tx_id]
                    if tx.target == agent_id and tx.expires_tick > world.tick:
                        # Review fix: drop ONLY when signing is impossible (claim slots full). The former random
                        # 35% drop with a free slot produced contradictory labels (same observable state labelled
                        # sign_txn or drop_txn by coin flip) just to reach the drop_txn floor.
                        if len(mine) >= world.cfg.max_claims:
                            return format_action("drop_txn", tx.id)
                        return format_action("sign_txn", tx.id)

        # Random tie-break among top equivalent ready tasks within the same urgency tier
        if not mine and len(mine) < world.cfg.max_claims:
            reclaimable = _reclaimable_tasks(world, agent_id, ctx)
            if reclaimable and r.random() < 0.8:
                pick = r.choice(reclaimable[: min(3, len(reclaimable))])
                return format_action("reclaim", pick.id)

        act = self._inner.act(obs_text, agent_id, ctx)
        # Seeded tie-breaking for claim among top-3 equivalent tasks in the agent's dispersed queue
        if act.startswith("Action: claim "):
            cands = _free_ready_tasks(world, agent_id, ctx)
            if len(cands) >= 2:
                pick = r.choice(cands[: min(3, len(cands))])
                return format_action("claim", pick.id)
        return act


def collect_teacher_episode(
    *,
    family: str,
    n_agents: int,
    seed: int,
    source: str,
    horizon: int,
    p_crash: float,
    teacher_variant: str = "backoff",
    cycle_window: int = 3,
    filter_counts: Counter | None = None,
    encourage_rare: bool = False,
) -> list[dict[str, Any]]:
    """Run one episode with either decentralized or unbounded-central teacher and return filtered SFT rows."""
    fcounts = filter_counts if filter_counts is not None else Counter()
    scen = generate(
        TaskGenConfig(family=family, n_agents=n_agents, task_per_agent=2.0, p_crash=p_crash),
        seed=seed,
    )
    env = SwarmEnv(EnvConfig(max_ticks=horizon, fanout_cap=2))
    obs = env.reset_scenario(scen)

    if source == "teacher_central":
        policy = CentralGreedyPolicy(max_assignments_per_tick=n_agents, view_limit=n_agents)
    else:
        policy = _SeededDecentralTeacher(teacher_variant, seed, encourage_rare=encourage_rare)

    recent_grant_ops: dict[tuple[str, str, str], tuple[str, int]] = {}
    rows: list[dict[str, Any]] = []
    done = False
    while not done:
        ctx = policy_ctx(env)
        tick_now = env.world.tick
        # Pre-compute decision types and actions before stepping
        actions: dict[str, str] = {}
        pre_meta: dict[str, tuple[str, str]] = {}
        for aid in sorted(env.world.agents):
            agent = env.world.agents[aid]
            if not agent.alive or (agent.frozen_until is not None and agent.frozen_until > tick_now):
                actions[aid] = format_action("wait")
                continue
            act_txt = policy.act(obs[aid], aid, ctx)
            actions[aid] = act_txt
            dtype = primary_type(decision_tags(env.world, aid))
            pre_meta[aid] = (obs[aid], dtype)

        # Validate against pre-step world BEFORE mutating state, then step to verify actual status
        pre_world_blob = env.world.snapshot()
        next_obs, results, done, _info = env.step(actions)
        pre_world = env.world.restore_world(pre_world_blob)

        for aid, (obs_txt, dtype) in pre_meta.items():
            res = results.get(aid)
            st = res.status if res is not None else None
            canon, verb, drop = filter_sample(
                world=pre_world,
                agent_id=aid,
                obs_text=obs_txt,
                action_text=actions[aid],
                step_status=st,
                source=source,
                recent_grant_ops=recent_grant_ops,
                cycle_window=cycle_window,
            )
            if drop is not None:
                fcounts[drop] += 1
                continue
            assert canon is not None and verb is not None
            rows.append(
                make_sft_row(
                    obs_text=obs_txt,
                    action_text=canon,
                    source=source,
                    n_agents=n_agents,
                    family=family,
                    seed=seed,
                    tick=tick_now,
                    agent_id=aid,
                    decision_type=dtype,
                    verb=verb,
                )
            )
            # Track grant/revoke history for cycle filtering
            if verb in ("grant", "revoke") and res is not None and res.args:
                peer, cap = res.args[0], res.args[1]
                recent_grant_ops[(aid, peer, cap)] = (verb, tick_now)

        obs = next_obs
    return rows


def _sample_candidates_per_verb(s: dict, max_per_verb: int = 2) -> list[str]:
    all_legal = legal_actions(s)
    by_verb: dict[str, list[str]] = {}
    for text in all_legal:
        verb = text.removeprefix("Action:").strip().split()[0]
        by_verb.setdefault(verb, []).append(text)
    r = rng(s["seed"], f"sft_bok:{s['tick']}:{s['agent']}")
    selected: list[str] = []
    for verb in sorted(by_verb):
        items = list(by_verb[verb])
        r.shuffle(items)
        selected.extend(items[:max_per_verb])
    return selected


def collect_best_of_k_from_episode(
    *,
    family: str,
    n_agents: int,
    seed: int,
    horizon: int,
    p_crash: float,
    probe_k: int = 5,
    max_states_per_episode: int = 12,
    focus_types: set[str] | None = None,
    filter_counts: Counter | None = None,
    cycle_window: int = 3,
) -> list[tuple[float, dict[str, Any]]]:
    """Collect branch states from one episode, score legal candidates with v2_local, and keep sole-top winners.

    Returns list of ``(spread, sft_row)`` so caller can apply the empirical ``quantile_drop=0.12`` cutoff.
    """
    fcounts = filter_counts if filter_counts is not None else Counter()
    scen = generate(
        TaskGenConfig(family=family, n_agents=n_agents, task_per_agent=2.0, p_crash=p_crash),
        seed=seed,
    )
    env = SwarmEnv(EnvConfig(max_ticks=horizon, fanout_cap=2))
    obs = env.reset_scenario(scen)
    mix_names = {aid: ("backoff" if i % 2 == 0 else "greedy") for i, aid in enumerate(sorted(scen.agents))}
    pols = {aid: _SeededDecentralTeacher(name, seed, encourage_rare=True) for aid, name in mix_names.items()}
    pick = rng(seed, "sft_bok_pick")

    candidates_states: list[dict[str, Any]] = []
    done = False
    while not done:
        ctx = policy_ctx(env)
        snap = None
        for aid in sorted(env.world.agents):
            agent = env.world.agents[aid]
            if not agent.alive or (agent.frozen_until is not None and agent.frozen_until > env.world.tick):
                continue
            tags = decision_tags(env.world, aid)
            dtype = primary_type(tags)
            if focus_types is not None and dtype not in focus_types:
                continue
            if dtype == "nothing_to_do":
                continue
            if snap is None:
                snap = env.snapshot()
            candidates_states.append(
                {
                    "family": family,
                    "seed": seed,
                    "tick": env.world.tick,
                    "agent": aid,
                    "obs": obs[aid],
                    "snapshot": snap,
                    "mix": mix_names,
                    "type": dtype,
                }
            )
        actions = {aid: pols[aid].act(text, aid, ctx) for aid, text in obs.items()}
        obs, _res, done, _info = env.step(actions)

    pick.shuffle(candidates_states)
    # Prioritize rarer decision types first within each episode
    candidates_states.sort(key=lambda st: PRIMARY_ORDER.index(st["type"]) if st["type"] in PRIMARY_ORDER else 99)
    chosen = candidates_states[:max_states_per_episode]

    scored: list[tuple[float, dict[str, Any]]] = []
    for st in chosen:
        cands = _sample_candidates_per_verb(st, max_per_verb=2)
        if len(cands) < 2:
            fcounts["bok_lt2_cands"] += 1
            continue
        branches, rewards = score_group(st, cands, "v2_local", probe_k=probe_k)
        sp = max(rewards) - min(rewards)
        if sp < 1e-6:
            fcounts["bok_zero_var"] += 1
            continue
        mx = max(rewards)
        top_indices = [i for i, r in enumerate(rewards) if abs(r - mx) <= 1e-9]
        top_verbs = {cands[i].removeprefix("Action:").strip().split()[0] for i in top_indices}
        if len(top_verbs) != 1:
            fcounts["bok_tied_top"] += 1
            continue
        best_idx = top_indices[0]
        best_action = cands[best_idx]
        artifact = _bok_lookahead_artifact(env_world_for(st), st["agent"], best_action)
        if artifact is not None:
            fcounts[f"bok_{artifact}"] += 1
            continue
        best_status = branches[best_idx]["first_status"]

        # Verify against §5 filters on the restored snapshot world
        env_check = SwarmEnv(EnvConfig(max_ticks=horizon, fanout_cap=2))
        env_check.restore(st["snapshot"])
        canon, verb, drop = filter_sample(
            world=env_check.world,
            agent_id=st["agent"],
            obs_text=st["obs"],
            action_text=best_action,
            step_status=best_status,
            source="best_of_k",
            recent_grant_ops={},
            cycle_window=cycle_window,
        )
        if drop is not None:
            fcounts[f"bok_{drop}"] += 1
            continue
        assert canon is not None and verb is not None
        row = make_sft_row(
            obs_text=st["obs"],
            action_text=canon,
            source="best_of_k",
            n_agents=n_agents,
            family=family,
            seed=seed,
            tick=st["tick"],
            agent_id=st["agent"],
            decision_type=st["type"],
            verb=verb,
        )
        scored.append((sp, row))
    return scored


def env_world_for(st: dict[str, Any]):
    env = SwarmEnv(EnvConfig())
    env.restore(st["snapshot"])
    return env.world


def _bok_lookahead_artifact(world, agent_id: str, action_text: str) -> str | None:
    """Best-of-k winners that only win through the fixed continuation policy, not on their own merit.

    The 5-tick probe continues with the heuristic, which reacts to the changed collab set / freed slot; the winning
    first action is then credited for what the continuation did (see docs/REVIEW-round3-notes.md section 3).
    - ``disconnect``: never outcome-positive by itself (pure cycle cost); winning means a continuation side effect.
    - ``release`` of a task the agent can still work (deps done, cap held) and that is not stale: throws away progress.
    """
    text = canonical_completion(action_text).removeprefix("Action:").strip().split()
    if not text:
        return None
    verb = text[0]
    if verb == "disconnect":
        return "artifact_disconnect"
    if verb == "release" and len(text) >= 2:
        task = world.tasks.get(text[1])
        if task is not None and world.deps_done(task) and task.skill in world.effective_caps(agent_id):
            return "artifact_release_workable"
    return None


def apply_quantile_drop(
    scored_rows: list[tuple[float, dict[str, Any]]],
    quantile_drop: float = 0.12,
    filter_counts: Counter | None = None,
) -> list[dict[str, Any]]:
    """Drop the bottom ``quantile_drop`` fraction of best-of-k rows by within-group spread."""
    if not scored_rows:
        return []
    if quantile_drop <= 0.0:
        return [r for _sp, r in scored_rows]
    spreads = sorted(sp for sp, _r in scored_rows)
    cut_idx = min(len(spreads) - 1, int(len(spreads) * quantile_drop))
    cutoff = spreads[cut_idx]
    kept: list[dict[str, Any]] = []
    for sp, row in scored_rows:
        if sp >= cutoff:
            kept.append(row)
        elif filter_counts is not None:
            filter_counts["bok_quantile_dropped"] += 1
    return kept


def select_balanced_rows(
    pool: list[dict[str, Any]],
    target_n: int,
    *,
    source_mix: dict[str, float] | None = None,
    seed: int = 0,
    common_caps: dict[str, float] | None = None,
    rare_floors: dict[str, tuple[float, float]] | None = None,
    other_caps: dict[str, float] | None = None,
    type_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically deduplicate and select ``target_n`` rows respecting:
    1. Verb caps (common verbs <= 12%, other verbs bounded).
    2. Rare-verb floors (4-6% each, prioritized first so rare verbs hit floor).
    3. Source mix (~60% teacher_decentral / ~25% best_of_k / ~15% teacher_central).
    4. Decision-type stratification toward DEFAULT_TYPE_WEIGHTS (balanced across families & N).
    """
    mix = source_mix or DEFAULT_SOURCE_MIX
    c_caps = common_caps if common_caps is not None else COMMON_VERB_CAPS
    r_floors = rare_floors if rare_floors is not None else RARE_VERB_FLOORS
    o_caps = other_caps if other_caps is not None else OTHER_VERB_CAPS
    t_weights = type_weights if type_weights is not None else DEFAULT_TYPE_WEIGHTS

    # 1. Deduplicate deterministically by (user_turn, assistant)
    seen_keys: set[str] = set()
    unique_pool: list[dict[str, Any]] = []
    for row in pool:
        k = dedup_key(row)
        if k not in seen_keys:
            seen_keys.add(k)
            unique_pool.append(row)

    if target_n <= 0 or not unique_pool:
        return []

    # Compute hard max counts per verb and per source
    verb_max: dict[str, int] = {}
    for v, frac in c_caps.items():
        verb_max[v] = max(1, math.floor(target_n * frac))
    for v, (_lo, hi) in r_floors.items():
        verb_max[v] = max(1, math.ceil(target_n * hi))
    for v, frac in o_caps.items():
        verb_max[v] = max(1, math.floor(target_n * frac))

    verb_min: dict[str, int] = {v: max(1, math.ceil(target_n * lo)) for v, (lo, _hi) in r_floors.items()}
    # Allow +-2.5% slack on source caps during fill, tight target during priority selection
    source_target: dict[str, int] = {src: round(target_n * frac) for src, frac in mix.items()}
    source_max: dict[str, int] = {src: math.ceil(target_n * (frac + 0.028)) for src, frac in mix.items()}

    # Bucket pool by verb and shuffle deterministically inside each (verb, family, N) stratum
    by_verb: dict[str, list[dict[str, Any]]] = {}
    for row in unique_pool:
        by_verb.setdefault(row["verb"], []).append(row)
    for verb, items in by_verb.items():
        items.sort(
            key=lambda row: (
                stable_hex(seed, "sel", verb, row["source"], row["family"], row["N"], row["seed"], row["tick"], row["agent_id"])
            )
        )

    selected: list[dict[str, Any]] = []
    used_keys: set[str] = set()
    verb_cnt: Counter = Counter()
    src_cnt: Counter = Counter()
    dtype_cnt: Counter = Counter()
    fam_cnt: Counter = Counter()

    def _can_take(row: dict[str, Any], *, enforce_source_cap: bool = True, relax_rare_cap: bool = False) -> bool:
        k = dedup_key(row)
        if k in used_keys:
            return False
        v = row["verb"]
        vmax = verb_max.get(v, target_n)
        if relax_rare_cap and v in r_floors:
            vmax = math.ceil(target_n * 0.12)
        if verb_cnt[v] >= vmax:
            return False
        return not (enforce_source_cap and row["source"] in source_max and src_cnt[row["source"]] >= source_max[row["source"]])

    def _take(row: dict[str, Any]) -> None:
        k = dedup_key(row)
        used_keys.add(k)
        selected.append(row)
        verb_cnt[row["verb"]] += 1
        src_cnt[row["source"]] += 1
        dtype_cnt[row["decision_type"]] += 1
        fam_cnt[row["family"]] += 1

    def _priority_score(row: dict[str, Any]) -> tuple[float, float, float, str]:
        # Prefer under-represented source, under-represented decision type, under-represented family
        src = row["source"]
        src_deficit = (source_target.get(src, 0) - src_cnt[src]) / max(1, target_n)
        dt = row["decision_type"]
        dt_target = t_weights.get(dt, 0.02) * target_n
        dt_deficit = (dt_target - dtype_cnt[dt]) / max(1.0, dt_target)
        fam_deficit = -fam_cnt[row["family"]] / max(1, target_n)
        tie = stable_hex(seed, "tie", row["seed"], row["tick"], row["agent_id"], row["verb"])
        return (-src_deficit, -dt_deficit, -fam_deficit, tie)

    # Phase 1: Satisfy rare-verb floors (4-6% each), respecting source mix where possible
    for verb in sorted(r_floors):
        need = verb_min[verb]
        pool_v = by_verb.get(verb, [])
        if not pool_v:
            continue
        # First pass with source cap
        for _ in range(need):
            avail = [r for r in pool_v if _can_take(r, enforce_source_cap=True)]
            if not avail:
                avail = [r for r in pool_v if _can_take(r, enforce_source_cap=False)]
            if not avail:
                break
            best = min(avail[:64], key=_priority_score)
            _take(best)

    # Phase 2: Fill remaining slots up to target_n respecting source_max, verb_max, and decision-type weights
    remaining_pool = [r for r in unique_pool if dedup_key(r) not in used_keys]
    # Organize remaining by (source, decision_type) for fast O(N) selection instead of O(N^2)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in remaining_pool:
        buckets.setdefault((row["source"], row["decision_type"]), []).append(row)
    for key, items in buckets.items():
        items.sort(
            key=lambda row: stable_hex(seed, "fill", key[0], key[1], row["family"], row["N"], row["seed"], row["tick"], row["agent_id"])
        )

    def _fill_pass(*, enforce_source_cap: bool, relax_rare_cap: bool) -> None:
        while len(selected) < target_n:
            # Pick the (source, decision_type) bucket with highest combined deficit that has a valid candidate
            best_row = None
            best_key = None
            for (src, dt), items in buckets.items():
                if not items:
                    continue
                if enforce_source_cap and src in source_max and src_cnt[src] >= source_max[src]:
                    continue
                # Pop any unusable heads lazily
                while items and not _can_take(items[0], enforce_source_cap=enforce_source_cap, relax_rare_cap=relax_rare_cap):
                    items.pop(0)
                if not items:
                    continue
                cand = items[0]
                score = _priority_score(cand)
                if best_key is None or score < best_key:
                    best_key = score
                    best_row = (src, dt)
            if best_row is None:
                break
            chosen = buckets[best_row].pop(0)
            _take(chosen)

    _fill_pass(enforce_source_cap=True, relax_rare_cap=False)
    if len(selected) < target_n:
        _fill_pass(enforce_source_cap=True, relax_rare_cap=True)
    if len(selected) < target_n:
        _fill_pass(enforce_source_cap=False, relax_rare_cap=True)

    # Final deterministic shuffle
    r_fin = rng(seed, "sft_final_order")
    r_fin.shuffle(selected)
    return selected


def _generate_split(
    *,
    target_n: int,
    cfg: SFTConfig,
    seed_start: int,
    seed_limit: int,
    split_name: str,
) -> tuple[list[dict[str, Any]], Counter, set[int]]:
    """Generate one split (train or eval) strictly inside ``[seed_start, seed_limit)``."""
    filter_counts: Counter = Counter()
    used_seeds: set[int] = set()
    pool: list[dict[str, Any]] = []
    bok_scored: list[tuple[float, dict[str, Any]]] = []

    next_seed = seed_start

    def take_seed() -> int:
        nonlocal next_seed
        if next_seed >= seed_limit:
            raise RuntimeError(f"{split_name} exhausted seed partition [{seed_start}, {seed_limit})")
        s = next_seed
        next_seed += 1
        used_seeds.add(s)
        return s

    n_list = cfg.n_agents
    fams = cfg.families

    # Target counts per source (collect ~2x buffer so verb caps & dedup still hit exact targets)
    want_dec = math.ceil(target_n * cfg.source_mix.get("teacher_decentral", 0.60))
    want_bok = math.ceil(target_n * cfg.source_mix.get("best_of_k", 0.25))
    want_cen = math.ceil(target_n * cfg.source_mix.get("teacher_central", 0.15))

    # 1. Collect teacher_decentral episodes (half backoff, half greedy; N in n_agents; all families)
    dec_rows: list[dict[str, Any]] = []
    ep_idx = 0
    dec_target_raw = max(want_dec * 2, 160)
    while len(dec_rows) < dec_target_raw and ep_idx < max(60, target_n // 20):
        fam = fams[ep_idx % len(fams)]
        n = n_list[(ep_idx // len(fams)) % len(n_list)]
        variant = "backoff" if ep_idx % 2 == 0 else "greedy"
        s = take_seed()
        ep_rows = collect_teacher_episode(
            family=fam,
            n_agents=n,
            seed=s,
            source="teacher_decentral",
            horizon=cfg.horizon,
            p_crash=cfg.p_crash,
            teacher_variant=variant,
            cycle_window=cfg.cycle_window,
            filter_counts=filter_counts,
            encourage_rare=(ep_idx % 3 == 0),
        )
        dec_rows.extend(ep_rows)
        ep_idx += 1
    pool.extend(dec_rows)

    # 2. Collect teacher_central episodes (unbounded central paired with local obs)
    cen_rows: list[dict[str, Any]] = []
    ep_idx = 0
    cen_target_raw = max(want_cen * 4, 160)
    while len(cen_rows) < cen_target_raw and ep_idx < max(40, target_n // 25):
        fam = fams[ep_idx % len(fams)]
        n = n_list[(ep_idx // len(fams)) % len(n_list)]
        s = take_seed()
        ep_rows = collect_teacher_episode(
            family=fam,
            n_agents=n,
            seed=s,
            source="teacher_central",
            horizon=cfg.horizon,
            p_crash=cfg.p_crash,
            cycle_window=cfg.cycle_window,
            filter_counts=filter_counts,
        )
        cen_rows.extend(ep_rows)
        ep_idx += 1
    pool.extend(cen_rows)

    # 3. Collect best_of_k samples (stratified states across N and families; apply quantile_drop=0.12)
    bok_target_raw = math.ceil(want_bok / max(0.5, 1.0 - cfg.quantile_drop) * 1.9) + 30
    ep_idx = 0
    max_bok_eps = max(40, target_n // 8)
    while len(bok_scored) < bok_target_raw and ep_idx < max_bok_eps:
        fam = fams[ep_idx % len(fams)]
        # Weight N=8 heavily for fast branch rollouts while still covering N=16 and N=32
        n_choice = n_list[0] if ep_idx % 4 < 3 else n_list[ep_idx % len(n_list)]
        s = take_seed()
        bok_scored.extend(
            collect_best_of_k_from_episode(
                family=fam,
                n_agents=n_choice,
                seed=s,
                horizon=cfg.horizon,
                p_crash=cfg.p_crash,
                probe_k=cfg.probe_k,
                max_states_per_episode=18,
                filter_counts=filter_counts,
                cycle_window=cfg.cycle_window,
            )
        )
        ep_idx += 1
    bok_rows = apply_quantile_drop(bok_scored, cfg.quantile_drop, filter_counts)
    pool.extend(bok_rows)

    # 4. Rare-verb targeted top-up (on fresh disjoint seeds, strictly filtered, never duplicating)
    rare_min_counts = {v: max(1, math.ceil(target_n * lo)) for v, (lo, _hi) in RARE_VERB_FLOORS.items()}
    rare_type_map = {
        "revoke": {"can_revoke"},
        "release": {"hoarding"},
        "sign_txn": {"txn_pending"},
        "drop_txn": {"txn_pending"},
        "propose_handoff": {"can_handoff"},
        "accept": {"offer_received"},
        "reclaim": {"holder_crashed"},
        "complete": {"ready_to_complete"},
        "grant": {"can_grant"},
    }

    # Count current unique rows per rare verb
    seen_tmp: set[str] = set()
    cur_verb_cnt: Counter = Counter()
    for row in pool:
        k = dedup_key(row)
        if k not in seen_tmp:
            seen_tmp.add(k)
            cur_verb_cnt[row["verb"]] += 1

    # Top up any deficient rare verbs using fresh decentralized episodes + targeted best_of_k
    max_topup_eps = max(20, target_n // 30)
    topup_ep = 0
    while topup_ep < max_topup_eps:
        deficient = [v for v, req in rare_min_counts.items() if cur_verb_cnt[v] < req]
        if not deficient:
            break
        fam = "scarce_cap" if topup_ep % 2 == 0 else fams[topup_ep % len(fams)]
        n = n_list[topup_ep % len(n_list)]
        s = take_seed()
        # Run a rare-encouraging decentral episode (high crash rate if reclaim/release needed)
        p_c = max(cfg.p_crash, 0.08) if ("reclaim" in deficient or "release" in deficient) else cfg.p_crash
        ep_rows = collect_teacher_episode(
            family=fam,
            n_agents=n,
            seed=s,
            source="teacher_decentral",
            horizon=cfg.horizon,
            p_crash=p_c,
            teacher_variant="backoff" if topup_ep % 2 == 0 else "greedy",
            cycle_window=cfg.cycle_window,
            filter_counts=filter_counts,
            encourage_rare=True,
        )
        for row in ep_rows:
            k = dedup_key(row)
            if k not in seen_tmp:
                seen_tmp.add(k)
                cur_verb_cnt[row["verb"]] += 1
                pool.append(row)

        # Also run targeted best_of_k on the deficient decision types if still short
        still_def = [v for v, req in rare_min_counts.items() if cur_verb_cnt[v] < req]
        if still_def and topup_ep % 2 == 1:
            focus = set()
            for v in still_def:
                focus |= rare_type_map.get(v, set())
            s2 = take_seed()
            extra_bok = collect_best_of_k_from_episode(
                family=fam,
                n_agents=n_list[0],
                seed=s2,
                horizon=cfg.horizon,
                p_crash=p_c,
                probe_k=cfg.probe_k,
                max_states_per_episode=16,
                focus_types=focus,
                filter_counts=filter_counts,
                cycle_window=cfg.cycle_window,
            )
            for row in apply_quantile_drop(extra_bok, cfg.quantile_drop, filter_counts):
                k = dedup_key(row)
                if k not in seen_tmp:
                    seen_tmp.add(k)
                    cur_verb_cnt[row["verb"]] += 1
                    pool.append(row)
        topup_ep += 1

    selected = select_balanced_rows(
        pool,
        target_n,
        source_mix=cfg.source_mix,
        seed=cfg.seed + (0 if split_name == "train" else 99991),
    )
    return selected, filter_counts, used_seeds


def _load_qwen3_tokenizer():
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
        return tok, "Qwen/Qwen3-4B-Instruct-2507 (real tokenizer)"
    except (ImportError, OSError, ValueError):
        return None, "chars/3.5 fallback"


def _token_len(text: str, tok) -> float:
    if tok is not None:
        return float(len(tok.encode(text).ids))
    return len(text) / 3.5


def format_stats_markdown(
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    train_filters: Counter,
    eval_filters: Counter,
    train_seeds: set[int],
    eval_seeds: set[int],
    cfg: SFTConfig,
    cli_cmd: str,
) -> str:
    """Format the required docs/sft-data-stats.md report."""
    tok, tok_label = _load_qwen3_tokenizer()
    n_tr = max(1, len(train_rows))
    n_ev = max(1, len(eval_rows))

    # Measure token lengths on a deterministic sample (all rows if <= 1000, else 1000 evenly spaced)
    sample_rows = train_rows if len(train_rows) <= 1000 else train_rows[:: max(1, len(train_rows) // 1000)][:1000]
    obs_toks = [_token_len(r["prompt"][1]["content"], tok) for r in sample_rows]
    obs_toks_sorted = sorted(obs_toks) if obs_toks else [0.0]

    def pct(xs: list[float], p: float) -> float:
        return xs[min(len(xs) - 1, int(len(xs) * p))]

    src_tr = Counter(r["source"] for r in train_rows)
    src_ev = Counter(r["source"] for r in eval_rows)
    verb_tr = Counter(r["verb"] for r in train_rows)
    verb_ev = Counter(r["verb"] for r in eval_rows)
    dt_tr = Counter(r["decision_type"] for r in train_rows)
    nfam_tr = Counter((r["N"], r["family"]) for r in train_rows)

    lines = [
        "# SFT Dataset Statistics (v2 Round-3)",
        "",
        "Generated by:",
        "```bash",
        cli_cmd,
        "```",
        "",
        "## 1. Overview & Seed Partitions",
        "",
        f"- **Train rows**: {len(train_rows)} (target {cfg.n_train})",
        f"- **Held-out eval rows**: {len(eval_rows)} (target {cfg.n_eval})",
        f"- **Train seed range used**: `{min(train_seeds) if train_seeds else '-'}..{max(train_seeds) if train_seeds else '-'}` ({len(train_seeds)} distinct seeds; allocated `[{cfg.train_seed_start}, {cfg.eval_seed_start})`)",
        f"- **Held-out eval seed range used**: `{min(eval_seeds) if eval_seeds else '-'}..{max(eval_seeds) if eval_seeds else '-'}` ({len(eval_seeds)} distinct seeds; allocated `[{cfg.eval_seed_start}, {cfg.holdout_eval_seed_start})`)",
        f"- **Reserved 100-state offline eval seed block**: `>= {cfg.holdout_eval_seed_start}` (strictly disjoint)",
        (f"- **Observation token length** ({tok_label}, n={len(sample_rows)} sampled): "
        f"min={obs_toks_sorted[0]:.0f}, p50={pct(obs_toks_sorted, 0.50):.0f}, mean={statistics.mean(obs_toks_sorted):.1f}, "
        f"p95={pct(obs_toks_sorted, 0.95):.0f}, max={obs_toks_sorted[-1]:.0f}"),
        "",
        "## 2. Source Mix",
        "",
        "| Source | Target | Train count (%) | Eval count (%) |",
        "|---|---:|---:|---:|",
    ]
    for src in ("teacher_decentral", "best_of_k", "teacher_central"):
        tgt = cfg.source_mix.get(src, 0.0)
        lines.append(
            f"| `{src}` | {tgt:.0%} | {src_tr[src]} ({src_tr[src] / n_tr:.1%}) | {src_ev[src]} ({src_ev[src] / n_ev:.1%}) |"
        )

    lines += [
        "",
        "## 3. Verb Distribution (vs Caps & Floors)",
        "",
        "| Verb | Quota Rule | Train count (%) | Eval count (%) |",
        "|---|---|---:|---:|",
    ]
    all_verbs = sorted(
        set(verb_tr) | set(COMMON_VERB_CAPS) | set(RARE_VERB_FLOORS),
        key=lambda v: (-verb_tr[v], v),
    )
    for v in all_verbs:
        if v in COMMON_VERB_CAPS:
            rule = f"cap <= {COMMON_VERB_CAPS[v]:.0%}"
        elif v in RARE_VERB_FLOORS:
            lo, hi = RARE_VERB_FLOORS[v]
            rule = f"floor {lo:.0%}-{hi:.0%}"
        elif v in OTHER_VERB_CAPS:
            rule = f"cap <= {OTHER_VERB_CAPS[v]:.0%}"
        else:
            rule = "unconstrained"
        lines.append(
            f"| `{v}` | {rule} | {verb_tr[v]} ({verb_tr[v] / n_tr:.2%}) | {verb_ev[v]} ({verb_ev[v] / n_ev:.2%}) |"
        )

    lines += [
        "",
        "## 4. Decision-Type Distribution (vs `DEFAULT_TYPE_WEIGHTS`)",
        "",
        "| Decision Type | Target Weight | Train count (%) |",
        "|---|---:|---:|",
    ]
    for dt in PRIMARY_ORDER:
        w = DEFAULT_TYPE_WEIGHTS.get(dt, 0.0)
        lines.append(f"| `{dt}` | {w:.1%} | {dt_tr[dt]} ({dt_tr[dt] / n_tr:.1%}) |")

    lines += [
        "",
        "## 5. Train Cross-Tab by N and Family",
        "",
        "| N \\ Family | " + " | ".join(f"`{f}`" for f in cfg.families) + " | Total |",
        "|---:|" + "---:|" * (len(cfg.families) + 1),
    ]
    for n in cfg.n_agents:
        counts = [nfam_tr[(n, f)] for f in cfg.families]
        lines.append(f"| {n} | " + " | ".join(str(c) for c in counts) + f" | {sum(counts)} |")

    lines += [
        "",
        "## 6. Filtered Samples (by Reason)",
        "",
        "| Filter Reason | Train dropped | Eval dropped |",
        "|---|---:|---:|",
    ]
    all_reasons = sorted(set(train_filters) | set(eval_filters), key=lambda r: -(train_filters[r] + eval_filters[r]))
    for reason in all_reasons:
        lines.append(f"| `{reason}` | {train_filters[reason]} | {eval_filters[reason]} |")
    if not all_reasons:
        lines.append("| (none) | 0 | 0 |")

    return "\n".join(lines) + "\n"


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in rows)


def generate_sft_datasets(
    cfg: SFTConfig,
    *,
    out_dir: Path,
    stats_path: Path | None = None,
    cli_cmd: str = "python scripts/gen_sft_data.py",
) -> dict[str, Any]:
    """End-to-end deterministic SFT dataset generation (train + 5% held-out eval + stats)."""
    validate_seed_partitions(cfg.train_seed_start, cfg.eval_seed_start, cfg.holdout_eval_seed_start)

    train_rows, train_filters, train_seeds = _generate_split(
        target_n=cfg.n_train,
        cfg=cfg,
        seed_start=cfg.train_seed_start,
        seed_limit=cfg.eval_seed_start,
        split_name="train",
    )
    eval_rows, eval_filters, eval_seeds = _generate_split(
        target_n=cfg.n_eval,
        cfg=cfg,
        seed_start=cfg.eval_seed_start,
        seed_limit=cfg.holdout_eval_seed_start,
        split_name="eval",
    )
    validate_seed_partitions(
        cfg.train_seed_start,
        cfg.eval_seed_start,
        cfg.holdout_eval_seed_start,
        train_used=train_seeds,
        eval_used=eval_seeds,
    )

    train_path = out_dir / "sft_train.jsonl"
    eval_path = out_dir / "sft_eval.jsonl"
    write_jsonl(train_rows, train_path)
    write_jsonl(eval_rows, eval_path)

    stats_md = format_stats_markdown(
        train_rows=train_rows,
        eval_rows=eval_rows,
        train_filters=train_filters,
        eval_filters=eval_filters,
        train_seeds=train_seeds,
        eval_seeds=eval_seeds,
        cfg=cfg,
        cli_cmd=cli_cmd,
    )
    if stats_path is not None:
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(stats_md, encoding="utf-8")

    return {
        "train_path": train_path,
        "eval_path": eval_path,
        "train_rows": train_rows,
        "eval_rows": eval_rows,
        "train_seeds": train_seeds,
        "eval_seeds": eval_seeds,
        "train_filters": train_filters,
        "eval_filters": eval_filters,
        "stats_md": stats_md,
    }

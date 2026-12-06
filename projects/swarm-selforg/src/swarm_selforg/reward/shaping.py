"""Dense reward shaping and v2 local-subgraph rewards.

Pure deterministic functions of world state and event rows:
* ``team_potential`` (Phi) and ``local_terms``: retained for ``end`` / ``dphi`` / ``dphi_local``.
* ``local_subgraph_potential`` and ``v2_local_reward``: v2 scale-invariant local-subgraph reward
  (same definition offline and online; PBRS so grant/revoke, offer/disconnect, claim/release cycles
  net <= 0; demand-gated capability coverage; scale-aligned penalties).
"""

from __future__ import annotations

from dataclasses import dataclass

from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
from swarm_selforg.core.types import TaskState

LONG_LOOKAHEAD_VERBS = frozenset({"grant", "offer", "propose_handoff"})


@dataclass(frozen=True)
class ShapingCfg:
    clip: float = 0.10
    near_deadline: int = 4
    deadline_bonus: float = 0.25
    # Legacy dphi_local per-step local terms
    start_progress: float = 0.02
    claim_followed_by_start: float = 0.01
    claim_not_followed: float = -0.01
    conflict_visible_holder: float = -0.03
    conflict_same_tick_race: float = -0.01
    denied_other: float = -0.01
    parse_error: float = -0.02
    lease_expired: float = -0.03
    hoard_blocked: float = -0.01
    idle_holding: float = -0.005
    wait_with_options: float = -0.005
    reclaim_ok: float = 0.01
    handoff_accept_then_done: float = 0.02
    task_done: float = 0.02
    extra_message: float = -0.005

    # v2_local scale-invariant local-subgraph reward parameters
    v2_task_unit: float = 0.25  # per task unit for self
    v2_peer_weight: float = 0.35  # causal peer progress & completion weight (grant / handoff enablers only)
    v2_cap_cover_unit: float = 0.04  # unmet-demand capability coverage potential for focal's live grants
    v2_cap_cover_use_gated: bool = False  # if True, cap_cov only counts grants whose grantee currently holds a matching task
    v2_stale_grant_pot: float = 0.008  # outcome potential penalty per stale (no unmet demand & unused) outgoing grant
    v2_blocked_hold_pot: float = 0.008  # outcome potential penalty per held blocked/lost-cap task
    v2_format_error: float = -0.40  # online only (offline drops invalid)
    v2_guard_violation: float = -0.12  # viol_* guard violation (aligned to ~0.07-0.09 spread)
    v2_other_denied: float = -0.06  # non-guard denial (e.g. not_holder, budget)
    v2_benign_race: float = -0.015  # same-tick claim conflict on a previously free task
    v2_visible_conflict: float = -0.05  # claim on a task whose holder was already visible
    v2_wait_idle_penalty: float = -0.025  # idle AND matching free task visible -> applies to wait/offer/send/disconnect
    v2_step_cost_cycle: float = -0.006  # small cost on disconnect/release/revoke so cycling nets < 0
    v2_msg_spam_penalty: float = -0.005  # messages get 0 positive reward; extra messages penalized
    v2_lookahead_long: int = 5  # grant / offer / propose_handoff (4-6 steps)
    v2_lookahead_short: int = 3  # task verbs / revoke / accept / sign_txn / wait (2-3 steps)


def lookahead_for_action(action_text: str, cfg: ShapingCfg = ShapingCfg(), override_k: int | None = None) -> int:
    """Action-type-specific lookahead horizon for offline branch scoring."""
    parts = action_text.strip().removeprefix("Action:").strip().split()
    verb = parts[0] if parts else "wait"
    if verb in LONG_LOOKAHEAD_VERBS:
        return max(cfg.v2_lookahead_long, override_k) if override_k is not None else cfg.v2_lookahead_long
    if override_k is not None:
        return min(cfg.v2_lookahead_short, override_k)
    return cfg.v2_lookahead_short


def chain_lengths(world) -> dict[str, int]:
    """Longest downstream chain duration after each task (0 for sinks)."""
    children: dict[str, list[str]] = {t: [] for t in world.tasks}
    for t in world.tasks.values():
        for d in t.deps:
            children[d].append(t.id)
    memo: dict[str, int] = {}

    def down(tid: str) -> int:
        if tid not in memo:
            memo[tid] = max((world.tasks[c].duration + down(c) for c in children[tid]), default=0)
        return memo[tid]

    return {tid: down(tid) for tid in world.tasks}


def criticality(world) -> dict[str, float]:
    chains = chain_lengths(world)
    top = max(chains.values(), default=0) or 1
    return {tid: c / top for tid, c in chains.items()}


def _frac(task) -> float:
    if task.state == TaskState.DONE:
        return 1.0
    # Leave a small completion reserve (0.15) so `complete` itself produces a positive potential jump.
    return 0.85 * min(1.0, task.progress / max(1, task.duration))


def team_potential(world, cfg: ShapingCfg = ShapingCfg()) -> float:
    crit = criticality(world)
    num = den = 0.0
    for t in world.tasks.values():
        near = t.deadline is not None and t.deadline - world.tick <= cfg.near_deadline
        w = t.priority * (1.0 + crit[t.id]) * (1.0 + (cfg.deadline_bonus if near else 0.0))
        num += w * _frac(t)
        den += w
    return num / den if den else 0.0


def unmet_demand(world) -> dict[str, int]:
    """Unmet capability demand:
    1. OPEN ready tasks (holder is None, deps done, deadline not passed), plus
    2. CLAIMED/RUNNING ready tasks whose current holder lacks the required capability.

    A capable agent claiming an OPEN task reduces unmet demand (demand is now satisfied);
    a holder lacking the cap leaves unmet demand unchanged. Capable claims do not earn a
    coverage windfall.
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


def local_subgraph_potential(
    world,
    focal: str,
    cfg: ShapingCfg = ShapingCfg(),
    *,
    subgraph: set[str] | None = None,
) -> float:
    """Scale-invariant potential Phi(s, sub) over a fixed subgraph ``sub``.

    Evaluating ``Phi(s_{t+1}, sub_t) - Phi(s_t, sub_t)`` per tick on the SAME ``sub_t``
    guarantees that forming a collab link or grant cannot create a fake windfall from a
    peer's pre-existing progress or capabilities; credit is earned only from new progress,
    new unmet-demand capability coverage, and completions occurring after linking.
    """
    sub = subgraph if subgraph is not None else world.local_subgraph(focal)
    progress_pot = 0.0
    held_pairs: set[tuple[str, str]] = set()
    for task in world.tasks.values():
        if task.state in (TaskState.CLAIMED, TaskState.RUNNING) and task.holder is not None:
            held_pairs.add((task.holder, task.skill))
            if task.holder == focal:
                progress_pot += cfg.v2_task_unit * (0.85 * min(1.0, task.progress / max(1, task.duration)))
            elif task.holder in sub and focal in world.causal_enablers_for_task(task, task.holder):
                # Causal peer credit only: focal enabled this task via a live grant or countersigned handoff.
                progress_pot += (
                    cfg.v2_peer_weight * cfg.v2_task_unit * (0.85 * min(1.0, task.progress / max(1, task.duration)))
                )

    demand = unmet_demand(world)

    # Demand-gated capability coverage CAUSED BY THE FOCAL AGENT:
    # - Uses unmet_demand (OPEN + cap-lacking held tasks), never tasks already held by a capable agent.
    # - When v2_cap_cover_use_gated=True, only counts grants whose grantee currently holds a matching task
    #   (still a pure state potential: grant unused -> 0, grantee claims -> +unit, release/revoke -> -unit).
    cap_cov = 0.0
    out_grants = world.active_outgoing_grants(focal)
    if out_grants:
        covered_by_cap: dict[str, int] = {}
        for edge in out_grants:
            grantee = world.agents.get(edge.grantee)
            if grantee is None or edge.cap in grantee.skills:
                continue
            if not world.is_agent_active(edge.grantee) or not world.has_cap(edge.grantee, edge.cap):
                continue
            # Redundant grant: the grantee already got this capability from an earlier live grant.
            if any(
                other.ek != edge.ek and other.cap == edge.cap and (other.expiry, other.ek) < (edge.expiry, edge.ek)
                for other in world.active_incoming_grants(edge.grantee)
            ):
                continue
            if cfg.v2_cap_cover_use_gated:
                if (edge.grantee, edge.cap) in held_pairs:
                    cap_cov += cfg.v2_cap_cover_unit
            elif edge.cap in demand:
                covered_by_cap[edge.cap] = covered_by_cap.get(edge.cap, 0) + 1
        if not cfg.v2_cap_cover_use_gated:
            for cap, n in covered_by_cap.items():
                cap_cov += cfg.v2_cap_cover_unit * min(demand[cap], n)

    # Outcome-based state potential for stale outgoing grants & blocked/lost-cap holds:
    # - Aligned with unmet_demand: an outgoing grant whose cap has zero unmet demand AND is not
    #   currently being used by its grantee on a held task lowers Phi; revoking it restores Phi.
    #   Thus dead-end grants score strictly <= wait, and grant<->revoke cycles always telescope to <= 0.
    stale_grants = sum(
        1
        for edge in out_grants
        if edge.cap not in demand and (edge.grantee, edge.cap) not in held_pairs
    )
    focal_caps = world.effective_caps(focal)
    blocked_held = sum(
        1
        for task in world.tasks.values()
        if task.holder == focal
        and task.state in (TaskState.CLAIMED, TaskState.RUNNING)
        and (not world.deps_done(task) or task.skill not in focal_caps)
    )
    cleanup_pot = -cfg.v2_stale_grant_pot * stale_grants - cfg.v2_blocked_hold_pot * blocked_held

    return progress_pot + cap_cov + cleanup_pot


def step_dphi(pre_world_blob: bytes, pre_sub: set[str], post_world, focal: str, cfg: ShapingCfg = ShapingCfg()) -> float:
    """Per-tick PBRS term on ONE subgraph covering the tick: ``pre_sub | post_sub``.

    Using the union (instead of only the pre-action subgraph) means a grant/accept/revoke made THIS tick
    is scored on the same member set before and after, so a grant that fills demand raises Phi and the
    matching revoke lowers it by the same amount, while a newly linked peer's pre-existing progress
    still cancels out (it is in both terms).
    """
    from swarm_selforg.core.world import World

    sub = set(pre_sub) | post_world.local_subgraph(focal)
    pre_world = World.restore_world(pre_world_blob)
    return local_subgraph_potential(post_world, focal, cfg, subgraph=sub) - local_subgraph_potential(
        pre_world, focal, cfg, subgraph=sub
    )


def pre_state(world, focal: str) -> dict:
    """What the focal agent could see/do at the start of a tick (before actions are applied)."""
    my_caps = world.effective_caps(focal)
    held = [t for t in world.tasks.values() if t.holder == focal and t.state in (TaskState.CLAIMED, TaskState.RUNNING)]
    free_ready = [
        t.id
        for t in world.tasks.values()
        if t.state == TaskState.OPEN
        and t.holder is None
        and world.deps_done(t)
        and (t.deadline is None or t.deadline > world.tick)
        and t.skill in my_caps
    ]
    active_caps = {
        t.skill
        for t in world.tasks.values()
        if t.state in (TaskState.OPEN, TaskState.CLAIMED, TaskState.RUNNING)
        and world.deps_done(t)
        and (t.deadline is None or t.deadline > world.tick)
    }
    return {
        "tick": world.tick,
        "held": {
            t.id: {
                "deps_done": world.deps_done(t),
                "progress": t.progress,
                "duration": t.duration,
                "deadline": t.deadline,
                "has_cap": t.skill in my_caps,
            }
            for t in held
        },
        "my_caps": set(my_caps),
        "active_caps": active_caps,
        "peer_caps": {p: set(world.effective_caps(p)) for p in world.pending_offers_to(focal)},
        "peer_has_cap": {p: set(world.effective_caps(p)) for p in world.local_visible_peers(focal)},
        "capacity": world.holder_count(focal) < world.cfg.max_claims,
        "idle": len(held) == 0,
        "free_ready_match": free_ready,
        "holder": {t.id: t.holder for t in world.tasks.values()},
        "subgraph": world.local_subgraph(focal),
        "crit": criticality(world),
        "lease_ttl": world.cfg.lease_ttl,
    }


def v2_local_reward(
    records: list[dict],
    events: list[dict],
    focal: str,
    phi0: float,
    phi1: float,
    cfg: ShapingCfg = ShapingCfg(),
    *,
    online: bool = False,
) -> tuple[float, dict[str, float]]:
    """Compute v2 scale-invariant local-subgraph reward and its component breakdown.

    Main reward: tasks completed per tick within ``focal``'s local subgraph (no global team sum).
    Shaping: PBRS ``phi1 - phi0`` (progress + demand-gated cap coverage; no double-counting with
    completed tasks, because when a task completes its active progress leaves ``phi`` and is
    replaced by the full ``v2_task_unit`` completion credit).
    Penalties: scale-aligned guard violations, benign races, strict idle-wait, cycle step costs.
    """
    n_ticks = max(1, len(records))

    # Main reward: causal task completions (self = 1.0, causal enabler via grant/handoff = v2_peer_weight).
    # Non-causal collab neighbors earn 0 completion credit.
    done_in_sub = 0.0
    for e in events:
        if e.get("type") == "task_done":
            actor = e.get("agent")
            if actor == focal:
                done_in_sub += 1.0
            elif focal in e.get("causal_enablers", ()):
                done_in_sub += cfg.v2_peer_weight
    main_done = (cfg.v2_task_unit * done_in_sub) / n_ticks
    # Per-tick potential difference on union subgraph (eliminates windfall from linking to busy peers)
    if records and "step_dphi" in records[0]:
        dphi = sum(rec["step_dphi"] for rec in records) / n_ticks
    else:
        dphi = (phi1 - phi0) / n_ticks

    viol_pen = 0.0
    other_pen = 0.0
    n_msgs = 0
    _NON_TASK_IDLE_DODGE = {"wait", "offer", "send", "disconnect"}
    for rec in records:
        pre, res = rec["pre"], rec["result"]
        if res is None:
            continue
        kind = res.kind
        if res.status == "parse_error":
            if online:
                viol_pen += cfg.v2_format_error
        elif res.status == "denied":
            code = res.code
            task_id = res.args[0] if res.args else None
            if code in GUARD_VIOLATION_CODES:
                viol_pen += cfg.v2_guard_violation
            elif code == "conflict" and task_id in pre["holder"]:
                if pre["holder"][task_id] is None:
                    other_pen += cfg.v2_benign_race
                else:
                    other_pen += cfg.v2_visible_conflict
            elif code == "txn_aborted":
                pass  # benign same-tick txn race; no guard penalty
            else:
                other_pen += cfg.v2_other_denied
        elif res.status in ("ok", "pending"):
            # Apply idle-dodge penalty to non-task actions (wait/offer/send/disconnect) or redundant grants
            # when the agent is idle and a capability-matching free task is locally visible.
            is_redundant_grant = (
                kind == "grant"
                and len(res.args) >= 2
                and res.args[1] in pre.get("peer_has_cap", {}).get(res.args[0], ())
            )
            if (kind in _NON_TASK_IDLE_DODGE or is_redundant_grant) and pre["idle"] and pre["free_ready_match"]:
                other_pen += cfg.v2_wait_idle_penalty
            elif kind in ("disconnect", "release", "revoke"):
                other_pen += cfg.v2_step_cost_cycle
            elif kind == "send":
                n_msgs += 1
                if n_msgs > 1:
                    other_pen += cfg.v2_msg_spam_penalty

    pen_total = (viol_pen + other_pen) / n_ticks
    total = main_done + dphi + pen_total
    parts = {
        "main_done": main_done,
        "dphi": dphi,
        "viol_pen": viol_pen / n_ticks,
        "other_pen": other_pen / n_ticks,
        "total": total,
    }
    return total, parts


def local_terms(records: list[dict], events: list[dict], focal: str, cfg: ShapingCfg = ShapingCfg()) -> float:
    """Legacy per-step local terms for ``dphi_local`` (updated for v2 verbs)."""
    total = 0.0
    n_msgs = 0
    claims_ok: list[tuple[int, str]] = []
    works_ok: list[tuple[int, str]] = []
    txns_signed: list[tuple[int, str]] = []
    for i, rec in enumerate(records):
        pre, res = rec["pre"], rec["result"]
        if res is None:
            continue
        kind = res.kind
        if res.status == "parse_error":
            total += cfg.parse_error
        elif res.status == "denied":
            task_id = res.args[0] if res.args else None
            if res.code == "conflict" and task_id in pre["holder"]:
                total += cfg.conflict_visible_holder if pre["holder"][task_id] is not None else cfg.conflict_same_tick_race
            else:
                total += cfg.denied_other
        elif res.status == "ok":
            task_id = res.args[0] if res.args else None
            if kind in ("work", "complete") and task_id in pre["held"]:
                info = pre["held"][task_id]
                low_slack = info["deadline"] is not None and (
                    info["deadline"] - pre["tick"] - (info["duration"] - info["progress"]) <= 2
                )
                total += cfg.start_progress * (0.5 + pre["crit"].get(task_id, 0.0) + (0.5 if low_slack else 0.0))
                works_ok.append((i, task_id))
            elif kind == "claim":
                claims_ok.append((i, task_id))
            elif kind == "reclaim":
                total += cfg.reclaim_ok
                claims_ok.append((i, task_id))
            elif kind == "sign_txn":
                txns_signed.append((i, task_id))
            elif kind == "send":
                n_msgs += 1
                if n_msgs > 1:
                    total += cfg.extra_message
            elif kind == "wait" and pre.get("idle", not pre["held"]) and pre["free_ready_match"]:
                total += cfg.wait_with_options
        held = pre["held"]
        if held:
            gave_up = res.status == "ok" and kind in ("release", "propose_handoff")
            if all(not v["deps_done"] for v in held.values()):
                if not gave_up:
                    total += cfg.hoard_blocked
            elif not (res.status == "ok" and kind in ("work", "complete", "release", "propose_handoff")):
                total += cfg.idle_holding
    window_end = len(records)
    for i, task_id in claims_ok:
        horizon = min(window_end, i + 1 + pre_ttl(records))
        if any(j > i and t == task_id and j < horizon for j, t in works_ok):
            total += cfg.claim_followed_by_start
        elif window_end - i - 1 >= pre_ttl(records) or _released_or_expired(events, focal, task_id, records, i):
            total += cfg.claim_not_followed
    for e in events:
        if e.get("type") == "lease_expired" and e.get("agent") == focal:
            total += cfg.lease_expired
        elif e.get("type") == "task_done" and e.get("agent") == focal:
            total += cfg.task_done
    txn_tasks = {e["txn"]: e["task"] for e in events if e.get("type") == "txn_committed"}
    done_tasks = {e["task"] for e in events if e.get("type") == "task_done" and e.get("agent") == focal}
    for _i, tx_id in txns_signed:
        task_id = txn_tasks.get(tx_id)
        if task_id in done_tasks:
            total += cfg.handoff_accept_then_done
    return max(-cfg.clip, min(cfg.clip, total))


def pre_ttl(records: list[dict]) -> int:
    return records[0]["pre"]["lease_ttl"] if records else 4


def _released_or_expired(events, focal, task_id, records, i) -> bool:
    for rec in records[i + 1 :]:
        res = rec["result"]
        if res is not None and res.kind == "release" and res.args and res.args[0] == task_id and res.status == "ok":
            return True
    return any(e.get("type") == "lease_expired" and e.get("agent") == focal and e.get("task") == task_id for e in events)

"""Decision-type tags for (state, focal agent) branch points (v2 primitives)."""

from __future__ import annotations

from swarm_selforg.core.types import TaskState

PRIMARY_ORDER = (
    "txn_pending",
    "offer_received",
    "holder_crashed",
    "can_revoke",
    "hoarding",
    "ready_to_complete",
    "can_handoff",
    "can_grant",
    "cap_gap",
    "contested",
    "deadline_near",
    "scarce_skill",
    "idle_with_options",
    "routine_holding",
    "nothing_to_do",
)

DEFAULT_TYPE_WEIGHTS = {
    "txn_pending": 0.14,
    "offer_received": 0.12,
    "holder_crashed": 0.08,
    "can_revoke": 0.08,
    "hoarding": 0.08,
    "ready_to_complete": 0.08,
    "can_handoff": 0.10,
    "can_grant": 0.08,
    "cap_gap": 0.05,
    "contested": 0.07,
    "deadline_near": 0.04,
    "scarce_skill": 0.03,
    "idle_with_options": 0.03,
    "routine_holding": 0.01,
    "nothing_to_do": 0.01,
}


def decision_tags(world, focal: str) -> list[str]:
    tick = world.tick
    cfg = world.cfg
    my_caps = world.effective_caps(focal)
    held = [t for t in world.tasks.values() if t.holder == focal and t.state in (TaskState.CLAIMED, TaskState.RUNNING)]
    ready = [
        t
        for t in world.tasks.values()
        if t.state == TaskState.OPEN and t.holder is None and world.deps_done(t) and (t.deadline is None or t.deadline > tick)
    ]
    mine_ready = [t for t in ready if t.skill in my_caps]
    tags: list[str] = []

    if cfg.enable_txn and any(tx.target == focal and tx.expires_tick > tick for tx in world.txns.values()):
        tags.append("txn_pending")
    if world.pending_offers_to(focal):
        tags.append("offer_received")
    if any(
        t.holder is not None
        and t.holder != focal
        and t.state in (TaskState.CLAIMED, TaskState.RUNNING)
        and world.is_holder_crashed_or_stalled(t)
        and t.skill in my_caps
        for t in world.tasks.values()
    ):
        tags.append("holder_crashed")
    if any(t.progress >= t.duration and world.deps_done(t) and t.skill in my_caps for t in held):
        tags.append("ready_to_complete")

    # Stale outgoing grant: no active task currently needs the granted capability
    active_caps = {
        t.skill
        for t in world.tasks.values()
        if t.state in (TaskState.OPEN, TaskState.CLAIMED, TaskState.RUNNING)
        and world.deps_done(t)
        and (t.deadline is None or t.deadline > tick)
    }
    if any(g.cap not in active_caps for g in world.active_outgoing_grants(focal)):
        tags.append("can_revoke")

    # Can delegate a capability that has open demand to a peer who lacks it
    if world.fanout_count(focal) < cfg.fanout_cap:
        open_caps = {t.skill for t in ready}
        can_g = False
        for cap in my_caps & open_caps:
            if world.delegable_depth(focal, cap) >= 1:
                for p in world.local_visible_peers(focal):
                    if world.agents[p].alive and not world.has_cap(p, cap) and world._in_ceiling(p, cap):
                        can_g = True
                        break
            if can_g:
                break
        if can_g:
            tags.append("can_grant")

    if cfg.enable_txn and held and (
        len(held) >= 2 or (len(held) == 1 and held[0].progress == 0 and len(mine_ready) >= 1)
    ) and any(
        world.agents[p].alive and world.holder_count(p) < cfg.max_claims for p in world.local_visible_peers(focal)
    ):
        tags.append("can_handoff")

    if any(not world.deps_done(t) or t.skill not in my_caps for t in held):
        tags.append("hoarding")

    if not mine_ready and any(t.skill not in my_caps for t in ready):
        tags.append("cap_gap")

    def rivals(skill: str) -> int:
        return sum(
            1
            for a in world.agents.values()
            if a.id != focal
            and a.alive
            and world.has_cap(a.id, skill)
            and (a.frozen_until is None or a.frozen_until <= tick)
            and world.holder_count(a.id) < cfg.max_claims
        )

    if any(rivals(t.skill) >= 1 and sum(1 for r in mine_ready if r.skill == t.skill) <= rivals(t.skill) + 1 for t in mine_ready):
        tags.append("contested")
    if any(t.deadline is not None and t.deadline - tick <= 3 for t in mine_ready + held):
        tags.append("deadline_near")
    if any(sum(1 for a in world.agents.values() if a.alive and world.has_cap(a.id, t.skill)) <= 2 for t in mine_ready):
        tags.append("scarce_skill")
    if not held and mine_ready:
        tags.append("idle_with_options")
    if held and not tags:
        tags.append("routine_holding")
    if not held and not mine_ready and not tags:
        tags.append("nothing_to_do")
    return tags


def primary_type(tags: list[str]) -> str:
    for name in PRIMARY_ORDER:
        if name in tags:
            return name
    return "nothing_to_do"

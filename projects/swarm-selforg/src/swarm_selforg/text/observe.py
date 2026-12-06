"""Render deterministic, O(1)-bounded local observations (scales to N=1024)."""

from __future__ import annotations

import heapq
from functools import cache

from swarm_selforg.core.rng import stable_hex
from swarm_selforg.core.types import Message, TaskState
from swarm_selforg.core.world import World


@cache
def _stable_int(text: str) -> int:
    return int(stable_hex(text)[:16], 16)


def _dispersion(agent_id: str, task_id: str) -> int:
    x = _stable_int("agent:" + agent_id) ^ (_stable_int("task:" + task_id) * 0x9E3779B97F4A7C15)
    x &= (1 << 64) - 1
    x ^= x >> 29
    x = (x * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    return x ^ (x >> 32)


def _task_short(task, world: World) -> str:
    deadline = "-" if task.deadline is None else str(task.deadline)
    if task.holder is None:
        holder = "free"
    elif world.is_holder_crashed_or_stalled(task):
        holder = f"{task.holder}!"
    else:
        holder = task.holder
    return f"{task.id}({task.skill},dur{task.duration},dl{deadline},p{task.priority},h={holder})"


def _fmt_msg(msg: Message, max_chars: int) -> str:
    return f"{msg.sender}@{msg.tick}:{msg.text[:max_chars]}"


def prepare_observation_context(world: World) -> dict:
    visible_pool = [t for t in world.tasks.values() if t.state in (TaskState.OPEN, TaskState.CLAIMED, TaskState.RUNNING)]
    by_skill: dict[str, list] = {}
    reclaimable: list = []
    mine: dict[str, list] = {aid: [] for aid in world.agents}
    holder_counts: dict[str, int] = {aid: 0 for aid in world.agents}
    for task in sorted(world.tasks.values(), key=lambda x: x.id):
        if task.state in (TaskState.OPEN, TaskState.CLAIMED, TaskState.RUNNING):
            by_skill.setdefault(task.skill, []).append(task)
        if task.holder in mine and task.state in (TaskState.CLAIMED, TaskState.RUNNING):
            mine[task.holder].append(task)
            holder_counts[task.holder] += 1
            if world.is_holder_crashed_or_stalled(task):
                reclaimable.append(task)

    caps_by_agent = {aid: world.effective_caps(aid) for aid in world._agent_ids_sorted}

    blocked_soon = []
    for task in sorted(world.tasks.values(), key=lambda x: x.id):
        if task.state != TaskState.BLOCKED:
            continue
        unfinished = [d for d in task.deps if world.tasks[d].state != TaskState.DONE]
        if len(unfinished) <= 2:
            blocked_soon.append(f"{task.id} needs {','.join(unfinished) if unfinished else 'unlock'}")
        if len(blocked_soon) >= 3:
            break

    txns_by_agent: dict[str, list] = {}
    for tx_id in sorted(world.txns, key=lambda x: int(x[2:])):
        txn = world.txns[tx_id]
        txns_by_agent.setdefault(txn.proposer, []).append(txn)
        txns_by_agent.setdefault(txn.target, []).append(txn)

    return {
        "visible_pool": visible_pool,
        "by_skill": by_skill,
        "reclaimable": reclaimable,
        "total_ready": len(visible_pool),
        "mine": mine,
        "holder_counts": holder_counts,
        "caps_by_agent": caps_by_agent,
        "txns_by_agent": txns_by_agent,
        "blocked_soon": blocked_soon,
        "alive": sum(1 for a in world.agents.values() if a.alive),
        "done": sum(1 for t in world.tasks.values() if t.state == TaskState.DONE),
        "open_count": sum(1 for t in world.tasks.values() if t.state == TaskState.OPEN),
        "expiring": sum(
            1
            for t in world.tasks.values()
            if t.deadline is not None and t.state not in (TaskState.DONE, TaskState.EXPIRED) and t.deadline - world.tick <= 3
        ),
    }


def task_urgency_bucket(task, tick: int) -> int:
    """Coarse urgency bucket so per-agent dispersion spreads tasks within the same urgency tier."""
    if task.deadline is None:
        return 2
    rem = task.deadline - tick
    if rem <= 4:
        return 0
    if rem <= 12:
        return 1
    return 2


def _visible_tasks(world: World, agent_id: str, limit: int, context: dict):
    caps = context["caps_by_agent"][agent_id]
    by_skill = context["by_skill"]
    matching: list = []
    for cap in sorted(caps):
        matching.extend(by_skill.get(cap, ()))
    if len(matching) >= limit:
        rows = matching
    else:
        rows = context["visible_pool"]
        # At very large N, avoid scanning all tasks if non-matching filler is needed
        if len(rows) > max(limit * 8, 64):
            seen = {t.id for t in matching}
            rows = list(matching)
            for t in context["reclaimable"]:
                if t.id not in seen:
                    seen.add(t.id)
                    rows.append(t)
            for t in context["visible_pool"][: max(limit * 4, 32)]:
                if t.id not in seen:
                    seen.add(t.id)
                    rows.append(t)

    tick = world.tick

    def key(task):
        is_free_or_reclaim = 0 if (task.holder is None or world.is_holder_crashed_or_stalled(task)) else 1
        # Coarse urgency bucket + per-agent dispersion so different agents see distinct top-K board windows.
        return (
            0 if task.skill in caps else 1,
            is_free_or_reclaim,
            task_urgency_bucket(task, tick),
            _dispersion(agent_id, task.id),
        )

    return heapq.nsmallest(limit, rows, key=key)


def render_observation(
    world: World,
    agent_id: str,
    *,
    board_k: int | None = None,
    inbox_k: int | None = None,
    peer_k: int | None = None,
    context: dict | None = None,
) -> str:
    agent = world.agents[agent_id]
    board_k = world.cfg.obs_board_k if board_k is None else board_k
    inbox_k = world.cfg.obs_inbox_k if inbox_k is None else inbox_k
    peer_k = world.cfg.obs_peer_k if peer_k is None else peer_k
    context = context or prepare_observation_context(world)

    status = "alive" if agent.alive else "down"
    if agent.frozen_until is not None and agent.frozen_until > world.tick:
        status = "frozen"

    my_caps = sorted(context["caps_by_agent"][agent_id])
    cap_bits = []
    for cap in my_caps:
        dk = world.delegable_depth(agent_id, cap)
        cap_bits.append(f"{cap}(d{dk})" if dk > 0 else cap)
    fanout = world.fanout_count(agent_id)
    lines = [
        (
            f"[tick {world.tick}/{world.max_ticks}] you={agent_id} inc={agent.inc} "
            f"caps={','.join(cap_bits) if cap_bits else 'none'} fanout={fanout}/{world.cfg.fanout_cap} status={status}"
        )
    ]

    mine = context["mine"].get(agent_id, [])
    if mine:
        bits = []
        for task in mine:
            ready_mark = " READY_COMPLETE" if task.progress >= task.duration else ""
            bits.append(f"{task.id}({task.skill}) {task.state.value} {task.progress}/{task.duration}{ready_mark}")
        lines.append("[your tasks] " + " | ".join(bits))
    else:
        lines.append("[your tasks] none")

    # Collab links & incoming offers
    collab = sorted(world.collab_neighbors(agent_id))
    offers_in = world.pending_offers_to(agent_id)
    collab_str = ",".join(collab) if collab else "none"
    offers_str = ",".join(offers_in) if offers_in else "none"
    lines.append(f"[collab] peers={collab_str} offers_in={offers_str}")

    # Active grants (bounded)
    out_g = world.active_outgoing_grants(agent_id)[: world.cfg.obs_grant_k]
    in_g = world.active_incoming_grants(agent_id)[: world.cfg.obs_grant_k]
    if out_g or in_g:
        g_bits = [f"out:{e.grantee}:{e.cap}(d{int(e.delegable)},k{e.k},exp{e.expiry})" for e in out_g]
        g_bits += [f"in:{e.grantor}:{e.cap}(d{int(e.delegable)},k{e.k},exp{e.expiry})" for e in in_g]
        lines.append("[grants] " + " ".join(g_bits))
    else:
        lines.append("[grants] none")

    # Pending 2-party countersigned handoff transactions
    my_txns = context["txns_by_agent"].get(agent_id, [])
    if world.cfg.enable_txn and my_txns:
        t_bits = [
            f"{tx.id}(from={tx.proposer},to={tx.target},task={tx.task},cap={tx.cap},exp={tx.expires_tick})"
            for tx in my_txns[:4]
        ]
        lines.append("[txns] " + " | ".join(t_bits))

    # Local peer capability summary (Loxeon v1.6 local capability lookup, top-K bounded)
    if peer_k > 0:
        local_peers = world.local_visible_peers(agent_id, limit=peer_k)[:peer_k]
        if local_peers:
            p_bits = []
            for pid in local_peers:
                pcaps = ",".join(sorted(context["caps_by_agent"][pid])) or "-"
                pfree = "free" if context["holder_counts"].get(pid, 0) < world.cfg.max_claims else "busy"
                pdown = ",down" if not world.agents[pid].alive else ""
                p_bits.append(f"{pid}({pcaps},{pfree}{pdown})")
            lines.append("[peers: local] " + " ".join(p_bits))
        else:
            lines.append("[peers: local] none")

    results = world.last_results.get(agent_id, [])
    if results:
        bits = []
        for result in results[-4:]:
            arg0 = f" {result.args[0]}" if result.args else ""
            detail = f" {result.code}" if result.code else ""
            hint = f" ({result.hint})" if result.status != "ok" and result.hint else ""
            bits.append(f"{result.kind}{arg0}: {result.status}{detail}{hint}")
        lines.append("[last results] " + " | ".join(bits))
    else:
        lines.append("[last results] none")

    visible = _visible_tasks(world, agent_id, board_k, context)
    if visible:
        more = max(0, context["total_ready"] - len(visible))
        suffix = f" ...(+{more} more)" if more else ""
        lines.append("[board: ready, visible] " + " ".join(_task_short(t, world) for t in visible) + suffix)
    else:
        lines.append("[board: ready, visible] none")

    lines.append("[board: blocked soon] " + (" | ".join(context["blocked_soon"]) if context["blocked_soon"] else "none"))

    inbox = agent.inbox[-inbox_k:] if inbox_k > 0 else []
    lines.append("[inbox] " + (" | ".join(_fmt_msg(m, world.cfg.msg_max_chars) for m in inbox) if inbox else "none"))
    lines.append(
        f"[team] alive={context['alive']}/{len(world.agents)} done={context['done']}/{len(world.tasks)} "
        f"open={context['open_count']} expiring_soon={context['expiring']}"
    )
    lines.append("Action:")

    text = "\n".join(lines)
    while len(text) / 3.5 > 900 and board_k > 0:
        board_k -= 1
        text = render_observation(world, agent_id, board_k=board_k, inbox_k=inbox_k, peer_k=peer_k, context=context)
    while len(text) / 3.5 > 900 and peer_k > 0:
        peer_k -= 1
        text = render_observation(world, agent_id, board_k=board_k, inbox_k=inbox_k, peer_k=peer_k, context=context)
    while len(text) / 3.5 > 900 and inbox_k > 0:
        inbox_k -= 1
        text = render_observation(world, agent_id, board_k=board_k, inbox_k=inbox_k, peer_k=peer_k, context=context)
    return text


def render_global_observation(world: World) -> str:
    tasks = " ".join(_task_short(t, world) for t in sorted(world.tasks.values(), key=lambda x: x.id))
    agents = " ".join(
        f"{a.id}(caps={','.join(sorted(world.effective_caps(a.id)))},alive={int(a.alive)},inc={a.inc})"
        for a in sorted(world.agents.values(), key=lambda x: x.id)
    )
    return f"[tick {world.tick}/{world.max_ticks}] GLOBAL\n[tasks] {tasks}\n[agents] {agents}\nAction:"

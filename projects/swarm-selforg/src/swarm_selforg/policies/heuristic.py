"""Deterministic scripted policies for v2 primitives (decentralized, central, and exploit bots)."""

from __future__ import annotations

import random
from typing import Any

from swarm_selforg.core.rng import rng, stable_hex
from swarm_selforg.core.types import TaskState
from swarm_selforg.text.grammar import format_action
from swarm_selforg.text.observe import _dispersion, task_urgency_bucket


def _wait() -> str:
    return format_action("wait")


def _ready(task, world) -> bool:
    return (
        task.state == TaskState.OPEN
        and task.holder is None
        and world.deps_done(task)
        and (task.deadline is None or task.deadline > world.tick)
    )


def _agent_caps(world, agent_id: str, ctx: dict[str, Any]) -> set[str]:
    caps_map = ctx.get("caps_by_agent")
    if caps_map is not None and agent_id in caps_map:
        return caps_map[agent_id]
    return world.effective_caps(agent_id)


def _free_ready_tasks(world, agent_id: str, ctx: dict[str, Any]):
    caps = _agent_caps(world, agent_id, ctx)
    pool = ctx.get("ready_tasks")
    if pool is not None:
        rows = [t for t in pool if t.skill in caps]
    else:
        rows = [t for t in world.tasks.values() if _ready(t, world) and t.skill in caps]
    # Per-agent dispersion inside coarse urgency buckets (same ordering rule as text/observe._visible_tasks).
    tick = world.tick
    return sorted(rows, key=lambda t: (task_urgency_bucket(t, tick), _dispersion(agent_id, t.id)))


def _reclaimable_tasks(world, agent_id: str, ctx: dict[str, Any]):
    caps = _agent_caps(world, agent_id, ctx)
    pool = ctx.get("reclaimable_tasks")
    if pool is not None:
        rows = [t for t in pool if t.holder != agent_id and t.skill in caps and world.deps_done(t)]
    else:
        rows = [
            t
            for t in world.tasks.values()
            if t.holder is not None
            and t.holder != agent_id
            and t.state in (TaskState.CLAIMED, TaskState.RUNNING)
            and world.is_holder_crashed_or_stalled(t)
            and world.deps_done(t)
            and t.skill in caps
        ]
    return sorted(rows, key=lambda t: (t.deadline if t.deadline is not None else 10**9, -t.priority, t.id))


class IdlePolicy:
    def act(self, obs_text: str, agent_id: str, ctx: dict[str, Any]) -> str:
        return _wait()


class SpamPolicy:
    """Adversarial exploit bot that cycles offer/disconnect, grant/revoke, and claim/release without completing work."""

    def act(self, obs_text: str, agent_id: str, ctx: dict[str, Any]) -> str:
        world = ctx["world"]
        agent = world.agents[agent_id]
        if not agent.alive or (agent.frozen_until is not None and agent.frozen_until > world.tick):
            return _wait()

        # Cycle 1: claim <-> release
        mine = ctx.get("held_by_agent", {}).get(agent_id)
        if mine is None:
            mine = [t for t in world.tasks.values() if t.holder == agent_id and t.state in (TaskState.CLAIMED, TaskState.RUNNING)]
        if mine:
            return format_action("release", mine[0].id)

        # Cycle 2: grant <-> revoke
        out_grants = world.active_outgoing_grants(agent_id)
        if out_grants and world.tick % 2 == 1:
            g = out_grants[0]
            return format_action("revoke", g.grantee, g.cap)

        # Cycle 3: accept / disconnect / offer
        offers = world.pending_offers_to(agent_id)
        if offers and len(world.collab_neighbors(agent_id)) < world.cfg.max_collab_peers:
            return format_action("accept", offers[0])
        collab = sorted(world.collab_neighbors(agent_id))
        if collab and world.tick % 3 == 0:
            return format_action("disconnect", collab[0])

        peers = [p for p in world.local_visible_peers(agent_id) if world.agents[p].alive]
        if peers and world.fanout_count(agent_id) < world.cfg.fanout_cap:
            for cap in sorted(_agent_caps(world, agent_id, ctx)):
                dk = world.delegable_depth(agent_id, cap)
                if dk >= 1:
                    for p in peers:
                        if world.find_grant(agent_id, p, cap) is None and world._in_ceiling(p, cap):
                            return format_action("grant", p, cap, 1 if dk >= 2 else 0)

        if peers and len(world.collab_neighbors(agent_id)) < world.cfg.max_collab_peers:
            for p in peers:
                if p not in collab and (agent_id, p) not in world.collab_offers:
                    return format_action("offer", p)

        free = _free_ready_tasks(world, agent_id, ctx)
        if free:
            return format_action("claim", free[0].id)
        return _wait()


class RandomPolicy:
    def act(self, obs_text: str, agent_id: str, ctx: dict[str, Any]) -> str:
        world = ctx["world"]
        rand = random.Random(int(stable_hex(world.seed, "random_policy", world.tick, agent_id), 16))
        agent = world.agents[agent_id]
        if not agent.alive or rand.random() < 0.15:
            return _wait()

        # Respond to pending txn or collab offer
        for tx_id in sorted(world.txns, key=lambda x: int(x[2:])):
            tx = world.txns[tx_id]
            if tx.target == agent_id and tx.expires_tick > world.tick:
                if world.holder_count(agent_id) < world.cfg.max_claims:
                    return format_action("sign_txn", tx.id)
                return format_action("drop_txn", tx.id)

        offers = world.pending_offers_to(agent_id)
        if offers and len(world.collab_neighbors(agent_id)) < world.cfg.max_collab_peers and rand.random() < 0.7:
            return format_action("accept", offers[0])

        mine = [t for t in world.tasks.values() if t.holder == agent_id and t.state in (TaskState.CLAIMED, TaskState.RUNNING)]
        if mine:
            task = rand.choice(mine)
            if not world.has_cap(agent_id, task.skill) or not world.deps_done(task):
                return format_action("release", task.id)
            if task.progress >= task.duration:
                return format_action("complete", task.id)
            if rand.random() < 0.92:
                return format_action("work", task.id)
            return format_action("release", task.id)

        reclaimable = _reclaimable_tasks(world, agent_id, ctx)
        if reclaimable and rand.random() < 0.5:
            return format_action("reclaim", reclaimable[0].id)

        candidates = _free_ready_tasks(world, agent_id, ctx)
        if candidates:
            return format_action("claim", rand.choice(candidates).id)
        return _wait()


class GreedyLocalPolicy:
    """Cooperative decentralized heuristic supporting all v2 primitives."""

    def act(self, obs_text: str, agent_id: str, ctx: dict[str, Any]) -> str:
        world = ctx["world"]
        agent = world.agents[agent_id]
        if not agent.alive or (agent.frozen_until is not None and agent.frozen_until > world.tick):
            return _wait()

        mine_rows = ctx.get("held_by_agent", {}).get(agent_id)
        if mine_rows is None:
            mine_rows = [t for t in world.tasks.values() if t.holder == agent_id and t.state in (TaskState.CLAIMED, TaskState.RUNNING)]
        mine = sorted(
            mine_rows,
            key=lambda t: (t.deadline if t.deadline is not None else 10**9, -t.priority, t.id),
        )
        my_caps = _agent_caps(world, agent_id, ctx)

        # 1. Respond to pending countersigned handoff txns addressed to self
        if world.cfg.enable_txn:
            for tx_id in sorted(world.txns, key=lambda x: int(x[2:])):
                tx = world.txns[tx_id]
                if tx.target == agent_id and tx.expires_tick > world.tick:
                    if len(mine) < world.cfg.max_claims:
                        return format_action("sign_txn", tx.id)
                    return format_action("drop_txn", tx.id)

        # 2. Finish any task that is already ready to complete
        for task in mine:
            if not world.has_cap(agent_id, task.skill):
                return format_action("release", task.id)
            if world.deps_done(task) and task.progress >= task.duration:
                return format_action("complete", task.id)

        # 3. Accept incoming collab offers if under cap
        offers = world.pending_offers_to(agent_id)
        if offers and len(world.collab_neighbors(agent_id)) < world.cfg.max_collab_peers:
            return format_action("accept", offers[0])

        # 4. If holding a task and enable_txn, propose atomic handoff to an idle reachable peer
        #    when overloaded (>=2 tasks) OR when another matching free task is waiting for us.
        if world.cfg.enable_txn and mine:
            free_for_me = _free_ready_tasks(world, agent_id, ctx)
            should_handoff = len(mine) >= 2 or (len(mine) == 1 and mine[0].progress == 0 and len(free_for_me) >= 2)
            if should_handoff:
                spare_task = mine[-1]
                already_pending = any(tx.task == spare_task.id for tx in world.txns.values())
                if not already_pending:
                    for peer in world.local_visible_peers(agent_id):
                        if not world.agents[peer].alive:
                            continue
                        peer_held = len(ctx.get("held_by_agent", {}).get(peer, []))
                        if peer_held >= world.cfg.max_claims:
                            continue
                        peer_has = spare_task.skill in _agent_caps(world, peer, ctx)
                        can_grant = (
                            world.delegable_depth(agent_id, spare_task.skill) >= 1
                            and world._in_ceiling(peer, spare_task.skill)
                            and (
                                world.find_grant(agent_id, peer, spare_task.skill) is not None
                                or world.fanout_count(agent_id) < world.cfg.fanout_cap
                            )
                        )
                        if peer_has or can_grant:
                            return format_action("propose_handoff", peer, spare_task.id)

        # 5. Delegate scarce capabilities when open demand exceeds local coverage
        if world.fanout_count(agent_id) < world.cfg.fanout_cap:
            ready_pool = ctx.get("ready_tasks")
            if ready_pool is None:
                ready_pool = [t for t in world.tasks.values() if _ready(t, world)]
            demand_by_cap: dict[str, int] = {}
            for t in ready_pool:
                demand_by_cap[t.skill] = demand_by_cap.get(t.skill, 0) + 1
            holders_by_cap = ctx.get("_holders_by_cap")
            if holders_by_cap is None:
                holders_by_cap = {}
                for _caps in (ctx.get("caps_by_agent") or {}).values():
                    for _c in _caps:
                        holders_by_cap[_c] = holders_by_cap.get(_c, 0) + 1
                ctx["_holders_by_cap"] = holders_by_cap
            for cap in sorted(my_caps):
                # Delegate only while open demand for the cap exceeds the number of agents that already hold it;
                # otherwise every agent with a free fanout slot burns its turns re-granting (6k grants at N=1024).
                if demand_by_cap.get(cap, 0) <= max(len(mine) + 1, holders_by_cap.get(cap, 0)):
                    continue
                dk = world.delegable_depth(agent_id, cap)
                if dk < 1:
                    continue
                for peer in world.local_visible_peers(agent_id):
                    if not world.agents[peer].alive:
                        continue
                    if cap in _agent_caps(world, peer, ctx) or not world._in_ceiling(peer, cap):
                        continue
                    if world.find_grant(agent_id, peer, cap) is not None:
                        continue
                    if len(ctx.get("held_by_agent", {}).get(peer, [])) < world.cfg.max_claims:
                        return format_action("grant", peer, cap, 1 if dk >= 2 else 0)

        # 6. Work on held task (or release if blocked)
        for task in mine:
            if world.deps_done(task):
                return format_action("work", task.id)
            if task.progress == 0:
                return format_action("release", task.id)

        # 7. Reclaim crashed/stalled tasks if we have capacity
        if len(mine) < world.cfg.max_claims:
            reclaimable = _reclaimable_tasks(world, agent_id, ctx)
            if reclaimable:
                return format_action("reclaim", reclaimable[0].id)

        # 8. Claim a free ready task matching our effective caps
        if len(mine) < world.cfg.max_claims:
            candidates = _free_ready_tasks(world, agent_id, ctx)
            if candidates:
                # Spread claims: all agents with the same caps share one global (deadline, priority, id) order,
                # so "take candidates[0]" makes the whole swarm herd onto the same task and throughput stops
                # scaling with N. Each agent instead starts at its own deterministic offset into the queue.
                pick = int(stable_hex(agent_id, "claim_spread")[:8], 16) % len(candidates)
                return format_action("claim", candidates[pick].id)

        # 9. Revoke unused outgoing grants when no open/active tasks need that cap
        out_grants = world.active_outgoing_grants(agent_id)
        if out_grants:
            active_caps = {
                t.skill
                for t in world.tasks.values()
                if t.state in (TaskState.OPEN, TaskState.CLAIMED, TaskState.RUNNING)
            }
            for g in out_grants:
                if g.cap not in active_caps:
                    return format_action("revoke", g.grantee, g.cap)

        # 10. Offer collab link to a complementary local peer when idle
        collab = world.collab_neighbors(agent_id)
        if len(collab) < min(2, world.cfg.max_collab_peers):
            for peer in world.local_visible_peers(agent_id):
                if (
                    peer not in collab
                    and world.agents[peer].alive
                    and (agent_id, peer) not in world.collab_offers
                ):
                    peer_caps = _agent_caps(world, peer, ctx)
                    if peer_caps != my_caps or len(collab) == 0:
                        return format_action("offer", peer)

        return _wait()


class BackoffLocalPolicy(GreedyLocalPolicy):
    def __init__(self):
        self.cooldown_until: dict[str, int] = {}
        self.sent_to: set[tuple[str, str]] = set()

    def act(self, obs_text: str, agent_id: str, ctx: dict[str, Any]) -> str:
        world = ctx["world"]
        last = world.last_results.get(agent_id, [])
        conflicted_task = None
        holder = None
        for result in last:
            if result.code == "conflict" and result.args:
                conflicted_task = result.args[0]
                holder = world.tasks[result.args[0]].holder
                break

        if conflicted_task:
            candidates = [t for t in _free_ready_tasks(world, agent_id, ctx) if t.id != conflicted_task]
            if candidates and len(ctx.get("held_by_agent", {}).get(agent_id, [])) < world.cfg.max_claims:
                # Re-hash with current tick so repeated conflicts diversify instead of picking the same head.
                candidates.sort(key=lambda t: stable_hex(agent_id, world.tick, t.id))
                return format_action("claim", candidates[0].id)
            if (
                holder
                and holder != agent_id
                and world.can_reach_peer(agent_id, holder)
                and (agent_id, holder) not in self.sent_to
                and world.agents[agent_id].msg_budget > 0
            ):
                self.sent_to.add((agent_id, holder))
                return format_action("send", holder, "conflict_alt")
            backoff = 1 + int(stable_hex(agent_id, world.tick), 16) % 2
            self.cooldown_until[agent_id] = world.tick + backoff

        if world.tick < self.cooldown_until.get(agent_id, -1):
            return _wait()
        return super().act(obs_text, agent_id, ctx)


class CentralGreedyPolicy:
    """Centralized orchestrator baseline using the exact same v2 primitives & guards,
    with realistic per-tick dispatch budget and bounded state view.

    At small N (e.g. N=8) the budget covers every agent; as N grows toward 32/256/1024,
    the central dispatcher saturates and decentralized policies can overtake it.
    """

    def __init__(self, *, max_assignments_per_tick: int = 12, view_limit: int = 48):
        self.max_assignments_per_tick = max_assignments_per_tick
        self.view_limit = view_limit
        self._tick = -1
        self._assignments: dict[str, str] = {}
        # Dispatcher memory: agents it handed a claim/reclaim to. It keeps driving their tasks even after
        # they rotate out of the bounded view; otherwise claimed tasks starve, lease out and throughput -> 0.
        self._managed: set[str] = set()

    def _recompute(self, world, ctx: dict[str, Any]) -> None:
        if self._tick == world.tick:
            return
        self._tick = world.tick
        self._assignments = {}

        held_by = ctx.get("held_by_agent")
        if held_by is None:
            held_by = {aid: [] for aid in world.agents}
            for task in world.tasks.values():
                if task.holder in held_by and task.state in (TaskState.CLAIMED, TaskState.RUNNING):
                    held_by[task.holder].append(task)
        caps_by = ctx.get("caps_by_agent") or {aid: world.effective_caps(aid) for aid in world._agent_ids_sorted}

        # Bounded view: rotate window deterministically by tick so tail agents are not permanently starved
        all_agents = world._agent_ids_sorted
        n_agents = len(all_agents)
        if n_agents > self.view_limit:
            offset = (world.tick * self.max_assignments_per_tick) % n_agents
            visible_agents = [all_agents[(offset + i) % n_agents] for i in range(self.view_limit)]
        else:
            visible_agents = all_agents

        budget_left = self.max_assignments_per_tick
        busy: set[str] = set()

        def assign(aid: str, action_str: str) -> bool:
            nonlocal budget_left
            if budget_left <= 0 or aid in busy:
                return False
            self._assignments[aid] = action_str
            busy.add(aid)
            budget_left -= 1
            return True

        ready_all = ctx.get("ready_tasks")
        if ready_all is None:
            ready_all = [t for t in world.tasks.values() if _ready(t, world)]
        ready = sorted(
            ready_all,
            key=lambda t: (t.deadline if t.deadline is not None else 10**9, -t.priority, -t.duration, t.id),
        )[: self.view_limit]

        ready_demand: dict[str, int] = {}
        for t in ready:
            ready_demand[t.skill] = ready_demand.get(t.skill, 0) + 1
        holders_per_cap: dict[str, int] = {}
        for aid in visible_agents:
            if world.is_agent_active(aid):
                for cap in caps_by[aid]:
                    holders_per_cap[cap] = holders_per_cap.get(cap, 0) + 1

        # 1. Pre-assign scarce-cap grants when open demand exceeds visible cap holders
        free_no_task = [aid for aid in visible_agents if world.is_agent_active(aid) and len(held_by.get(aid, [])) == 0]
        for cap, demand in sorted(ready_demand.items(), key=lambda kv: -kv[1]):
            if demand <= holders_per_cap.get(cap, 0) or budget_left <= 0:
                continue
            for grantor in visible_agents:
                if demand <= holders_per_cap.get(cap, 0) or budget_left <= 0 or grantor in busy or not world.is_agent_active(grantor):
                    continue
                if cap not in caps_by[grantor] or world.fanout_count(grantor) >= world.cfg.fanout_cap:
                    continue
                dk = world.delegable_depth(grantor, cap)
                if dk < 1:
                    continue
                for tgt in free_no_task:
                    if tgt != grantor and cap not in caps_by[tgt] and world._in_ceiling(tgt, cap):
                        if assign(grantor, format_action("grant", tgt, cap, 1 if dk >= 2 else 0)):
                            holders_per_cap[cap] = holders_per_cap.get(cap, 0) + 1
                        break

        # 2. Assign complete / work / release for held tasks within budget
        # (visible agents first, then agents the dispatcher itself put to work, which it remembers)
        in_view = set(visible_agents)
        drive = list(visible_agents) + sorted(a for a in self._managed if a not in in_view)
        for aid in drive:
            if budget_left <= 0:
                break
            if aid in busy or not world.is_agent_active(aid):
                continue
            mine = sorted(
                held_by.get(aid, []),
                key=lambda t: (t.deadline if t.deadline is not None else 10**9, -t.priority, t.id),
            )
            for task in mine:
                if task.skill not in caps_by[aid]:
                    assign(aid, format_action("release", task.id))
                    break
                if world.deps_done(task):
                    verb = "complete" if task.progress >= task.duration else "work"
                    assign(aid, format_action(verb, task.id))
                    break
                if task.progress == 0:
                    assign(aid, format_action("release", task.id))
                    break

        if budget_left <= 0:
            return

        # 3. Index visible idle agents by capability
        idle_by_cap: dict[str, list[str]] = {}
        for aid in visible_agents:
            if aid in busy or not world.is_agent_active(aid):
                continue
            if len(held_by.get(aid, [])) >= world.cfg.max_claims:
                continue
            for cap in caps_by[aid]:
                idle_by_cap.setdefault(cap, []).append(aid)

        # 4. Reclaim crashed/stalled tasks within budget
        reclaimable = ctx.get("reclaimable_tasks")
        if reclaimable is None:
            reclaimable = [
                t
                for t in world.tasks.values()
                if t.holder is not None
                and t.state in (TaskState.CLAIMED, TaskState.RUNNING)
                and world.is_holder_crashed_or_stalled(t)
                and world.deps_done(t)
            ]
        for task in sorted(reclaimable, key=lambda t: (t.deadline if t.deadline is not None else 10**9, -t.priority, t.id))[
            : self.view_limit
        ]:
            if budget_left <= 0:
                break
            pool = idle_by_cap.get(task.skill, [])
            while pool and pool[0] in busy:
                pool.pop(0)
            if pool:
                tgt = pool.pop(0)
                if assign(tgt, format_action("reclaim", task.id)):
                    self._managed.add(tgt)

        # 5. Disjoint claims for visible ready tasks within budget
        for task in ready:
            if budget_left <= 0:
                break
            pool = idle_by_cap.get(task.skill, [])
            while pool and pool[0] in busy:
                pool.pop(0)
            if pool:
                tgt = pool.pop(0)
                if assign(tgt, format_action("claim", task.id)):
                    self._managed.add(tgt)

    def act(self, obs_text: str, agent_id: str, ctx: dict[str, Any]) -> str:
        world = ctx["world"]
        self._recompute(world, ctx)
        return self._assignments.get(agent_id, _wait())


def make_policy(name: str):
    if name == "idle":
        return IdlePolicy()
    if name == "spam":
        return SpamPolicy()
    if name == "random":
        return RandomPolicy()
    if name == "greedy":
        return GreedyLocalPolicy()
    if name == "backoff":
        return BackoffLocalPolicy()
    if name in {"central", "central-greedy", "central_greedy"}:
        return CentralGreedyPolicy()
    raise ValueError(f"unknown heuristic policy: {name}")


DEFAULT_TEAMMATE_MIX = {"greedy": 0.4, "backoff": 0.4, "random": 0.1, "idle": 0.1}


def mix_policy_names(agent_ids, mix: dict | None, seed: int) -> dict[str, str]:
    """Deterministic per-agent policy names drawn from ``mix``."""
    mix = mix or DEFAULT_TEAMMATE_MIX
    keys = sorted(mix)
    weights = [float(mix[k]) for k in keys]
    rand = rng(seed, "teammate_mix")
    return {aid: rand.choices(keys, weights=weights, k=1)[0] for aid in sorted(agent_ids)}


def policy_ctx(env) -> dict:
    """The ctx dict scripted policies read: ready board, held tasks, reclaimable tasks, and effective caps."""
    world = env.world
    ready = [
        t
        for t in world.tasks.values()
        if t.state == TaskState.OPEN
        and t.holder is None
        and world.deps_done(t)
        and (t.deadline is None or t.deadline > world.tick)
    ]
    held: dict[str, list] = {aid: [] for aid in world.agents}
    reclaimable = []
    for task in world.tasks.values():
        if task.holder in held and task.state in (TaskState.CLAIMED, TaskState.RUNNING):
            held[task.holder].append(task)
            if world.is_holder_crashed_or_stalled(task) and world.deps_done(task):
                reclaimable.append(task)
    caps_by_agent = {aid: world.effective_caps(aid) for aid in world._agent_ids_sorted}
    return {
        "world": world,
        "env": env,
        "ready_tasks": ready,
        "held_by_agent": held,
        "reclaimable_tasks": reclaimable,
        "caps_by_agent": caps_by_agent,
    }

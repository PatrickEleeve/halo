"""Deterministic single-sequencer tick execution.

Simplified pure-Python implementation following Loxeon v1.6 semantics.
"""

from __future__ import annotations

import json

from .rng import order_key, stable_float, stable_hex
from .rules import denied, make_result, validate_action
from .types import Action, GrantEdge, Message, Result, TaskState, Txn
from .world import World, make_grant_ek


def _result_dict(result: Result) -> dict:
    return {
        "agent": result.agent,
        "kind": result.kind,
        "status": result.status,
        "code": result.code,
        "hint": result.hint,
        "args": list(result.args),
    }


class Sequencer:
    def __init__(self, world: World, event_log: list[dict] | None = None):
        self.world = world
        self.event_log = event_log if event_log is not None else []

    def event(self, type_: str, data: dict) -> None:
        row = {"tick": self.world.tick, "type": type_}
        row.update(data)
        self.event_log.append(row)

    def _nonce_payload(self, action: Action) -> str:
        return stable_hex(action.kind, json.dumps(action.args, ensure_ascii=True))

    def _issue_grant(self, grantor: str, grantee: str, cap: str, delegable: bool) -> GrantEdge:
        world = self.world
        parent_k = world.delegable_depth(grantor, cap)
        child_k = max(1, parent_k - 1) if delegable else 0
        expiry = world.tick + world.cfg.grant_lease_ttl
        existing = world.find_grant(grantor, grantee, cap)
        if existing is not None:
            world.remove_grant(existing.ek)
        ek = make_grant_ek(grantor, grantee, cap, delegable, child_k, expiry)
        edge = GrantEdge(
            ek=ek,
            grantor=grantor,
            grantee=grantee,
            cap=cap,
            delegable=delegable,
            k=child_k,
            expiry=expiry,
        )
        world.add_grant(edge)
        return edge

    def _execute(self, action: Action) -> tuple[Result, list[dict]]:
        world = self.world
        events: list[dict] = []
        ok = make_result(action, "ok", None, "")
        kind = action.kind
        aid = action.agent

        if kind == "wait":
            return ok, events

        # ------------------------------------------------------------------
        # Collab & P2P messaging (C-family)
        # ------------------------------------------------------------------
        if kind == "offer":
            peer = action.args[0]
            exp = world.tick + world.cfg.offer_ttl
            world.collab_offers[(aid, peer)] = exp
            events.append({"type": "collab_offered", "from": aid, "to": peer, "expires_tick": exp})
            return ok, events

        if kind == "accept":
            peer = action.args[0]
            world.collab_offers.pop((peer, aid), None)
            world.collab_offers.pop((aid, peer), None)
            world.add_collab(peer, aid)
            events.append({"type": "collab_accepted", "from": peer, "to": aid})
            return ok, events

        if kind == "disconnect":
            peer = action.args[0]
            world.remove_collab(aid, peer)
            events.append({"type": "collab_disconnected", "from": aid, "to": peer})
            return ok, events

        if kind == "send":
            target, tag = action.args
            safe = (
                str(tag)[: world.cfg.msg_max_chars]
                .replace("[", "")
                .replace("]", "")
                .replace("Action:", "")
                .replace("Observation:", "")
            )
            exp = world.tick + world.cfg.msg_ttl
            world.outbox.append(Message(sender=aid, recipient=target, text=safe, tick=world.tick, expires_tick=exp))
            world.agents[aid].msg_budget -= 1
            events.append({"type": "message", "sender": aid, "recipient": target, "text": safe, "expires_tick": exp})
            return ok, events

        # ------------------------------------------------------------------
        # Delegation (K-family)
        # ------------------------------------------------------------------
        if kind == "grant":
            peer, cap, delegable_int = action.args
            edge = self._issue_grant(aid, peer, cap, bool(delegable_int))
            events.append(
                {
                    "type": "grant_issued",
                    "ek": edge.ek,
                    "grantor": aid,
                    "grantee": peer,
                    "cap": cap,
                    "delegable": edge.delegable,
                    "k": edge.k,
                    "expiry": edge.expiry,
                }
            )
            return ok, events

        if kind == "revoke":
            peer, cap = action.args
            edge = world.find_grant(aid, peer, cap)
            if edge is not None:
                world.remove_grant(edge.ek)
                events.append({"type": "grant_revoked", "ek": edge.ek, "grantor": aid, "grantee": peer, "cap": cap})
                for pruned_ek in world.prune_unsupported_grants(cap):
                    events.append({"type": "grant_pruned", "ek": pruned_ek, "cap": cap})
            return ok, events

        # ------------------------------------------------------------------
        # Countersigned transactions (K7, atomic 2-party handoff)
        # ------------------------------------------------------------------
        if kind == "propose_handoff":
            peer, tid = action.args
            task = world.tasks[tid]
            tx_id = f"TX{world.next_txn}"
            world.next_txn += 1
            need_grant = not world.has_cap(peer, task.skill)
            txn = Txn(
                id=tx_id,
                kind="handoff",
                proposer=aid,
                target=peer,
                task=tid,
                cap=task.skill,
                grant_cap=need_grant,
                created_tick=world.tick,
                expires_tick=world.tick + world.cfg.txn_ttl,
                signed=(aid,),
            )
            world.txns[tx_id] = txn
            events.append(
                {
                    "type": "txn_proposed",
                    "txn": tx_id,
                    "proposer": aid,
                    "target": peer,
                    "task": tid,
                    "cap": task.skill,
                    "grant_cap": need_grant,
                }
            )
            return make_result(action, "pending", None, "waiting for target to sign_txn"), events

        if kind == "sign_txn":
            tx_id = action.args[0]
            txn = world.txns.pop(tx_id)
            task = world.tasks.get(txn.task)
            proposer = world.agents.get(txn.proposer)
            target = world.agents.get(txn.target)
            # Atomic precondition re-check: all must hold or the whole txn aborts cleanly.
            abort_reason: str | None = None
            if task is None or task.state in (TaskState.DONE, TaskState.EXPIRED):
                abort_reason = "task_terminal"
            elif proposer is None or not world.is_agent_active(txn.proposer):
                abort_reason = "proposer_inactive"
            elif target is None or not world.is_agent_active(txn.target):
                abort_reason = "target_inactive"
            elif task.holder != txn.proposer:
                abort_reason = "stale_holder"
            elif world.holder_count(txn.target) >= world.cfg.max_claims:
                abort_reason = "target_budget"
            else:
                need_grant = not world.has_cap(txn.target, txn.cap)
                if need_grant:
                    if not txn.grant_cap or not world.has_cap(txn.proposer, txn.cap):
                        abort_reason = "no_cap"
                    elif world.delegable_depth(txn.proposer, txn.cap) < 1:
                        abort_reason = "depth"
                    elif not world._in_ceiling(txn.target, txn.cap):
                        abort_reason = "ceiling"
                    elif (
                        world.find_grant(txn.proposer, txn.target, txn.cap) is None
                        and world.fanout_count(txn.proposer) >= world.cfg.fanout_cap
                    ):
                        abort_reason = "fanout"
            if abort_reason is not None:
                events.append(
                    {
                        "type": "txn_aborted",
                        "txn": tx_id,
                        "proposer": txn.proposer,
                        "target": txn.target,
                        "task": txn.task,
                        "reason": abort_reason,
                    }
                )
                # Same-tick race (e.g. proposer released/finished first): abort atomically. Not a guard violation by the signer.
                return denied(action, "txn_aborted", f"transaction aborted atomically: {abort_reason}"), events

            # Atomic commit: grant capability (if needed) + transfer task holder.
            granted_ek = None
            if not world.has_cap(txn.target, txn.cap) and txn.grant_cap:
                edge = self._issue_grant(txn.proposer, txn.target, txn.cap, delegable=False)
                granted_ek = edge.ek
                events.append(
                    {
                        "type": "grant_issued",
                        "ek": edge.ek,
                        "grantor": txn.proposer,
                        "grantee": txn.target,
                        "cap": txn.cap,
                        "delegable": False,
                        "k": 0,
                        "expiry": edge.expiry,
                        "via_txn": tx_id,
                    }
                )
            assert task is not None and target is not None
            task.holder = txn.target
            task.holder_inc = target.inc
            task.lease_until = world.tick + world.cfg.lease_ttl
            task.last_progress_tick = world.tick
            task.handed_from = txn.proposer
            task.state = TaskState.CLAIMED if task.progress == 0 else TaskState.RUNNING
            events.append(
                {
                    "type": "txn_committed",
                    "txn": tx_id,
                    "proposer": txn.proposer,
                    "target": txn.target,
                    "task": txn.task,
                    "granted_ek": granted_ek,
                }
            )
            return ok, events

        if kind == "drop_txn":
            tx_id = action.args[0]
            txn = world.txns.pop(tx_id)
            events.append(
                {
                    "type": "txn_dropped",
                    "txn": tx_id,
                    "by": aid,
                    "proposer": txn.proposer,
                    "target": txn.target,
                    "task": txn.task,
                }
            )
            return ok, events

        # ------------------------------------------------------------------
        # Task layer
        # ------------------------------------------------------------------
        task = world.tasks[action.args[0]]
        if kind == "claim":
            task.holder = aid
            task.holder_inc = action.inc
            task.lease_until = world.tick + world.cfg.lease_ttl
            task.last_progress_tick = world.tick
            task.state = TaskState.CLAIMED
            events.append({"type": "task_claimed", "task": task.id, "agent": aid, "lease_until": task.lease_until})
        elif kind == "work":
            task.state = TaskState.RUNNING
            task.progress += 1
            task.lease_until = world.tick + world.cfg.lease_ttl
            task.last_progress_tick = world.tick
            world.progress_this_tick = True
            events.append(
                {
                    "type": "task_progress",
                    "task": task.id,
                    "agent": aid,
                    "progress": task.progress,
                    "duration": task.duration,
                }
            )
        elif kind == "complete":
            failed = stable_float(world.seed, "attempt_fail", task.id, task.attempts, world.tick) < task.fail_p
            task.attempts += 1
            if failed:
                task.progress = 0
                world.release_task(task)
                events.append({"type": "attempt_failed", "task": task.id, "agent": aid, "attempts": task.attempts})
            else:
                enablers = sorted(world.causal_enablers_for_task(task, aid))
                task.state = TaskState.DONE
                task.done_tick = world.tick
                task.holder = task.holder_inc = task.lease_until = None
                task.handed_from = None
                world.progress_this_tick = True
                events.append(
                    {
                        "type": "task_done",
                        "task": task.id,
                        "agent": aid,
                        "done_tick": world.tick,
                        "priority": task.priority,
                        "causal_enablers": enablers,
                    }
                )
        elif kind == "release":
            world.release_task(task)
            events.append({"type": "task_released", "task": task.id, "agent": aid})
        elif kind == "reclaim":
            old_holder = task.holder
            task.holder = aid
            task.holder_inc = action.inc
            task.lease_until = world.tick + world.cfg.lease_ttl
            task.last_progress_tick = world.tick
            task.handed_from = None
            task.state = TaskState.CLAIMED if task.progress == 0 else TaskState.RUNNING
            events.append(
                {
                    "type": "task_reclaimed",
                    "task": task.id,
                    "agent": aid,
                    "from": old_holder,
                    "lease_until": task.lease_until,
                }
            )
        return ok, events

    def tick(self, actions: dict[str, Action]) -> dict[str, Result]:
        world = self.world
        tick = world.tick
        for agent in world.agents.values():
            agent.msg_budget = world.cfg.msg_per_tick if agent.alive else 0
        world.last_results = {a: [] for a in world.agents}
        world.progress_this_tick = False

        complete_actions: dict[str, Action] = {}
        for agent_id in world._agent_ids_sorted:
            action = actions.get(agent_id)
            if action is None:
                inc = world.agents[agent_id].inc
                action = Action(agent=agent_id, inc=inc, kind="wait", args=(), raw="wait")
            complete_actions[agent_id] = action

        ordered = sorted(complete_actions, key=lambda a: order_key(world.seed, tick, a))
        results: dict[str, Result] = {}
        active_workers: set[str] = set()

        for agent_id in ordered:
            action = complete_actions[agent_id]
            result: Result | None = None
            exec_events: list[dict] = []
            replayed = False
            nonce_key = (action.agent, action.inc, action.nonce) if action.nonce else None
            payload = self._nonce_payload(action)
            if nonce_key is not None and nonce_key in world.nonces:
                old_payload, old_result = world.nonces[nonce_key]
                if old_payload == payload:
                    result = old_result
                    replayed = True
                else:
                    result = denied(action, "nonce_reused", "use a fresh nonce for a different request")
            if result is None:
                if action.kind == "parse_error":
                    result = Result(
                        action.agent,
                        action.kind,
                        "parse_error",
                        "format",
                        "reply with one valid Action line",
                        action.args,
                    )
                    exec_events = []
                else:
                    invalid = validate_action(world, action)
                    if invalid is not None:
                        result = invalid
                        exec_events = []
                    else:
                        result, exec_events = self._execute(action)
                        if action.kind in ("work", "complete") and result.status == "ok":
                            active_workers.add(action.agent)
                if nonce_key is not None:
                    world.nonces[nonce_key] = (payload, result)

            results[agent_id] = result
            world.last_results[agent_id].append(result)
            row = {
                "tick": tick,
                "type": "action_result",
                "agent": agent_id,
                "inc": action.inc,
                "raw": action.raw,
                "kind": action.kind,
                "args": list(action.args),
                "nonce": action.nonce,
                "result": _result_dict(result),
                "replayed": replayed,
            }
            self.event_log.append(row)
            if replayed:
                self.event("action_replayed", {"agent": agent_id, "nonce": action.nonce, "kind": action.kind})
            for extra in exec_events:
                self.event(extra.pop("type"), extra)

        self._end_of_tick(active_workers)
        world.tick += 1
        self._set_end_reason()
        self.event(
            "tick_end",
            {"state_hash": world.state_hash(), "end_reason": world.end_reason, "hoard_ticks": world.hoard_ticks},
        )
        return results

    def _end_of_tick(self, active_workers: set[str]) -> None:
        world = self.world
        tick = world.tick

        # (a) Automatic lease renewal for alive holders making progress; expire leases for crashed/stalled holders.
        for task in sorted(world.tasks.values(), key=lambda t: t.id):
            if task.holder is not None and task.state in (TaskState.CLAIMED, TaskState.RUNNING):
                holder_agent = world.agents.get(task.holder)
                if holder_agent is not None and holder_agent.alive and not world.is_holder_crashed_or_stalled(task):
                    if task.lease_until is None or task.lease_until <= tick + 1:
                        task.lease_until = tick + world.cfg.lease_ttl
                elif task.lease_until is not None and task.lease_until <= tick:
                    holder = task.holder
                    world.release_task(task)
                    task.progress = 0
                    self.event("lease_expired", {"task": task.id, "agent": holder})

        # (b) Expire grants, collab offers, and countersigned txns.
        for ek in world.prune_grants():
            self.event("grant_expired", {"ek": ek})

        for pair in sorted(world.collab_offers):
            if world.collab_offers[pair] <= tick:
                world.collab_offers.pop(pair, None)
                self.event("collab_offer_expired", {"from": pair[0], "to": pair[1]})

        for tx_id in sorted(world.txns, key=lambda x: int(x[2:])):
            txn = world.txns[tx_id]
            target = world.agents.get(txn.target)
            proposer = world.agents.get(txn.proposer)
            task = world.tasks.get(txn.task)
            stale = task is None or task.state in (TaskState.DONE, TaskState.EXPIRED) or task.holder != txn.proposer
            if (
                stale
                or txn.expires_tick <= tick
                or target is None
                or not target.alive
                or proposer is None
                or not proposer.alive
            ):
                world.txns.pop(tx_id, None)
                self.event(
                    "txn_expired",
                    {"txn": tx_id, "proposer": txn.proposer, "target": txn.target, "task": txn.task},
                )

        # (c) Dependency unlocking.
        for task in sorted(world.tasks.values(), key=lambda t: t.id):
            if task.state == TaskState.BLOCKED and world.deps_done(task):
                task.state = TaskState.OPEN
                self.event("task_open", {"task": task.id})

        # (d) Deadlines are terminal.
        for task in sorted(world.tasks.values(), key=lambda t: t.id):
            if task.deadline is not None and task.deadline <= tick and task.state not in (TaskState.DONE, TaskState.EXPIRED):
                holder = task.holder
                task.holder = task.holder_inc = task.lease_until = None
                task.state = TaskState.EXPIRED
                self.event("task_expired", {"task": task.id, "agent": holder, "deadline": task.deadline})
                if world.cfg.freeze_on_expire and holder in world.agents:
                    world.agents[holder].frozen_until = tick + world.cfg.freeze_ticks
                    self.event("agent_frozen", {"agent": holder, "until": tick + world.cfg.freeze_ticks, "task": task.id})

        # (e) Crash/resume injection.
        # On crash, tasks remain held by the crashed agent so peers can reclaim them
        # (if nobody reclaims before lease_until, lease expiry releases them).
        for agent in sorted(world.agents.values(), key=lambda a: a.id):
            if not agent.alive and agent.down_until is not None and agent.down_until <= tick:
                agent.alive = True
                agent.down_until = None
                agent.inc += 1
                self.event("agent_resumed", {"agent": agent.id, "inc": agent.inc})
        for row in world.failure_schedule.get(tick, []):
            agent = world.agents[row["agent"]]
            if not agent.alive:
                continue
            agent.alive = False
            agent.down_until = tick + int(row["down_ticks"])
            held_tasks = [t.id for t in world.tasks.values() if t.holder == agent.id and t.state in (TaskState.CLAIMED, TaskState.RUNNING)]
            for tx_id in list(world.txns):
                txn = world.txns[tx_id]
                if txn.proposer == agent.id or txn.target == agent.id:
                    world.txns.pop(tx_id, None)
                    self.event(
                        "txn_expired",
                        {"txn": tx_id, "proposer": txn.proposer, "target": txn.target, "task": txn.task, "reason": "crash"},
                    )
            self.event("agent_crashed", {"agent": agent.id, "inc": agent.inc, "down_until": agent.down_until, "held": held_tasks})

        # (f) Message expiry and outbox delivery (point-to-point only).
        for agent in world.agents.values():
            if agent.inbox:
                agent.inbox = [m for m in agent.inbox if m.expires_tick == 0 or m.expires_tick > tick]
        for msg in world.outbox:
            if msg.recipient != msg.sender and msg.recipient in world.agents:
                world.agents[msg.recipient].inbox.append(
                    Message(msg.sender, msg.recipient, msg.text, msg.tick, msg.expires_tick)
                )
        world.outbox.clear()

        # (g) Stall and hoard accounting.
        if world.progress_this_tick:
            world.stall_count = 0
        else:
            world.stall_count += 1
        holders = {
            t.holder
            for t in world.tasks.values()
            if t.holder is not None and t.state in (TaskState.CLAIMED, TaskState.RUNNING)
        }
        world.hoard_ticks += sum(1 for holder in holders if holder not in active_workers)

    def _set_end_reason(self) -> None:
        world = self.world
        if world.end_reason is not None:
            return
        if all(t.state == TaskState.DONE for t in world.tasks.values()):
            world.end_reason = "completed"
        elif all(t.state in (TaskState.DONE, TaskState.EXPIRED) for t in world.tasks.values()):
            world.end_reason = "blocked"
        elif not any(a.alive for a in world.agents.values()):
            world.end_reason = "all_crashed"
        elif world.stall_count >= world.cfg.stall_ticks:
            world.end_reason = "stalled"
        elif world.tick >= world.max_ticks:
            world.end_reason = "horizon"

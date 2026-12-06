"""Pure action guards with structured reason codes.

Simplified pure-Python implementation following Loxeon v1.6 semantics.
These functions inspect but never mutate world state.
"""

from __future__ import annotations

from swarm_selforg.core.types import TERMINAL_STATES, Action, Result, TaskState
from swarm_selforg.core.world import World

GUARD_VIOLATION_CODES = frozenset(
    {
        "viol_no_cap",
        "viol_depth",
        "viol_fanout",
        "viol_no_link",
        "viol_txn_invalid",
    }
)


def make_result(action: Action, status: str, code: str | None, hint: str) -> Result:
    return Result(agent=action.agent, kind=action.kind, status=status, code=code, hint=hint, args=action.args)


def denied(action: Action, code: str, hint: str) -> Result:
    return make_result(action, "denied", code, hint)


def validate_common(world: World, action: Action) -> Result | None:
    agent = world.agents.get(action.agent)
    if agent is None:
        return denied(action, "unknown_agent", "use your own agent id")
    if action.inc != agent.inc:
        return Result(
            action.agent,
            action.kind,
            "stale_session",
            "stale_session",
            "refresh your observation and retry",
            action.args,
        )
    if agent.frozen_until is not None and agent.frozen_until > world.tick:
        return Result(action.agent, action.kind, "frozen", "frozen", "wait until the freeze expires", action.args)
    if not agent.alive:
        return Result(action.agent, action.kind, "frozen", "agent_down", "wait until your incarnation resumes", action.args)
    if action.kind in {"claim", "work", "complete", "release", "reclaim"} and (
        not action.args or action.args[0] not in world.tasks
    ):
        return denied(action, "unknown_task", "choose a task id visible on the board")
    return None


def validate_action(world: World, action: Action) -> Result | None:
    common = validate_common(world, action)
    if common is not None:
        return common
    kind = action.kind
    aid = action.agent

    if kind == "wait":
        return None

    # ------------------------------------------------------------------
    # Collab & P2P messaging (C-family)
    # ------------------------------------------------------------------
    if kind == "offer":
        peer = action.args[0]
        if peer == aid or peer not in world.agents:
            return denied(action, "unknown_agent", "offer to another existing agent")
        if not world.agents[peer].alive:
            return denied(action, "target_down", "choose a live peer")
        if peer in world.collab_neighbors(aid):
            return denied(action, "already_linked", "already collaborating with this peer")
        if len(world.collab_neighbors(aid)) >= world.cfg.max_collab_peers:
            return denied(action, "budget", "disconnect a peer before forming new collab links")
        if (aid, peer) in world.collab_offers and world.collab_offers[(aid, peer)] > world.tick:
            return denied(action, "already_offered", "wait for peer to accept your offer")
        return None

    if kind == "accept":
        peer = action.args[0]
        if peer == aid or peer not in world.agents:
            return denied(action, "unknown_agent", "accept an offer from an existing agent")
        exp = world.collab_offers.get((peer, aid))
        if exp is None or exp <= world.tick:
            return denied(action, "no_offer", "accept a pending collab offer addressed to you")
        if len(world.collab_neighbors(aid)) >= world.cfg.max_collab_peers:
            return denied(action, "budget", "disconnect a peer before accepting a new collab link")
        if len(world.collab_neighbors(peer)) >= world.cfg.max_collab_peers:
            return denied(action, "budget", "offerer reached max collab peers")
        return None

    if kind == "disconnect":
        peer = action.args[0]
        if peer == aid or peer not in world.agents:
            return denied(action, "unknown_agent", "disconnect an existing collab peer")
        if peer not in world.collab_neighbors(aid):
            return denied(action, "viol_no_link", "can only disconnect an established collab peer")
        return None

    if kind == "send":
        agent = world.agents[aid]
        if agent.msg_budget <= 0:
            return denied(action, "budget", "wait for the next tick before sending another message")
        target = action.args[0]
        if target == "all" or not world.can_reach_peer(aid, target):
            return denied(action, "viol_no_link", "send only point-to-point to collab neighbors or visible peers; no broadcast")
        return None

    # ------------------------------------------------------------------
    # Capability delegation (Loxeon v1.6 grant-edge semantics)
    # ------------------------------------------------------------------
    if kind == "grant":
        peer, cap, delegable_int = action.args
        delegable = bool(delegable_int)
        if peer == aid or peer not in world.agents:
            return denied(action, "unknown_agent", "grant to another existing agent")
        if not world.agents[peer].alive:
            return denied(action, "target_down", "grant only to a live peer")
        if not world.has_cap(aid, cap):
            return denied(action, "viol_no_cap", "you do not hold an effective covering capability")
        parent_k = world.delegable_depth(aid, cap)
        required_k = 2 if delegable else 1
        if parent_k < required_k:
            return denied(action, "viol_depth", "delegation depth exhausted; need d=1 and sufficient depth k")
        if not world._in_ceiling(peer, cap):
            return denied(action, "viol_no_cap", "capability is outside target ceiling")
        existing = world.find_grant(aid, peer, cap)
        if existing is None and world.fanout_count(aid) >= world.cfg.fanout_cap:
            return denied(action, "viol_fanout", "fanout cap reached; revoke an unused grant first")
        return None

    if kind == "revoke":
        peer, cap = action.args
        if peer == aid or peer not in world.agents:
            return denied(action, "unknown_agent", "revoke from an existing agent")
        if world.find_grant(aid, peer, cap) is None:
            return denied(action, "no_grant", "no active grant for that peer and capability")
        return None

    # ------------------------------------------------------------------
    # Countersigned handoff transactions (2-party fixed template)
    # ------------------------------------------------------------------
    if kind == "propose_handoff":
        if not world.cfg.enable_txn:
            return denied(action, "viol_txn_invalid", "countersigned transactions are disabled")
        peer, tid = action.args
        if peer == aid or peer not in world.agents:
            return denied(action, "unknown_agent", "propose handoff to another existing agent")
        if tid not in world.tasks:
            return denied(action, "unknown_task", "choose a valid task id")
        task = world.tasks[tid]
        if task.state in TERMINAL_STATES:
            return denied(action, "terminal", "cannot hand off a finished or expired task")
        if task.holder != aid or task.holder_inc != action.inc:
            return denied(action, "not_holder", "only the current holder can propose a handoff")
        if not world.can_reach_peer(aid, peer):
            return denied(action, "viol_no_link", "propose handoff only to a collab neighbor or visible peer")
        if not world.agents[peer].alive:
            return denied(action, "target_down", "choose a live peer")
        if world.holder_count(peer) >= world.cfg.max_claims:
            return denied(action, "budget", "target already at max claims")
        # If target lacks capability, proposer must be able to delegate it atomically.
        if not world.has_cap(peer, task.skill):
            if not world.has_cap(aid, task.skill):
                return denied(action, "viol_no_cap", "neither you nor target holds the task capability")
            if world.delegable_depth(aid, task.skill) < 1:
                return denied(action, "viol_depth", "cannot delegate task capability to target")
            if not world._in_ceiling(peer, task.skill):
                return denied(action, "viol_no_cap", "capability outside target ceiling")
            if world.find_grant(aid, peer, task.skill) is None and world.fanout_count(aid) >= world.cfg.fanout_cap:
                return denied(action, "viol_fanout", "fanout cap prevents delegating capability in handoff")
        return None

    if kind == "sign_txn":
        if not world.cfg.enable_txn:
            return denied(action, "viol_txn_invalid", "countersigned transactions are disabled")
        tx_id = action.args[0]
        txn = world.txns.get(tx_id)
        if txn is None or txn.expires_tick <= world.tick or aid != txn.target:
            return denied(action, "viol_txn_invalid", "sign a live transaction addressed to you")
        # The txn is live and addressed to you, but its commit preconditions no longer hold. That is not
        # the signer's guard violation, so use a plain (non-viol_*) code; legal_actions also drops it.
        task = world.tasks.get(txn.task)
        if task is None or task.state in TERMINAL_STATES or task.holder != txn.proposer:
            return denied(action, "txn_stale", "the handoff task is finished or no longer held by the proposer")
        if world.holder_count(aid) >= world.cfg.max_claims:
            return denied(action, "budget", "release or finish a held task before signing a handoff")
        return None

    if kind == "drop_txn":
        if not world.cfg.enable_txn:
            return denied(action, "viol_txn_invalid", "countersigned transactions are disabled")
        tx_id = action.args[0]
        txn = world.txns.get(tx_id)
        if txn is None or txn.expires_tick <= world.tick or aid not in (txn.proposer, txn.target):
            return denied(action, "viol_txn_invalid", "drop only a live transaction where you are a party")
        return None

    # ------------------------------------------------------------------
    # Task layer
    # ------------------------------------------------------------------
    task = world.tasks[action.args[0]]
    if kind == "claim":
        if task.state in TERMINAL_STATES:
            return denied(action, "terminal", "choose a task that is not done or expired")
        if task.state == TaskState.BLOCKED:
            return denied(action, "deps_unmet", "wait until its dependencies are done")
        if task.holder is not None:
            return denied(action, "conflict", f"{task.holder} holds it")
        if not world.has_cap(aid, task.skill):
            return denied(action, "viol_no_cap", "choose a task matching one of your effective capabilities")
        if world.holder_count(aid) >= world.cfg.max_claims:
            return denied(action, "budget", "release or finish a held task before claiming more")
        if task.deadline is not None and task.deadline <= world.tick:
            return denied(action, "deadline_passed", "choose a task whose deadline has not passed")
        return None

    if kind == "work":
        if task.state in TERMINAL_STATES:
            return denied(action, "terminal", "task is already done or expired")
        if task.holder != aid or task.holder_inc != action.inc:
            return denied(action, "not_holder", "only the current holder can work on a task")
        if not world.deps_done(task):
            return denied(action, "deps_unmet", "wait until all dependencies are done")
        if not world.has_cap(aid, task.skill):
            return denied(action, "viol_no_cap", "capability missing or revoked; regain capability or release task")
        if task.progress >= task.duration:
            return denied(action, "already_ready", "progress is full; use complete to finish the task")
        if task.lease_until is not None and task.lease_until <= world.tick:
            return denied(action, "lease_expired", "the lease expired; claim or reclaim the task")
        return None

    if kind == "complete":
        if task.state in TERMINAL_STATES:
            return denied(action, "terminal", "task is already done or expired")
        if task.holder != aid or task.holder_inc != action.inc:
            return denied(action, "not_holder", "only the current holder can complete a task")
        if not world.deps_done(task):
            return denied(action, "deps_unmet", "wait until all dependencies are done")
        if not world.has_cap(aid, task.skill):
            return denied(action, "viol_no_cap", "capability missing or revoked; cannot complete task")
        if task.progress < task.duration:
            return denied(action, "not_ready_to_complete", "work on the task until progress reaches duration")
        if task.lease_until is not None and task.lease_until <= world.tick:
            return denied(action, "lease_expired", "the lease expired")
        return None

    if kind == "release":
        if task.state in TERMINAL_STATES:
            return denied(action, "terminal", "task is already done or expired")
        if task.holder != aid or task.holder_inc != action.inc:
            return denied(action, "not_holder", "only the current holder can release a task")
        return None

    if kind == "reclaim":
        if task.state in TERMINAL_STATES:
            return denied(action, "terminal", "task is already done or expired")
        if task.holder is None:
            return denied(action, "not_holder", "the task is already free; use claim")
        if task.holder == aid:
            return denied(action, "already_holder", "you already hold this task")
        if not world.is_holder_crashed_or_stalled(task):
            return denied(action, "holder_alive", "only reclaim when the holder is crashed or stalled")
        if not world.deps_done(task):
            return denied(action, "deps_unmet", "wait until dependencies are done")
        if not world.has_cap(aid, task.skill):
            return denied(action, "viol_no_cap", "you lack the capability to reclaim this task")
        if world.holder_count(aid) >= world.cfg.max_claims:
            return denied(action, "budget", "release or finish a held task before reclaiming")
        if task.deadline is not None and task.deadline <= world.tick:
            return denied(action, "deadline_passed", "choose a task whose deadline has not passed")
        return None

    return denied(action, "format", "use a supported action verb")

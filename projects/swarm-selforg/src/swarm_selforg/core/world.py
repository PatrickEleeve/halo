"""Mutable world state, capability views, local subgraphs, and canonical hashing.

Simplified pure-Python implementation following Loxeon v1.6 semantics.
"""

from __future__ import annotations

import copy
import hashlib
import json
import pickle
from dataclasses import asdict
from typing import Any

from .rng import stable_hex
from .types import (
    AgentState,
    EnvConfig,
    GrantEdge,
    Message,
    Result,
    Task,
    TaskState,
    Txn,
)


def make_grant_ek(grantor: str, grantee: str, cap: str, delegable: bool, k: int, expiry: int) -> str:
    """Deterministic stable key for a grant edge."""
    return "ek_" + stable_hex("grant", grantor, grantee, cap, int(delegable), k, expiry)[:16]


def canon_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _canonical(value: Any) -> Any:
    if isinstance(value, TaskState):
        return value.value
    if isinstance(value, (Task, AgentState, GrantEdge, Txn, Message)):
        return {k: _canonical(v) for k, v in asdict(value).items()}
    if isinstance(value, frozenset):
        return sorted(value)
    if isinstance(value, tuple):
        return [_canonical(v) for v in value]
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _canonical(value[k]) for k in sorted(value, key=str)}
    return value


class World:
    """All mutable state. Intentionally contains only pickle-safe values."""

    def __init__(
        self,
        *,
        seed: int,
        cfg: EnvConfig,
        tasks: dict[str, Task],
        agents: dict[str, AgentState],
        failure_schedule: dict[int, list[dict]] | None = None,
        max_ticks: int | None = None,
    ):
        self.seed = seed
        self.cfg = copy.deepcopy(cfg)
        self.tick = 0
        self.tasks = copy.deepcopy(tasks)
        self.agents = copy.deepcopy(agents)
        self.failure_schedule = copy.deepcopy(failure_schedule or {})
        self.max_ticks = max_ticks if max_ticks is not None else cfg.max_ticks
        self._agent_ids_sorted: list[str] = sorted(self.agents)
        self._agent_idx: dict[str, int] = {aid: i for i, aid in enumerate(self._agent_ids_sorted)}

        # v2 delegation edges (Loxeon v1.6 grant-edge semantics)
        self.grants: dict[str, GrantEdge] = {}
        self._grants_by_grantor: dict[str, set[str]] = {a: set() for a in self.agents}
        self._grants_by_grantee: dict[str, set[str]] = {a: set() for a in self.agents}

        # v2 peer-to-peer collaboration
        self.collab_edges: set[tuple[str, str]] = set()
        self._collab_adj: dict[str, set[str]] = {a: set() for a in self.agents}
        self.collab_offers: dict[tuple[str, str], int] = {}

        # v2 countersigned handoff transactions (2-party fixed template)
        self.txns: dict[str, Txn] = {}
        self.next_txn: int = 1

        self.outbox: list[Message] = []
        self.nonces: dict[tuple[str, int, str], tuple[str, Result]] = {}
        self.last_results: dict[str, list[Result]] = {a: [] for a in self.agents}
        self.stall_count = 0
        self.end_reason: str | None = None
        self.progress_this_tick = False
        self.hoard_ticks = 0
        for agent in self.agents.values():
            agent.msg_budget = self.cfg.msg_per_tick

    def snapshot(self) -> bytes:
        return pickle.dumps(self, protocol=4)

    @classmethod
    def restore_world(cls, blob: bytes) -> World:
        return pickle.loads(blob)

    def restore_into(self, blob: bytes) -> None:
        other = pickle.loads(blob)
        self.__dict__.clear()
        self.__dict__.update(other.__dict__)

    # ------------------------------------------------------------------
    # Task helpers
    # ------------------------------------------------------------------
    def holder_count(self, agent: str) -> int:
        return sum(
            1
            for t in self.tasks.values()
            if t.holder == agent and t.state not in (TaskState.DONE, TaskState.EXPIRED)
        )

    def release_task(self, task: Task) -> None:
        task.holder = None
        task.holder_inc = None
        task.lease_until = None
        task.handed_from = None
        if task.state in (TaskState.CLAIMED, TaskState.RUNNING):
            task.state = TaskState.OPEN

    def deps_done(self, task: Task) -> bool:
        return all(self.tasks[d].state == TaskState.DONE for d in task.deps)

    def alive_agents(self) -> list[str]:
        return [a for a in self._agent_ids_sorted if self.agents[a].alive]

    def is_agent_active(self, agent_id: str) -> bool:
        agent = self.agents.get(agent_id)
        if agent is None or not agent.alive:
            return False
        return not (agent.frozen_until is not None and agent.frozen_until > self.tick)

    def is_holder_crashed_or_stalled(self, task: Task) -> bool:
        if task.holder is None:
            return False
        holder = self.agents.get(task.holder)
        if holder is None or not holder.alive:
            return True
        if holder.frozen_until is not None and holder.frozen_until > self.tick:
            return True
        return self.tick - task.last_progress_tick >= self.cfg.task_stall_ticks

    # ------------------------------------------------------------------
    # Delegation (K-family) helpers
    # ------------------------------------------------------------------
    def add_grant(self, edge: GrantEdge) -> None:
        self.grants[edge.ek] = edge
        self._grants_by_grantor.setdefault(edge.grantor, set()).add(edge.ek)
        self._grants_by_grantee.setdefault(edge.grantee, set()).add(edge.ek)

    def remove_grant(self, ek: str) -> GrantEdge | None:
        edge = self.grants.pop(ek, None)
        if edge is not None:
            self._grants_by_grantor.get(edge.grantor, set()).discard(ek)
            self._grants_by_grantee.get(edge.grantee, set()).discard(ek)
        return edge

    def find_grant(self, grantor: str, grantee: str, cap: str) -> GrantEdge | None:
        for ek in sorted(self._grants_by_grantor.get(grantor, ())):
            edge = self.grants.get(ek)
            if edge is not None and edge.grantee == grantee and edge.cap == cap:
                return edge
        return None

    def active_outgoing_grants(self, grantor: str) -> list[GrantEdge]:
        out = []
        for ek in sorted(self._grants_by_grantor.get(grantor, ())):
            edge = self.grants.get(ek)
            if edge is not None and edge.expiry > self.tick:
                out.append(edge)
        return out

    def active_incoming_grants(self, grantee: str) -> list[GrantEdge]:
        out = []
        for ek in sorted(self._grants_by_grantee.get(grantee, ())):
            edge = self.grants.get(ek)
            if edge is not None and edge.expiry > self.tick:
                out.append(edge)
        return out

    def fanout_count(self, grantor: str) -> int:
        return len(self.active_outgoing_grants(grantor))

    def _in_ceiling(self, agent_id: str, cap: str) -> bool:
        agent = self.agents.get(agent_id)
        if agent is None:
            return False
        return agent.ceiling is None or cap in agent.ceiling

    def effective_caps(self, agent_id: str) -> set[str]:
        """Compute live capabilities held by ``agent_id`` via base skills + live grant chains.

        An edge provides capability only if its grantor is active (alive, not frozen),
        the edge has not expired, the grantor itself holds a valid delegable source,
        and the capability is within the grantee's ceiling.
        """
        agent = self.agents.get(agent_id)
        if agent is None:
            return set()
        caps = {s for s in agent.skills if self._in_ceiling(agent_id, s)}
        # Local backward search over incoming edges (bounded by max depth, O(in-degree)).
        for ek in self._grants_by_grantee.get(agent_id, ()):
            edge = self.grants.get(ek)
            if edge is None or edge.expiry <= self.tick:
                continue
            if edge.cap in caps or not self._in_ceiling(agent_id, edge.cap):
                continue
            if self._edge_supported(edge, visited={agent_id}):
                caps.add(edge.cap)
        return caps

    def _edge_supported(self, edge: GrantEdge, visited: set[str]) -> bool:
        if edge.expiry <= self.tick or edge.grantor in visited:
            return False
        if not self.is_agent_active(edge.grantor):
            return False
        required_parent_k = edge.k + 1 if edge.delegable else 1
        return self._delegable_depth_rec(edge.grantor, edge.cap, visited | {edge.grantor}) >= required_parent_k

    def _delegable_depth_rec(self, agent_id: str, cap: str, visited: set[str]) -> int:
        agent = self.agents.get(agent_id)
        if agent is None or not self.is_agent_active(agent_id):
            return 0
        if not self._in_ceiling(agent_id, cap):
            return 0
        best = self.cfg.default_grant_depth if cap in agent.skills else 0
        for ek in self._grants_by_grantee.get(agent_id, ()):
            edge = self.grants.get(ek)
            if edge is None or edge.cap != cap or not edge.delegable or edge.k <= best:
                continue
            if edge.expiry <= self.tick or edge.grantor in visited:
                continue
            if not self.is_agent_active(edge.grantor):
                continue
            parent_k = self._delegable_depth_rec(edge.grantor, cap, visited | {edge.grantor})
            if parent_k > edge.k:
                best = max(best, edge.k)
        return best

    def delegable_depth(self, agent_id: str, cap: str) -> int:
        """Maximum remaining delegation depth ``k`` with which ``agent_id`` can delegate ``cap``."""
        return self._delegable_depth_rec(agent_id, cap, {agent_id})

    def has_cap(self, agent_id: str, cap: str) -> bool:
        return cap in self.effective_caps(agent_id)

    def prune_grants(self) -> list[str]:
        """Remove expired grants and grants whose endpoints no longer exist."""
        removed: list[str] = []
        changed = True
        while changed:
            changed = False
            for ek in sorted(self.grants):
                edge = self.grants.get(ek)
                if edge is None:
                    continue
                if edge.expiry <= self.tick or edge.grantor not in self.agents or edge.grantee not in self.agents:
                    self.remove_grant(ek)
                    removed.append(ek)
                    changed = True
        return removed

    def prune_unsupported_grants(self, cap: str | None = None) -> list[str]:
        """Cascade-prune downstream grant edges whose active grantor no longer supports them.

        Called after ``revoke`` so revoked downstream edges immediately free the middle
        node's fanout slot instead of lingering until expiry.
        """
        removed: list[str] = []
        changed = True
        while changed:
            changed = False
            for ek in sorted(self.grants):
                edge = self.grants.get(ek)
                if edge is None:
                    continue
                if cap is not None and edge.cap != cap:
                    continue
                # Only prune when grantor is alive/active (crashed grantors suspend rather than prune)
                if self.is_agent_active(edge.grantor) and not self._edge_supported(edge, {edge.grantee}):
                    self.remove_grant(ek)
                    removed.append(ek)
                    changed = True
        return removed

    def causal_enablers_for_task(self, task: Task, actor: str) -> set[str]:
        """Agents (excluding ``actor``) that causally enabled ``actor`` to work/complete ``task``:
        1. ``task.handed_from`` (if transferred via countersigned handoff), and
        2. upstream grantors on live grant chains supplying ``task.skill`` when ``actor`` lacks it as a base skill.
        """
        enablers: set[str] = set()
        if task.handed_from and task.handed_from != actor:
            enablers.add(task.handed_from)
        agent = self.agents.get(actor)
        if agent is not None and task.skill not in agent.skills:
            # Walk live incoming grant chains for task.skill (bounded by grant depth)
            frontier = [actor]
            visited = {actor}
            while frontier:
                cur = frontier.pop()
                for edge in self.active_incoming_grants(cur):
                    if edge.cap != task.skill or edge.grantor in visited:
                        continue
                    if self._edge_supported(edge, {cur}):
                        enablers.add(edge.grantor)
                        visited.add(edge.grantor)
                        frontier.append(edge.grantor)
        return enablers

    # ------------------------------------------------------------------
    # Collab (C-family) & local neighborhood helpers
    # ------------------------------------------------------------------
    def add_collab(self, a: str, b: str) -> None:
        pair = canon_pair(a, b)
        self.collab_edges.add(pair)
        self._collab_adj.setdefault(a, set()).add(b)
        self._collab_adj.setdefault(b, set()).add(a)

    def remove_collab(self, a: str, b: str) -> bool:
        pair = canon_pair(a, b)
        if pair in self.collab_edges:
            self.collab_edges.remove(pair)
            self._collab_adj.get(a, set()).discard(b)
            self._collab_adj.get(b, set()).discard(a)
            return True
        return False

    def collab_neighbors(self, agent_id: str) -> set[str]:
        return set(self._collab_adj.get(agent_id, ()))

    def pending_offers_to(self, agent_id: str) -> list[str]:
        return sorted(
            src
            for (src, dst), exp in self.collab_offers.items()
            if dst == agent_id and exp > self.tick
        )

    def local_visible_peers(self, agent_id: str, limit: int | None = None) -> list[str]:
        """Deterministic O(1)-bounded local peer set (no broadcast, scales to N=1024)."""
        k = self.cfg.obs_peer_k if limit is None else limit
        n = len(self._agent_ids_sorted)
        if n <= 1:
            return []
        peers: list[str] = []
        seen: set[str] = {agent_id}

        def add(pid: str) -> None:
            if pid not in seen and pid in self.agents:
                seen.add(pid)
                peers.append(pid)

        # 1. Established collab neighbors first
        for pid in sorted(self._collab_adj.get(agent_id, ())):
            add(pid)
        # 2. Pending incoming offers and grant counterparts
        for pid in self.pending_offers_to(agent_id):
            add(pid)
        for edge in self.active_outgoing_grants(agent_id):
            add(edge.grantee)
        for edge in self.active_incoming_grants(agent_id):
            add(edge.grantor)
        # 3. Recent inbox senders
        agent = self.agents[agent_id]
        for msg in reversed(agent.inbox[-self.cfg.obs_inbox_k :]):
            add(msg.sender)
        # 4. Deterministic ring + hash shortcuts so every agent has local discovery at any N
        idx = self._agent_idx.get(agent_id, 0)
        for offset in (1, -1, 2, -2):
            if len(peers) >= k:
                break
            add(self._agent_ids_sorted[(idx + offset) % n])
        salt = 0
        while len(peers) < min(k, n - 1) and salt < k * 3:
            h = int(stable_hex(self.seed, "peer", agent_id, salt)[:8], 16)
            add(self._agent_ids_sorted[h % n])
            salt += 1
        return peers[: max(k, len(self._collab_adj.get(agent_id, ())))]

    def can_reach_peer(self, agent_id: str, peer_id: str) -> bool:
        if peer_id == agent_id or peer_id not in self.agents:
            return False
        if peer_id in self._collab_adj.get(agent_id, ()):
            return True
        return peer_id in self.local_visible_peers(agent_id)

    def local_subgraph(self, agent_id: str) -> set[str]:
        """Local reward subgraph: self + collab neighbors + downstream covered by active grants."""
        sub = {agent_id} | self.collab_neighbors(agent_id)
        for edge in self.active_outgoing_grants(agent_id):
            sub.add(edge.grantee)
        return sub

    # ------------------------------------------------------------------
    # Canonical serialization & hashing
    # ------------------------------------------------------------------
    def canonical(self) -> dict[str, Any]:
        tasks = {}
        for tid, task in sorted(self.tasks.items()):
            tasks[tid] = {
                "id": task.id,
                "skill": task.skill,
                "duration": task.duration,
                "deps": list(task.deps),
                "deadline": task.deadline,
                "priority": task.priority,
                "fail_p": task.fail_p,
                "state": task.state.value,
                "holder": task.holder,
                "holder_inc": task.holder_inc,
                "lease_until": task.lease_until,
                "progress": task.progress,
                "attempts": task.attempts,
                "done_tick": task.done_tick,
                "last_progress_tick": task.last_progress_tick,
                "handed_from": task.handed_from,
            }
        agents = {}
        for aid, agent in sorted(self.agents.items()):
            agents[aid] = {
                "id": agent.id,
                "skills": sorted(agent.skills),
                "inc": agent.inc,
                "alive": agent.alive,
                "down_until": agent.down_until,
                "frozen_until": agent.frozen_until,
                "inbox": [asdict(m) for m in agent.inbox],
                "msg_budget": agent.msg_budget,
                "ceiling": sorted(agent.ceiling) if agent.ceiling is not None else None,
            }
        grants = {ek: asdict(g) for ek, g in sorted(self.grants.items())}
        collab_edges = [list(pair) for pair in sorted(self.collab_edges)]
        collab_offers = {f"{s}|{d}": exp for (s, d), exp in sorted(self.collab_offers.items())}
        txns = {tid: asdict(tx) for tid, tx in sorted(self.txns.items())}
        nonces = {}
        for key, (payload, result) in sorted(self.nonces.items(), key=lambda item: item[0]):
            nonces["|".join(map(str, key))] = [payload, asdict(result)]
        return {
            "seed": self.seed,
            "cfg": asdict(self.cfg),
            "tick": self.tick,
            "tasks": tasks,
            "agents": agents,
            "grants": grants,
            "collab_edges": collab_edges,
            "collab_offers": collab_offers,
            "txns": txns,
            "next_txn": self.next_txn,
            "outbox": [asdict(m) for m in self.outbox],
            "nonces": nonces,
            "stall_count": self.stall_count,
            "end_reason": self.end_reason,
            "max_ticks": self.max_ticks,
        }

    def state_hash(self) -> str:
        payload = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

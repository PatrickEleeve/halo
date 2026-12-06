"""Core data types for swarm_selforg (v2: simplified Python implementation following Loxeon v1.6 semantics)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskState(str, Enum):
    BLOCKED = "blocked"
    OPEN = "open"
    CLAIMED = "claimed"
    RUNNING = "running"
    DONE = "done"
    EXPIRED = "expired"


TERMINAL_STATES = {TaskState.DONE, TaskState.EXPIRED}


@dataclass
class Task:
    id: str
    skill: str
    duration: int
    deps: tuple[str, ...]
    deadline: int | None
    priority: int = 1
    fail_p: float = 0.0
    state: TaskState = TaskState.BLOCKED
    holder: str | None = None
    holder_inc: int | None = None
    lease_until: int | None = None
    progress: int = 0
    attempts: int = 0
    done_tick: int | None = None
    last_progress_tick: int = 0
    handed_from: str | None = None


@dataclass
class GrantEdge:
    """Simplified capability delegation edge following Loxeon v1.6 grant-edge semantics."""

    ek: str
    grantor: str
    grantee: str
    cap: str
    delegable: bool
    k: int
    expiry: int


@dataclass
class Txn:
    """Fixed-template 2-party countersigned handoff transaction."""

    id: str
    kind: str  # "handoff"
    proposer: str
    target: str
    task: str
    cap: str
    grant_cap: bool
    created_tick: int
    expires_tick: int
    signed: tuple[str, ...] = ()


@dataclass
class AgentState:
    id: str
    skills: frozenset[str]
    inc: int = 0
    alive: bool = True
    down_until: int | None = None
    frozen_until: int | None = None
    inbox: list[Message] = field(default_factory=list)
    msg_budget: int = 0
    ceiling: frozenset[str] | None = None


@dataclass(frozen=True)
class Action:
    agent: str
    inc: int
    kind: str
    args: tuple
    nonce: str | None = None
    raw: str = ""


@dataclass(frozen=True)
class Result:
    agent: str
    kind: str
    status: str
    code: str | None
    hint: str
    args: tuple = ()


@dataclass
class Message:
    sender: str
    recipient: str
    text: str
    tick: int
    expires_tick: int = 0


@dataclass
class Event:
    tick: int
    type: str
    data: dict[str, Any]


@dataclass
class EnvConfig:
    max_ticks: int = 40
    lease_ttl: int = 4
    max_claims: int = 2
    task_stall_ticks: int = 3
    msg_per_tick: int = 1
    msg_ttl: int = 4
    msg_max_chars: int = 64
    obs_board_k: int = 8
    obs_inbox_k: int = 4
    obs_peer_k: int = 6
    obs_grant_k: int = 6
    stall_ticks: int = 8
    freeze_on_expire: bool = False
    freeze_ticks: int = 3
    obs_mode: str = "local"
    # Point-to-point messages only; broadcast is disabled.
    allow_broadcast: bool = False
    # v2 delegation parameters
    default_grant_depth: int = 3
    grant_lease_ttl: int = 8
    fanout_cap: int = 2
    # v2 collab parameters
    offer_ttl: int = 3
    max_collab_peers: int = 4
    # v2 countersigned handoff kill-switch and TTL
    enable_txn: bool = True
    txn_ttl: int = 3


@dataclass
class RewardConfig:
    completion: float = 0.55
    makespan: float = 0.20
    deadline: float = 0.15
    conflict: float = 0.10
    done_bonus: float = 0.02
    denied_penalty: float = 0.01
    parse_penalty: float = 0.02
    msg_penalty: float = 0.005
    shaping_clip: float = 0.10

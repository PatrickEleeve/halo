"""Strict textual action grammar (v2 flat verb set)."""

from __future__ import annotations

import re

from swarm_selforg.core.types import Action

TASK_RE = r"T\d+"
AGENT_RE = r"A\d+"
CAP_RE = r"s\d+"
TXN_RE = r"TX\d+"
TAG_RE = r"[A-Za-z0-9_-]{1,32}"
NONCE_RE = r"[a-z0-9]{1,12}"

_VERBS_WITH_TASK = {"claim", "work", "complete", "release", "reclaim"}
_VERBS_WITH_PEER = {"offer", "accept", "disconnect"}
_VERBS_WITH_TXN = {"sign_txn", "drop_txn"}

ALL_VERBS = (
    "claim",
    "work",
    "complete",
    "release",
    "reclaim",
    "wait",
    "offer",
    "accept",
    "disconnect",
    "send",
    "grant",
    "revoke",
    "propose_handoff",
    "sign_txn",
    "drop_txn",
)


class ParseError(ValueError):
    pass


def extract_action_line(text: str) -> str:
    lines = text.splitlines()
    action_index = -1
    inline = ""
    for i, line in enumerate(lines):
        match = re.match(r"^\s*Action:\s*(.*)$", line)
        if match:
            action_index = i
            inline = match.group(1).strip()
    if action_index < 0:
        raise ParseError("missing Action:")
    if inline:
        return inline
    for line in lines[action_index + 1 :]:
        stripped = line.strip()
        if stripped:
            return stripped
    raise ParseError("empty action")


def parse_action(text: str, *, agent: str = "", inc: int = 0) -> Action:
    raw = extract_action_line(text)
    nonce = None
    body = raw.strip()
    match = re.match(rf"^(.*?)(?:\s+#({NONCE_RE}))$", body)
    if match:
        body = match.group(1).strip()
        nonce = match.group(2)
    bits = body.split()
    if not bits:
        raise ParseError("empty action")
    verb = bits[0]
    args: tuple
    if verb in _VERBS_WITH_TASK:
        if len(bits) != 2 or not re.fullmatch(TASK_RE, bits[1]):
            raise ParseError(f"bad {verb} arguments")
        args = (bits[1],)
    elif verb in _VERBS_WITH_PEER:
        if len(bits) != 2 or not re.fullmatch(AGENT_RE, bits[1]):
            raise ParseError(f"bad {verb} arguments")
        args = (bits[1],)
    elif verb in _VERBS_WITH_TXN:
        if len(bits) != 2 or not re.fullmatch(TXN_RE, bits[1]):
            raise ParseError(f"bad {verb} arguments")
        args = (bits[1],)
    elif verb == "send":
        if len(bits) != 3 or not re.fullmatch(rf"{AGENT_RE}|all", bits[1]) or not re.fullmatch(TAG_RE, bits[2]):
            raise ParseError("bad send arguments")
        args = (bits[1], bits[2])
    elif verb == "grant":
        if (
            len(bits) != 4
            or not re.fullmatch(AGENT_RE, bits[1])
            or not re.fullmatch(CAP_RE, bits[2])
            or bits[3] not in ("0", "1")
        ):
            raise ParseError("bad grant arguments")
        args = (bits[1], bits[2], int(bits[3]))
    elif verb == "revoke":
        if len(bits) != 3 or not re.fullmatch(AGENT_RE, bits[1]) or not re.fullmatch(CAP_RE, bits[2]):
            raise ParseError("bad revoke arguments")
        args = (bits[1], bits[2])
    elif verb == "propose_handoff":
        if len(bits) != 3 or not re.fullmatch(AGENT_RE, bits[1]) or not re.fullmatch(TASK_RE, bits[2]):
            raise ParseError("bad propose_handoff arguments")
        args = (bits[1], bits[2])
    elif verb == "wait":
        if len(bits) != 1:
            raise ParseError("wait takes no arguments")
        args = ()
    else:
        raise ParseError(f"unknown verb: {verb}")
    return Action(agent=agent, inc=inc, kind=verb, args=args, nonce=nonce, raw=raw)


def format_action(kind: str, *args: object, nonce: str | None = None) -> str:
    text = " ".join([kind, *(str(a) for a in args)]).strip()
    if nonce:
        text += f" #{nonce}"
    return "Action: " + text

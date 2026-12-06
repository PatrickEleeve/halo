"""Deterministic random streams.

All randomness is derived with sha256 rather than Python's process-dependent
hash().  Changing one stream never perturbs another stream.
"""

from __future__ import annotations

import hashlib
import random


def stream_seed(seed: int, stream: str) -> int:
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def rng(seed: int, stream: str) -> random.Random:
    return random.Random(stream_seed(seed, stream))


def stable_hex(*parts: object) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def stable_float(*parts: object) -> float:
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def order_key(seed: int, tick: int, agent_id: str) -> str:
    return stable_hex(seed, tick, agent_id)

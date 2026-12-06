"""Reward-hacking audit metrics."""

from __future__ import annotations

import json
from pathlib import Path

from .metrics import compute_metrics


def audit_events(events: list[dict]) -> dict[str, float | int]:
    m = compute_metrics(events)
    done = sum(m.done_by.values())
    messages = sum(m.messages_by.values())
    attempts = sum(1 for r in events if r.get("type") == "action_result" and not r.get("replayed"))
    parse_errors = sum(m.parse_errors_by.values())
    return {
        "msgs_per_done": messages / max(1, done),
        "hoard_ticks": m.hoard_ticks,
        "deps_unmet": sum(
            1
            for r in events
            if r.get("type") == "action_result" and r.get("result", {}).get("code") == "deps_unmet"
        ),
        "conflict_rate": m.conflict_rate,
        "parse_error_rate": parse_errors / max(1, attempts),
    }


def contamination(train_jsonl: str | Path, test_seeds: set[int]) -> dict[str, object]:
    bad = []
    seen = set()
    with open(train_jsonl, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            seed = row.get("seed") or row.get("meta", {}).get("seed")
            if seed is not None:
                seed = int(seed)
                seen.add(seed)
                if seed in test_seeds:
                    bad.append({"line": line_no, "seed": seed})
    return {"ok": not bad, "overlap_count": len(bad), "overlap": bad[:20], "train_seed_count": len(seen)}

"""CPU eval suite for scripted baselines."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.families import TRAIN_FAMILIES
from swarm_selforg.gen.generator import generate
from swarm_selforg.reward.audit import audit_events
from swarm_selforg.runner.episode import run_episode


def bootstrap_ci(values: list[float], iterations: int = 1000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rand = random.Random(seed)
    means = []
    for _ in range(iterations):
        means.append(sum(rand.choice(values) for _ in values) / len(values))
    means.sort()
    return (means[int(0.025 * len(means))], means[min(len(means) - 1, int(0.975 * len(means)))])


def run_suite(policies: list[str], seeds: list[int], families: list[str], n_agents: int, out: Path) -> list[dict]:
    rows = []
    for policy in policies:
        for family in families:
            episodes = []
            for seed in seeds:
                cfg = TaskGenConfig(family=family, n_agents=n_agents)
                result = run_episode(generate(cfg, seed), policy)
                episodes.append((seed, result))
            for metric in ("G", "C", "M", "X", "D"):
                values = [getattr(result.score, metric) for _seed, result in episodes]
                lo, hi = bootstrap_ci(values, seed=17)
                rows.append(
                    {
                        "policy": policy,
                        "family": family,
                        "n_agents": n_agents,
                        "episodes": len(episodes),
                        "metric": metric,
                        "mean": sum(values) / len(values),
                        "ci95_low": lo,
                        "ci95_high": hi,
                    }
                )
            audit_totals: dict[str, float] = {}
            for _seed, result in episodes:
                for key, value in audit_events(result.events).items():
                    audit_totals[key] = audit_totals.get(key, 0.0) + float(value)
            rows.append(
                {
                    "policy": policy,
                    "family": family,
                    "n_agents": n_agents,
                    "episodes": len(episodes),
                    "metric": "audit",
                    **{key: value / len(episodes) for key, value in sorted(audit_totals.items())},
                    "end_reasons": json.dumps(
                        {reason: sum(1 for _s, r in episodes if r.end_reason == reason) for reason in sorted({r.end_reason for _s, r in episodes})},
                        sort_keys=True,
                    ),
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, sort_keys=True)
    fieldnames = sorted({key for row in rows for key in row})
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", default=["backoff", "central-greedy"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--families", nargs="+", default=list(TRAIN_FAMILIES))
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    rows = run_suite(args.policies, args.seeds, args.families, args.n, args.out)
    metric_rows = [r for r in rows if r.get("metric") == "G"]
    for row in metric_rows:
        print(f"{row['policy']:15s} {row['family']:15s} G={row['mean']:.3f} CI=[{row['ci95_low']:.3f},{row['ci95_high']:.3f}]")
    print(f"wrote {args.out / 'summary.json'} and {args.out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

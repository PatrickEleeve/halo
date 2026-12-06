"""Scaling-curve runner for scripted policies."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.generator import generate
from swarm_selforg.runner.episode import run_episode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="backoff")
    parser.add_argument("--sizes", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256, 512, 1024])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--out", type=Path, default=Path("results/scaling.json"))
    args = parser.parse_args(argv)
    rows = []
    for n in args.sizes:
        for seed in args.seeds:
            scenario = generate(TaskGenConfig(family="layered_random", n_agents=n, task_per_agent=3.0), seed)
            start = time.perf_counter()
            result = run_episode(scenario, args.policy)
            elapsed = time.perf_counter() - start
            done = sum(result.score.metrics.done_by.values())
            rows.append(
                {
                    "policy": args.policy,
                    "n": n,
                    "seed": seed,
                    "G": result.score.G,
                    "C": result.score.C,
                    "M": result.score.M,
                    "X": result.score.X,
                    "ticks": result.ticks,
                    "elapsed_seconds": elapsed,
                    "throughput": done / max(1, result.ticks) / n,
                    "end_reason": result.end_reason,
                }
            )
            print(f"N={n} seed={seed} G={result.score.G:.3f} elapsed={elapsed:.2f}s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build prompt/context rows for Halo environmental GRPO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.families import TRAIN_FAMILIES


def build_rows(
    *,
    families: list[str] | None = None,
    seed_start: int = 0,
    episodes_per_family: int = 100,
    n_agents: int = 8,
) -> list[dict]:
    rows = []
    for family in families or list(TRAIN_FAMILIES):
        for offset in range(episodes_per_family):
            seed = seed_start + offset
            focal_index = offset % n_agents
            cfg = TaskGenConfig(family=family, n_agents=n_agents)
            rows.append(
                {
                    "prompt": f"swarm_selforg family={family} n={n_agents} seed={seed} focal=A{focal_index:02d}",
                    "family": family,
                    "seed": seed,
                    "gen_cfg_json": cfg.to_json(),
                    "focal_agent": f"A{focal_index:02d}",
                    "teammate_seed": seed,
                    "difficulty": "easy",
                }
            )
    return rows


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/env_grpo_train.jsonl"))
    parser.add_argument("--episodes-per-family", type=int, default=100)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=0)
    args = parser.parse_args(argv)
    rows = build_rows(seed_start=args.seed_start, episodes_per_family=args.episodes_per_family, n_agents=args.n)
    write_rows(rows, args.out)
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

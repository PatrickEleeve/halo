"""CLI entrypoint to generate v2 round-3 SFT datasets (train + 5% held-out eval + stats).

Example:
    python scripts/gen_sft_data.py --n-train 8000 --n-eval 400 --out-dir data/ --stats docs/sft-data-stats.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from swarm_selforg.data.sft import (
    DEFAULT_EVAL_SEED_START,
    DEFAULT_HOLDOUT_EVAL_SEED_START,
    DEFAULT_TRAIN_SEED_START,
    SFTConfig,
    generate_sft_datasets,
)
from swarm_selforg.gen.families import TRAIN_FAMILIES


def _parse_mix(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip())
    total = sum(out.values())
    if total <= 0:
        raise ValueError("mix weights must sum to > 0")
    return {k: v / total for k, v in out.items()}


def _parse_n_agents(text: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    if not vals:
        raise ValueError("--n-agents must contain at least one integer")
    return vals


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--n-agents", default="8,16,32")
    ap.add_argument("--families", nargs="+", default=list(TRAIN_FAMILIES))
    ap.add_argument("--mix", default="teacher_decentral=0.60,best_of_k=0.25,teacher_central=0.15")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-seed-start", type=int, default=DEFAULT_TRAIN_SEED_START)
    ap.add_argument("--eval-seed-start", type=int, default=DEFAULT_EVAL_SEED_START)
    ap.add_argument("--holdout-eval-seed-start", type=int, default=DEFAULT_HOLDOUT_EVAL_SEED_START)
    ap.add_argument("--p-crash", type=float, default=0.05)
    ap.add_argument("--probe-k", type=int, default=5)
    ap.add_argument("--quantile-drop", type=float, default=0.12)
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--stats", type=Path, default=Path("docs/sft-data-stats.md"))
    args = ap.parse_args(argv)

    cfg = SFTConfig(
        n_train=args.n_train,
        n_eval=args.n_eval,
        horizon=args.horizon,
        n_agents=_parse_n_agents(args.n_agents),
        families=tuple(args.families),
        source_mix=_parse_mix(args.mix),
        seed=args.seed,
        train_seed_start=args.train_seed_start,
        eval_seed_start=args.eval_seed_start,
        holdout_eval_seed_start=args.holdout_eval_seed_start,
        p_crash=args.p_crash,
        probe_k=args.probe_k,
        quantile_drop=args.quantile_drop,
    )
    cli_cmd = (
        f"python scripts/gen_sft_data.py --n-train {cfg.n_train} --n-eval {cfg.n_eval} "
        f"--horizon {cfg.horizon} --n-agents {args.n_agents} "
        f"--families {' '.join(cfg.families)} --mix {args.mix} --seed {cfg.seed} "
        f"--train-seed-start {cfg.train_seed_start} --eval-seed-start {cfg.eval_seed_start} "
        f"--holdout-eval-seed-start {cfg.holdout_eval_seed_start} "
        f"--out-dir {args.out_dir} --stats {args.stats}"
    )
    res = generate_sft_datasets(cfg, out_dir=args.out_dir, stats_path=args.stats, cli_cmd=cli_cmd)
    print(f"wrote {len(res['train_rows'])} train rows to {res['train_path']}")
    print(f"wrote {len(res['eval_rows'])} eval rows to {res['eval_path']}")
    print(f"wrote stats to {args.stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

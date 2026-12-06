# Online Env-GRPO Preparation (`v2_cap_cover_use_gated=True`, Horizon = 60)

Date: 2026-12-05  
Branch: `grpo/r1-resample`  
Starting checkpoint: `/mnt/out/grpo/r2_kl08/merged` (Offline GRPO r2-fix merged onto `Qwen/Qwen3-4B-Instruct-2507`)  
Training image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`

---

## 1. Fixes & Readiness Summary

1. **Horizon alignment (`max_ticks=60`)**:
   - `src/swarm_selforg/halo_env/env.py` now defaults `DEFAULT_ENV_CFG["max_ticks"] = 60` and `DEFAULT_MAX_TURNS = 72` (12 nudge turns of headroom above 60 ticks so empty-turn / length-cutoff recoveries do not prematurely truncate episodes).
   - `configs/halo/env-grpo-qwen3-4b-instruct-2507.yaml` updated to `env_cfg: {max_ticks: 60, lease_ttl: 4, max_claims: 2}`, `max_turns: 72`, and `rollout_max_episode_tokens: 24576`.
2. **Demand- & use-gated capability coverage (`v2_cap_cover_use_gated=True`)**:
   - `SwarmSelforgEnvironment` builds `self.shaping_cfg` with `v2_cap_cover_use_gated=True` by default (overridable via `reward_cfg`) and passes it consistently across `_reset_single`, `_step_single`, and `_grade_episode`.
   - Core `ShapingCfg` default in `src/swarm_selforg/reward/shaping.py` is unchanged, preserving 100% backward compatibility with `tests/test_review_v2.py`.
3. **Training recipe (`configs/halo/env-grpo-qwen3-4b-instruct-2507.yaml`)**:
   - `model_name_or_path: /mnt/out/grpo/r2_kl08/merged`
   - `kl_beta: 0.05`, `learning_rate: 1.0e-6`, `lr_scheduler_type: cosine`, `warmup_steps: 10` (no `warmup_ratio`, which Halo's TRL `HfArgumentParser` rejects).
   - `max_prompt_length: 1024`, `max_completion_length: 48`, `rollout_max_tokens: 48`.
   - LoRA `r=64`, `alpha=128`, all-linear (`[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`), `bf16: true`, `gradient_checkpointing: true`.
4. **Modal launcher & disjoint dataset generator (`scripts/modal_online_grpo.py`)**:
   - Uses `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, mounts `swarm-selforg-smoke-hf` at `/mnt/hf` and `swarm-selforg-sft` at `/mnt/out`, enforces a hard `timeout=`, streams `torchrun` stdout/stderr live to stdout and `<run_dir>/train.log`, enforces fresh `output_dir`, and merges the final LoRA adapter into `<run_dir>/merged`.
   - Generates `env_grpo_train.jsonl` automatically (or locally on CPU) with strictly disjoint seeds `>= 800000` (`p_crash=0.05`, stratified across all 5 `TRAIN_FAMILIES` and `N in {8, 16}`).

### Disjoint Seed Ledger

| Split / Phase | Seed Block |
|---|---|
| SFT train | `0+` |
| SFT eval (400 rows) | `100,000+` |
| Offline 100-state eval | `200,000+` |
| Offline GRPO v1 | `300,000+`, `400,000+` |
| Offline GRPO r2 resample | `500,000+` |
| Closed-loop eval (47 eps) | `600,000+` |
| Reserved (scale-eval / frontier-eval) | `700,000+` |
| **Online env-GRPO train** | **`800,000+`** |

---

## 2. Exact Launch Commands

### A. Local CPU Dataset Generation (Optional)
```bash
.venv/Scripts/python.exe scripts/modal_online_grpo.py \
  --out data/env_grpo_train.jsonl \
  --seed-start 800000 \
  --episodes-per-family 40 \
  --n-agents 8,16
```
*(Never commit `data/` or `*.jsonl`.)*

### B. Modal Dry-Run (Recommended First — <$0.15)
Validates volume mount `/mnt/out/grpo/r2_kl08/merged`, generates `env_grpo_train.jsonl` on `/mnt/out/online_grpo/r1/`, writes the YAML config, and verifies `swarm_selforg.halo_env.register` imports inside `hopper-1.3.0` without launching `torchrun`:
```bash
MODAL_PROFILE=halo modal run scripts/modal_online_grpo.py --dry-run
```

### C. Modal Launch (1× H100 or 2× H100)
Single-H100 run (default 45-min hard timeout, 60 steps, fresh `run_dir`):
```bash
MODAL_PROFILE=halo ONLINE_GRPO_TIMEOUT_MIN=45 modal run scripts/modal_online_grpo.py \
  --run-dir /mnt/out/online_grpo/r1 \
  --max-steps 60 \
  --kl-beta 0.05 \
  --lr 1e-6 \
  --warmup-steps 10
```
Two-H100 run (1 GPU for vLLM rollout engine + 1 GPU for policy update, if Halo's environmental GRPO requires split rollout/train ranks):
```bash
MODAL_PROFILE=halo ONLINE_GRPO_GPU=H100:2 ONLINE_GRPO_TIMEOUT_MIN=45 \
  modal run scripts/modal_online_grpo.py \
  --run-dir /mnt/out/online_grpo/r1_2gpu \
  --max-steps 60
```

### D. ICRN / Cluster Launch (`hopper-1.3.0` Container)
Inside a 2× or 4× H100 allocation running `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with the repo mounted and `/mnt/out/grpo/r2_kl08/merged` accessible:
```bash
# 1. Generate disjoint training episodes (seeds 800000+)
python scripts/modal_online_grpo.py \
  --out data/env_grpo_train.jsonl \
  --seed-start 800000 \
  --episodes-per-family 64 \
  --n-agents 8,16

# 2. Launch Halo environmental GRPO from /workspace with fresh output_dir
cd /workspace
PYTHONPATH=/path/to/swarm-selforg/src torchrun --nproc_per_node=2 \
  -m swarm_selforg.halo_env.train_env_grpo \
  /path/to/swarm-selforg/configs/halo/env-grpo-qwen3-4b-instruct-2507.yaml \
  --output_dir /scratch/online_grpo/r1/model
```
*(Note: Halo rejects `dataset` on the CLI — keep `dataset:` inside the YAML, and ensure `--output_dir` does not already exist.)*

---

## 3. Cost & Runtime Estimates

Using the observed Modal H100 container rate (~**$4.74/hr per H100** including 8 CPU + 64 GiB RAM) and `num_generations=8`, `bs=2×8=16` (16 rollout groups = 128 multi-turn episodes per optimizer step, ~30–45s/step on 1–2× H100):

| Platform / Config | Steps | Wall-Clock Est. | Hard Timeout | Cost / Allocation Est. |
|---|---:|---:|---:|---:|
| Modal dry-run (1× H100) | 0 | ~1–2 min | 45 min | **~$0.10–$0.16** |
| Modal pilot (1× H100) | 30 | ~20–25 min | 30 min | **~$1.60–$2.00** (cap ≤ $2.37) |
| Modal full r1 (1× H100) | 60 | ~35–45 min | 45 min | **~$2.80–$3.55** (cap ≤ $3.55) |
| Modal full r1 (2× H100) | 60 | ~25–35 min | 45 min | **~$3.95–$5.50** (cap ≤ $7.11) |
| ICRN (2× H100 node) | 60–120 | ~25–60 min | slurm walltime | **~0.8–2.0 H100-hrs** (grant allocation, $0 cash) |
| ICRN (4× H100 node) | 120 | ~30–40 min | slurm walltime | **~2.0–2.7 H100-hrs** (grant allocation, $0 cash) |

---

## 4. Pre-Launch Verification Checklist

- [x] `SwarmSelforgEnvironment` defaults to `max_ticks=60`, `DEFAULT_MAX_TURNS=72`, and `v2_cap_cover_use_gated=True`.
- [x] `configs/halo/env-grpo-qwen3-4b-instruct-2507.yaml` points to `/mnt/out/grpo/r2_kl08/merged`, uses `warmup_steps` (no `warmup_ratio`), `kl_beta: 0.05`, `max_prompt_length: 1024`, `max_completion_length: 48`, all-linear LoRA `r=64/alpha=128`.
- [x] `tests/test_halo_env_online.py` passes on CPU alongside the full existing test suite (`tests/test_review_v2.py` unaffected).
- [ ] Run `--dry-run` on Modal first to confirm Halo `hopper-1.3.0`'s environmental GRPO parser accepts `kl_beta` (some TRL/Halo environmental configs use `beta` instead of `kl_beta`; adjust the single key in YAML/launcher if `HfArgumentParser` flags it on dry-run).

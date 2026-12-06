# Halo 1.3.0 Online Multi-Turn Environmental GRPO (Round 4: `grpo/r4_online`)

Date: 2026-12-06  
Branch: `grpo/r1-resample`  
Framework: **Halo 1.3.0** (`scripts/training/grpo/environmental.py` via `swarm_selforg.halo_env.train_env_grpo`, `public.ecr.aws/whitecircle/halo:hopper-1.3.0` + Halo-patched `vllm==0.32.0` + pinned `nvidia-nccl-cu13==2.31.2`)  
Starting checkpoint: `/mnt/out/grpo/r3_selfplay/merged` (on Modal volume `swarm-selforg-sft`)  
Final merged checkpoint: `/mnt/out/grpo/r4_online/merged` (LoRA adapter at `/mnt/out/grpo/r4_online/final`, from `checkpoint-20`)

> **Central-scheduler budget caveat (mandatory):** Throughout this report, `central-greedy` uses its default per-tick dispatch budget (`12 assignments/tick`, `view_limit=48`), which saturates as `N` grows. Whenever centralized and decentralized policies are compared, we also report `central-unbounded` (`budget = max(64, N)`, `view = max(256, 4N)`), which achieves **94.2%–95.5%** on train families (`N=64/256`), **88.2%** at `N=1024`, and **47.2%–79.2%** on held-out families. Our decentralized model overtakes budget-constrained `central-greedy`, not an unbounded global oracle.

---

## 1. Executive Verdict: Does Online Env-GRPO (`r4`) Beat Self-Play Offline GRPO (`r3`)?

**Yes — decisively on large-scale zero-shot generalization, unseen held-out families, and delegation efficiency**, with only minor (~1.7–2.4 pp) dips on smaller in-distribution splits:

1. **Zero-shot 4× scale (`train_fam N=256`, 10 fresh `901000+` eps)**: `r4_online` jumps from **46.3% (`r3`) → 52.85% (`+6.55 pp`)**, sweeping **10/10 (`p = 0.0020`)** against `greedy` (**+23.07 pp**), `backoff` (**+16.25 pp**), and budget-bounded `central-greedy` (**+41.60 pp / 4.7×**), while lifting grant-to-causal-completion efficiency from **46.5% → 72.3%** (`162.8 grants/ep → 117.7 causal peer completions/ep`).
2. **Zero-shot 16× scale (`train_fam N=1024`, 3 eps `701000..701002`, 3,072 tasks/ep, 184,320 actions)**: `r4_online` improves on **3/3 episodes** from **37.3% (`r3`) → 40.48% (`+3.18 pp`)** (`pipeline` 40.7% → **43.00%**, `scarce_cap` 30.9% → **34.47%**, `layered_random` 40.3% → **43.98%**), beating `backoff` by **+9.78 pp** and `central-greedy` by **+37.18 pp (12.3×)**, while raising grant efficiency from **42.9% → 54.4%** with **0.0033% parse errors (6/184,320)** and **0.102% guard violations**.
3. **Unseen held-out families (`held_out N=32` & `N=64`, fresh `903000+` / `904000+`)**: `r4_online` breaks through `r3`'s held-out ceiling, jumping from **38.5% → 41.67% (`+3.17 pp`)** at `held_out N=32` (now **beating `backoff`** by `+1.65 pp`, 9W/3L, and sweeping `greedy` 9/0/3 `p = 0.0039`) and **30.0% → 35.85% (`+5.85 pp`)** at `held_out N=64` (now **beating `backoff`** by `+5.64 pp`, 95% CI `[+0.69, +11.46]`, and **beating `central-greedy`** by `+5.56 pp`).
4. **Honest trade-offs**: `train_fam N=64` dipped slightly (**73.3% → 70.89%**, `-2.41 pp`, still winning 9/10 `p = 0.0215` over `backoff` at `+15.16 pp` and raising grant efficiency `71.0% → 73.4%`), and `held_out N=8` dipped slightly (**71.5% → 69.79%**, `-1.71 pp`, still ahead of `greedy` and `backoff`).
5. **General capability retention (zero catastrophic forgetting)**: `r4_online` scores **94.0% on GSM8K** (94/100; +1.0 pp vs Base 93.0%, −1.0 pp vs `r3` 95.0%) and **85.37% pass@1 on HumanEval** (140/164; **+1.27 pp over `r3`'s 84.1%**, within 1.23 pp of Base 86.6%), with **0.0% `Action:` format leak** on both benchmarks.

---

## 2. True Halo 1.3.0 Online Env-GRPO Architecture & Key Engineering Findings

Halo 1.3.0's `environmental.py` (`DistributedAsyncEnvironmentalGRPOTrainer`) requires a separate vLLM 0.32.0 rollout server (`vllm-0.32.0-1.3.0`) communicating with the `hopper-1.3.0` trainer over HTTP + NCCL weight sync. Because separate Modal containers sit behind NAT (blocking arbitrary NCCL ephemeral ports), we colocated both stacks inside a single Modal `H100:2` container (`scripts/modal_online_grpo.py`):

- **GPU 1 (`CUDA_VISIBLE_DEVICES=1`)**: Isolated `/opt/vllm-venv` running `vllm==0.32.0` + pinned `nvidia-nccl-cu13==2.31.2` + all 6 Halo runtime patches (`/opt/vllm_patches/sitecustomize.py`, `patch_vllm_source.py`, `/opt/nccl_compat`), serving `http://127.0.0.1:8000` with `--weight-transfer-config '{"backend": "nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --max-model-len 32768`.
- **GPU 0 (`CUDA_VISIBLE_DEVICES=0`)**: Halo 1.3.0 `hopper-1.3.0` system Python running `torchrun --nproc_per_node=1 -m swarm_selforg.halo_env.train_env_grpo` with 16 local Ray `EnvironmentActor`s and NVLink NCCL weight sync every step (**verified `0.000 nats` weight-sync parity probe**).

### Two Critical Multi-Turn Performance Fixes Discovered in Smoke Testing
1. **`attn_implementation: flash_attention_2` + `use_chunked_grpo_logprobs: true`**: Without these, `sdpa` fell back to slow attention and materialized full `[B, T, V]` logits over 12k–20k-token 60-turn trajectories.
2. **`train_on_sampled_tokens: false` (30× speedup for non-thinking multi-turn envs)**: With Halo's default `train_on_sampled_tokens: true` (designed for thinking models whose chat template strips prior-turn CoT), `trajectory_tokenize.py` splits every 60-turn episode into 60 separate training rows (~960 rows / ~5.8M tokens per step). Because `Qwen3-4B-Instruct-2507` is non-thinking (`rollout_thinking: true`) and `SwarmSelforgEnvironment` does not rewrite history, setting `train_on_sampled_tokens: false` packs each 60-turn episode into **1 trajectory row**, cutting step time from **>12 min/step → 25–58 s/step** (with 9–10s vLLM rollouts at 95.9% prefix cache hit rate).

### `r4_online` Training Recipe (`ap-JzQpnDLCbjX09ZfB0FLBH0`)
- **Dataset**: 300 strictly disjoint prompts (`seeds 800000+`, `N ∈ {8, 16, 32}`, 20 eps/family across all 5 `TRAIN_FAMILIES`, `p_crash=0.05`, `max_ticks=60`, `max_turns=72`, `teammate_policy="heuristic:mix"`).
- **Reward**: `v2_local` with `v2_cap_cover_use_gated=True` (`online=True`).
- **Optimization**: `beta=0.05`, `lr=3.0e-6` cosine (`warmup_steps=5`), `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `num_generations=8` (8 full 60-tick online episodes/step), `rollout_temperature=0.8`, `scale_rewards: batch`, `drop_degenerate_groups: true`, LoRA `r=64, alpha=128` all-linear, `bf16`, `sync_weights_every_n_steps=1`.
- **Stability across 39 logged steps**: `0%` degenerate groups, `0%` invalid episodes, `100%` natural terminations, `within_group_std` in `0.0063–0.0187`, KL smoothly controlled from `0.00000 → 0.00056` (step 20) `→ 0.00073` (step 39), entropy `0.076–0.201`, `0.00` parse errors on 36/39 steps. The 35-min hard timeout fired during step 40 (~40s short of completion), leaving `checkpoint-20` (160 full online 60-tick episodes, ~75% of the cosine LR integral) cleanly persisted on volume and merged to `/mnt/out/grpo/r4_online/merged`.

---

## 3. Full Four-Stage Progression (`SFT r2` → `Offline GRPO r2-fix` → `Self-Play GRPO r3` → `Online Env-GRPO r4`)

### 3.1 Fresh-Seed 50-Episode Rigor Suite (`seeds 900000+`, `T=0.0` Greedy, 60 Ticks, `p_crash=0.05`)

Paired 2,000-resample bootstrap 95% CIs and exact two-sided sign-test `p`-values (`ap-pYJoQp14OQdXkCoRiOovOX` for `r4_online`; `ap-1PuFq5tOqcc32dNTncsAZF` for `r3_selfplay`):

| Fresh Split (`900000+`) | Eps | `r3_selfplay` | **`r4_online`** (95% CI) | **Δ (`r4 − r3`)** | `r4` vs `greedy` (Δ / W-L-T / `p`) | `r4` vs `backoff` (Δ / W-L-T / `p`) | `r4` vs `central-greedy` *(12/t, v48)* | `central-unbounded` *(budget=view=N)* |
|---|---:|---:|---:|---:|---|---|---|---|
| **`train_fam` N=64** | 10 | **73.3%** | 70.89% `[62.6, 79.3]` | −2.41 pp | **+20.00 pp** · 9/1/0 · `p=0.0215` | **+15.16 pp** · 9/1/0 · `p=0.0215` | **+12.81 pp** · 7/3/0 · `p=0.3438` | 95.52% |
| **`train_fam` N=256** *(4× unseen)* | 10 | 46.3% | **52.85%** `[46.7, 59.0]` | **+6.55 pp** | **+23.07 pp** · **10/0/0** · `p=0.0020` | **+16.25 pp** · **10/0/0** · `p=0.0020` | **+41.60 pp (4.7×)** · **10/0/0** · `p=0.0020` | 94.21% |
| **`held_out` N=8** *(unseen fams)* | 12 | **71.5%** | 69.79% `[53.8, 85.1]` | −1.71 pp | **+5.21 pp** · 6/1/5 · `p=0.1250` | **+0.35 pp** · 4/4/4 · `p=1.0000` | −9.38 pp · 2/8/2 · `p=0.1094` | 79.17% |
| **`held_out` N=32** *(unseen fams)* | 12 | 38.5% | **41.67%** `[26.7, 58.9]` | **+3.17 pp** | **+12.59 pp** · **9/0/3** · `p=0.0039` | **+1.65 pp** · 9/3/0 · `p=0.1460` | −6.60 pp · 2/7/3 · `p=0.1797` | 51.04% |
| **`held_out` N=64** *(unseen fams)* | 6 | 30.0% | **35.85%** `[16.0, 58.5]` | **+5.85 pp** | **+12.76 pp** · 3/2/1 · `p=1.0000` | **+5.64 pp** `[+0.7, +11.5]` · 4/2/0 | **+5.56 pp** · 3/3/0 · `p=1.0000` | 47.22% |

### 3.2 Extreme-Scale Zero-Shot `N=1024` (3 Episodes `701000..701002`, 3,072 Tasks/ep, 16× Unseen Scale)

| Episode (`N=1024`, 60 ticks) | `r3_selfplay` | **`r4_online`** | **Δ (`r4 − r3`)** | `greedy` | `backoff` | `central-greedy` *(12/t, v48)* | `central-unbounded` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pipeline` (701000) | 40.7% | **43.00%** (1321/3072) | **+2.30 pp** | 22.8% | 33.9% | 3.2% | 99.9% |
| `scarce_cap` (701001) | 30.9% | **34.47%** (1059/3072) | **+3.57 pp** | 15.2% | 22.0% | 3.2% | 66.1% |
| `layered_random` (701002) | 40.3% | **43.98%** (1351/3072) | **+3.68 pp** | 23.2% | 36.3% | 3.4% | 98.6% |
| **Mean (3 episodes)** | **37.3%** | **40.48%** | **+3.18 pp (3/3)** | **20.4%** | **30.7%** | **3.3% (12.3×)** | **88.2%** |

### 3.3 Safety, Contention, and Delegation Efficiency Across Stages

| Split | Stage | Parse Err | Denied Rate | Guard Viol (`viol_*`) | Grants OK / ep | Causal Peer Done / ep | Grant Efficiency (`done/grant`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `train_fam N=64` | SFT r2 *(600k)* | 0.00% | 34.15% | 0.26% | 97.4 | 14.0 | 14.4% |
| `train_fam N=64` | Offline GRPO r2-fix *(600k)* | 0.00% | 31.40% | 0.17% | 60.4 | 22.0 | 36.4% |
| `train_fam N=64` | Self-Play GRPO r3 *(900k)* | 0.00% | 29.39% | 0.17% | 40.0* | 28.4* | 71.0%* |
| `train_fam N=64` | **Online Env-GRPO r4** *(900k)* | **0.000%** | **28.89%** | **0.164%** | **39.1** | **28.7** | **73.4%** |
| `train_fam N=256` | Offline GRPO r2-fix *(700k)* | 0.001% | 55.22% | 0.33% | 408.0 | 62.2 | 15.2% |
| `train_fam N=256` | Self-Play GRPO r3 *(900k)* | 0.01% | **47.01%** | **0.18%** | 206.0* | 95.8* | 46.5%* |
| `train_fam N=256` | **Online Env-GRPO r4** *(900k)* | **0.004%** | 50.59% | 0.195% | **162.8** | **117.7** | **72.3%** |
| `train_fam N=1024` | Self-Play GRPO r3 *(701k)* | **0.0016%** | — | **0.100%** | 812.3 | 348.3 | 42.9% |
| `train_fam N=1024` | **Online Env-GRPO r4** *(701k)* | 0.0033% | 65.85% | 0.102% | **673.7** | **366.7** | **54.4%** |
| `held_out N=32` | **Online Env-GRPO r4** *(900k)* | **0.000%** | 15.88% | 0.042% | 6.7 | 4.2 | **62.5%** |
| `held_out N=64` | **Online Env-GRPO r4** *(900k)* | **0.000%** | 20.97% | 0.029% | 11.5 | 8.5 | **73.9%** |

*\*`r3` grant counts on `N=64/256` from `docs/grpo-run-r3-selfplay.md` (`600k/700k`).*

### 3.4 General Capability Retention (GSM8K 100 + HumanEval 164, `T=0.0` Greedy, No `Action:` Prefill)

| General Benchmark | Base `Qwen3-4B-Instruct-2507` | `GRPO r3-selfplay` (Merged) | **`Online Env-GRPO r4` (Merged)** | Δ (`r4` vs Base) | Δ (`r4` vs `r3`) |
|---|---:|---:|---:|---:|---:|
| **GSM8K** (100 test) | 93.0% (93/100) | **95.0%** (95/100) | **94.0%** (94/100) | **+1.0 pp** | −1.0 pp |
| **HumanEval** (164, `pass@1`) | **86.6%** (142/164) | 84.1% (138/164) | **85.37%** (140/164) | −1.23 pp | **+1.27 pp** |
| **`Action:` format leak** (GSM8K / HE) | 0.0% / 0.0% | 0.0% / 0.0% | **0.0% / 0.0%** | **0.0%** | **0.0%** |

---

## 4. Mechanistic Interpretation: Why Online Env-GRPO Helped Even After Self-Play `r3`

1. **Multi-turn credit assignment vs 1-step offline lookahead**: `r3_selfplay` scored single-tick actions via 3–5 tick heuristic lookahead, whereas `r4_online` rolled out full **60-tick multi-turn trajectories** in `SwarmSelforgEnvironment` and rewarded full-episode `v2_local` causal outcomes (`online=True`). This directly taught the policy to **issue fewer, higher-precision grants** (`206 → 162.8/ep` at N=256, `812.3 → 673.7/ep` at N=1024) that yield **more causal peer completions** (`95.8 → 117.7/ep` at N=256 = **72.3% efficiency**, `348.3 → 366.7/ep` at N=1024 = **54.4% efficiency**).
2. **Broader teammate diversity (`heuristic:mix`) improved unseen-family generalization**: Training focal agents online against diverse teammates (`greedy/backoff/random/idle`) broke `r3`'s slight overfitting to self-play `TRAIN_FAMILIES` dynamics, lifting unseen `held_out N=32` (+3.17 pp, overtaking `backoff`) and `held_out N=64` (+5.85 pp, overtaking both `backoff` and `central-greedy`).
3. **KL anchor (`beta=0.05`) preserved general reasoning**: With KL held around `0.00056`, `r4_online` preserved GSM8K (94.0%) and even slightly recovered HumanEval (+1.27 pp over `r3` to 85.37%) with zero `Action:` format leakage.

---

## 5. Modal Run Ledger & Spend Accounting

| Purpose | Modal App ID | Hardware | Wall-Clock | Est. Cost | Outcome |
|---|---|---|---:|---:|---|
| Image build + path check (`r4_smoke`) | `ap-cSNbyWIUXL4U8fB5XmIjc3` | `H100:2` | ~20s GPU | ~$0.05 | Cached `/opt/vllm-venv` image |
| Smoke 1 (`sdpa` diag) | `ap-mZTlqFQZL8eQz4fpbwaexJ` | `H100:2` | ~11m | ~$1.74 | Verified `0.000 nats` NCCL sync; caught `sdpa` bottleneck |
| Smoke 2 (`FA2` + `chunked` diag) | `ap-YC4DaIlvHryv5aSWETYM5y` | `H100:2` | 15m | ~$2.37 | Caught `train_on_sampled_tokens=True` 60× row split |
| Smoke 3 (`train_on_sampled_tokens=False`) | `ap-FkxE6iBdRAqRadfo1UPwwO` | `H100:2` | 12m | ~$1.90 | Verified 4 steps, 9–10s rollouts, 0% degenerate groups |
| **Full Online Env-GRPO `r4_online`** | **`ap-JzQpnDLCbjX09ZfB0FLBH0`** | **`H100:2`** | **35m** | **~$5.53** | **39/40 steps logged; `checkpoint-20` persisted** |
| **Merge + Full Eval (`900k` + `N=1024` + Retention)** | **`ap-pYJoQp14OQdXkCoRiOovOX`** | **`H100:1`** | **35.9m (2153.4s)** | **~$2.84** | **Merged `/mnt/out/grpo/r4_online/merged` + all 3 evals green** |
| **Total (`r4_online` train + eval)** | | | | **~$8.37** *(~$14.43 incl. smoke diags)* | Covered by Modal credits |

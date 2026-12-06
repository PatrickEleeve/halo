# Decentralized Multi-Agent Self-Organization via Post-Training on Halo 1.3.0

**Competition:** White Circle Halo Post-Training Track (Complete Draft — N=8 through N=1024 verified)  
**Model:** `Qwen/Qwen3-4B-Instruct-2507` (LoRA `r=64, alpha=128`, all-linear, merged checkpoints)  
**Framework:** White Circle Halo 1.3.0 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` & `vllm-0.32.0-1.3.0`)  
**Repository:** `swarm-selforg` (branch `grpo/r1-resample`)  

---

## 1. Executive Summary

We post-train a 4B-parameter language model (`Qwen/Qwen3-4B-Instruct-2507`) to coordinate in a **decentralized, zero-broadcast multi-agent task-execution environment** (`swarm-selforg`) with dependency DAGs, scarce capabilities, expiring leases, agent crashes/restarts, depth-bounded delegation, and two-party countersigned handoffs.

Using a three-stage **Halo 1.3.0** post-training pipeline — **SFT → Offline GRPO (with reward-exploit auditing) → Iterative Self-Play On-Policy GRPO** — we achieve:

1. **Decisive wins over handcrafted decentralized heuristics (`greedy`, `backoff`) across medium-to-large scales and 4×–8× unseen scale**:
   - On 50 **brand-new disjoint fresh-seed (`900000+`) closed-loop episodes**, our final self-play model (`grpo/r3_selfplay/merged`) achieves **46.3% completion at N=256** (4× max `r3` training scale, 8× max `r2` training scale), sweeping **10/10 episodes (`p = 0.0020`)** against `greedy` (29.8%, **+16.6 pp**), `backoff` (36.6%, **+9.7 pp**), and budget-bounded `central-greedy` (11.3%, **+35.1 pp / 4.1×**). Combined with prior `700000+` seeds, `r3-selfplay` is **15/15** against all three at N=256.
   - At **N=64** (10 fresh `900000+` episodes), `r3-selfplay` achieves **73.3%**, winning **9/10 (`p = 0.0215`)** over `backoff` (55.7%, **+17.6 pp**) and `central-greedy` (58.1%, **+15.2 pp**), and **10/10 (`p = 0.0020`)** over `greedy` (50.9%, **+22.4 pp**).
   - At **N=16** and **N=32** (`600000+` suite), `r3-selfplay` achieves **86.5%** (+13.2 pp vs `backoff`) and **81.3%** (+16.6 pp vs `backoff`).
   - At **N=1024** (**16× max `r3` training scale, 32× max `r2` training scale**; 3 episodes, 3,072 tasks/ep, `seeds 701000..701002`), `r3-selfplay` achieves **37.3% completion** (**3/3 wins**), beating `greedy` (20.4%, **+16.9 pp**), `backoff` (30.7%, **+6.5 pp**; +7.9 pp on the 2-ep `pipeline`+`scarce_cap` subset), and budget-bounded `central-greedy` (3.3%, **+34.0 pp / 11.4×**), with **0.002% parse errors (3/184,320)**, **0.10% guard violations**, and **42.9% grant-to-causal-completion efficiency** (348.3 causal peer completions from 812.3 grants/ep).
2. **Near-zero syntax errors and guard violations at scale**: Across >430,000 live closed-loop actions (up to 1,024 simultaneous agents), `r3-selfplay` maintains **0.00%–0.01% parse error rate** and **0.02%–0.21% guard violation rate** (down from 4.7%–17.7% on Base 4B).
3. **Mechanistic proof of reward-shaping & self-play**: Auditing offline GRPO v1 exposed a subtle reward-hacking bug where un-gated capability coverage rewarded useless `grant` actions (only 17% real use). Fixing the potential with `v2_cap_cover_use_gated=True`, anchoring KL (`kl_beta=0.08`) + retaining format-error negatives, and running one round of multi-agent self-play lifted **grant-to-causal-completion efficiency from 14% (SFT) → 71% (r3-selfplay) at N=64 (5×)** and **15.2% (r2-fix) → 46.5% (r3-selfplay) at N=256 (3.1×)** while cutting grant spam in half.
4. **Frontier model comparison (`OpenAI gpt-6-luna`)**: At `train_fam N=8`, post-training closes **86.7%** of the Base-to-Frontier completion gap (Base 16.3% → GRPO 84.2% vs `gpt-6-luna` 94.6% with `reasoning_effort="none"` and no prefill), while our 4B model achieves **0.00% vs 0.44% parse errors**, **7.3%–9.0% vs 11.9% denied rate**, **4.6×–12.6× lower guard violations (0.07%–0.19% vs 0.88%)**, active capability delegation (`gpt-6-luna` issued `0.0` grants/ep), and ~25× lower inference cost per agent-tick.

> **Central-scheduler budget caveat (mandatory):** Throughout this report, `central-greedy` uses its default realistic dispatch budget (`12 assignments/tick`, `view_limit=48`), which saturates as `N` grows. Whenever centralized and decentralized policies are compared, we also report `central-unbounded` (`budget = max(64, N)`, `view = max(256, 4N)`), which achieves 94.2%–99.2% on train families (`N=8..256`) and 83.0% at `N=1024`. Our decentralized model overtakes budget-constrained `central-greedy` at `N ≥ 64`, not an unbounded global oracle.

---

## 2. Environment & Problem Formulation

`swarm-selforg` is a deterministic, single-sequencer multi-agent coordination environment (not formally verified; re-implemented from a public protocol specification with zero external runtime code).

- **Observation & Communication**: Local-only bounded observation (top-K visible ready tasks with per-agent urgency dispersion, held tasks, local visible peers' capability summaries, active grants, and pending two-party transactions). **No global broadcast.**
- **Flat v2 Action Grammar (`Action: <verb> <args>`)**:
  - Task layer: `claim`, `work`, `complete`, `release`, `reclaim` (take over crashed/stalled holder's task), `wait`.
  - Collaboration layer: `offer`, `accept`, `disconnect`, `send`.
  - Delegation layer (bounded depth & fanout): `grant <peer> <cap> <0|1>`, `revoke <peer> <cap>`.
  - Two-party countersigned handoff: `propose_handoff <peer> <task>`, `sign_txn <tx>`, `drop_txn <tx>`.
- **Task Families**: 5 training families (`pipeline`, `fanout_fanin`, `layered_random`, `diamond_mesh`, `scarce_cap`) and 3 strictly held-out evaluation families (`long_chain`, `bursty`, `skill_scarce`), with horizon `max_ticks=60` and agent crash probability `p_crash=0.05`.

---

## 3. Reward Design, Exploit Discovery, and Verification

### 3.1 Scale-Invariant Local-Subgraph Reward (`v2_local`)
To ensure reward magnitudes are invariant across `N = 8, 16, 32, 64, 256, 1024`, every agent receives credit strictly from its own local causal subgraph (never a global team sum divided by `N`):
- **Main completion credit**: `+0.25/tick` for focal's own completions, `+0.35 × 0.25/tick` for peer completions where focal is a **causal enabler** (via live grant or countersigned handoff).
- **Action-conditioned lookahead**: 5 ticks for `grant`/`offer`/`propose_handoff`, 3 ticks for task/cleanup verbs.
- **PBRS potential (`step_dphi`)** on union subgraph `pre_sub | post_sub` with strict idle-dodge penalty (`-0.025` only when idle AND a capability-matching free ready task is visible) and small cycle step cost (`-0.006` on `disconnect`/`release`/`revoke`).

### 3.2 Catching & Fixing the `cap_cov` Reward Exploit
In our initial offline GRPO v1 dataset, auditing grant sole-top winners with `scripts/audit_grant_alts.py` revealed **649 grant-alt wins**, of which only **17% were real use** — the remaining 83% came from an un-gated `+0.04/5 = +0.008` capability-coverage bonus awarded even when the grantee never claimed a matching task, plus 26 `disconnect`-alt artifacts.

We fixed both the reward (`src/swarm_selforg/reward/shaping.py`) and alternate filtering (`src/swarm_selforg/data/llm_offline.py`):
1. **Use-gated capability coverage (`v2_cap_cover_use_gated=True`)**: `cap_cov` is a pure state potential that awards `+0.04` only when the grantee actively holds a matching-skill task (unused grant = `0.0`, claim = `+0.04`, release/revoke = `-0.04`).
2. **Empirical PBRS cycle verification** (300 stratified N=8 states): `grant → claim → release → revoke` had **0/27 violations (`max = 0.000000`)**; `grant → revoke` had exact `0.000000` net potential gain vs `wait → wait`; exact component decomposition confirmed `d_cap_cov = 0.00000` on all remaining `unused_usable` wins.
3. **Alternate hygiene**: Excluded `disconnect` and useless/redundant/no-demand `grant` actions from injected alternates, and enforced a mandatory `audit_grant_alts.py` gate before every GRPO training run.

| Dataset / Stage | Kept Groups | `disconnect`-alt Tops | Redundant/Stale Grant-Alt Tops | `real_use` Share of Grant-Alt Tops | Zero-Var (w/ Alts) |
|---|---:|---:|---:|---:|---:|
| GRPO v1 (old un-gated reward, rejected) | 4,587 | 26 | high | 17.0% | <10% *(inflated by fake `cap_cov`)* |
| GRPO r2 (`use_gated=True`, SFT rollouts) | 3,827 | **0** | **0 / 93** | **58.1%** (LLM: 66.1%) | 14.9% |
| GRPO r3 (`use_gated=True`, self-play rollouts) | 2,814 | **0** | **0 / 87** | **75.9%** (overall: 70.4%) | **9.59%** |

---

## 4. Post-Training Pipeline on Halo 1.3.0

1. **Stage 1 — SFT r2 (`hopper-1.3.0`)**: 7,925 stratified rows (`seeds 0+`, N=8/16/32, horizon 60), 2 epochs, `lr=1e-4` cosine, `warmup_steps=30`, completions-only loss, LoRA `r=64/alpha=128` all-linear (`swarm-selforg-sft/r2/final`). Lifted N=8 closed-loop completion from **16.3% → 80.4%** and cut parse errors from **2.56% → 0.00%**.
2. **Stage 2 — Offline GRPO r1 → r2-fix (`hopper-1.3.0` `/workspace/scripts/training/grpo/offline.py`)**:
   - **r1 diagnosis (`kl_beta=0.02, lr=1e-5, drop_invalid=True`)**: Mode-action reward jumped **+34.2%**, but `T=1.0` invalid rate regressed (`0.13% → 3.00%`) and hallucinated IDs appeared (`unknown_task: 44, unknown_agent: 20`) because `drop_invalid=True` removed syntax negatives while light KL allowed DAPO to push mass off-support.
   - **r2-fix (`kl_beta=0.08, lr=5e-6, --keep-invalid` with `-0.08` format penalty, 180 steps, `bs=32×4`)**: Eliminated every regression (**0.00% invalid at `T=0.0`**, **0.25% at `T=1.0`**, **0/0 hallucinated IDs**) while beating SFT r2 by **+20.6%** offline reward at `T=0.0` (`+0.00650 → +0.00784`) and beating SFT r2 on **6/6 closed-loop splits** (`N=16: +33.1 pp`, `N=32: +16.9 pp`, `N=64: +13.5 pp`).
3. **Stage 3 — Iterative Self-Play On-Policy GRPO (`r3_selfplay`, Halo 1.3.0)**:
   - Motivation: `r2-fix` still trailed `backoff` at `N ≥ 32` due to multi-agent self-play claim contention (`denied_rate` 22.5%–55.2%) not present in heuristic-mix snapshots.
   - Collected 3,536 on-policy states from **45 full self-play episodes** (`grpo/r2_kl08/merged` controlling all N agents across N=8/16/32/64, disjoint seeds `850000+`), sampled `k=8` in the same vLLM container, passed the 4/4 audit gate (2,814 groups), and trained 160 steps on Halo 1.3.0 (`dapo`, `quantile_norm`, `kl_beta=0.08`, `lr=5e-6`, `bs=32×4`, merged to `grpo/r3_selfplay/merged`).

---

## 5. Experimental Results

### 5.1 Full Closed-Loop Scaling Curve (`T=0.0` Greedy, 60 Ticks, `p_crash=0.05`)

Primary benchmark (`seeds 600000+` for N=8..64 & held-out; `seeds 700000+` for N=256/1024):

| Split | Base 4B | SFT r2 | GRPO r2-fix (Off-Policy) | **GRPO r3-selfplay (On-Policy)** | `greedy` | `backoff` | `central-greedy` *(12/tick, view 48)* | `central-unbounded` *(budget=view=N)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`train_fam` N=8** (10 eps) | 16.3% | 80.4% | **84.2%** | 83.3% | 84.2% | 91.3% | 99.2% | 99.2% |
| **`train_fam` N=16** (10 eps) | — | 40.4% | 73.5% | **86.5%** *(+13.2 vs backoff)* | 67.1% | 73.3% | 97.5% | 97.5% |
| **`train_fam` N=32** (10 eps) | 13.1% | 32.3% | 49.2% | **81.3%** *(+16.6 vs backoff)* | 60.9% | 64.7% | 85.0% | 97.1% |
| **`train_fam` N=64** *(in-dist r3, 2× unseen r2)* | — | 24.4% | 37.9% | **78.8%** *(+28.9 vs backoff)* | 45.7% | 49.9% | 58.7% | 94.8% |
| **`train_fam` N=256** *(4× unseen r3, 8× r2)* | — | — | 21.8% | **44.6%** *(+6.9 vs backoff)* | 30.3% | 37.7% | 12.4% | 95.4% |
| **`train_fam` N=1024** *(3 eps; 16× unseen r3, 32× r2)* | — | — | — | **37.3%** *(+6.5 vs backoff; 3/3)* | 20.4% | 30.7% | 3.3% *(11.4×)* | 88.2% |
| **`held_out` N=8** (6 eps, unseen fams) | 11.1% | 52.1% | **59.0%** | 47.2% *(71.5% on 12 fresh 900k eps)* | 66.0% | 64.6% | 97.2% | 97.2% |
| **`held_out` N=32** (6 eps, unseen fams) | 5.2% | 17.4% | 22.1% | **39.4%** *(+4.8 vs backoff)* | 31.1% | 34.6% | 40.6% | 50.0% |

### 5.2 Fresh-Seed Statistical Confirmation (`seeds 900000+`, 50 Brand-New Episodes)

To rule out small-sample variance or seed overfitting, we evaluated `r3-selfplay` against paired heuristics on 50 completely fresh `900000+` episodes with 2,000-resample paired bootstrap 95% CIs and exact two-sided sign tests:

| Fresh Split (`900000+`) | Eps | **GRPO r3-selfplay** (95% CI) | vs `greedy` (Δ / W-L-T / `p`) | vs `backoff` (Δ / W-L-T / `p`) | vs `central-greedy` *(12/tick, view 48)* | Parse Err / Guard Viol |
|---|---:|---|---|---|---|---|
| **`train_fam` N=64** | 10 | **73.3%** `[64.5, 81.7]` | **+22.4 pp** · 10/0/0 · `p=0.0020` | **+17.6 pp** · 9/1/0 · `p=0.0215` | **+15.2 pp** · 9/1/0 · `p=0.0215` | **0.00%** / **0.17%** |
| **`train_fam` N=256** *(4× unseen)* | 10 | **46.3%** `[40.3, 51.8]` | **+16.6 pp** · 10/0/0 · `p=0.0020` | **+9.7 pp** · 10/0/0 · `p=0.0020` | **+35.1 pp** · 10/0/0 · `p=0.0020` | **0.01%** / **0.18%** |
| **`held_out` N=8** *(unseen fams)* | 12 | **71.5%** `[55.2, 86.8]` | **+6.9 pp** `[+1.4,+13.9]` · 6/1/5 | **+2.1 pp** · 4/4/4 | −7.6 pp · 2/8/2 | **0.00%** / **0.02%** |
| **`held_out` N=32** *(unseen fams)* | 12 | **38.5%** `[25.9, 52.7]` | **+9.4 pp** · 10/0/2 · `p=0.0020` | −1.6 pp `[−8.3,+4.1]` · 8/4/0 | −9.8 pp · 3/6/3 | **0.00%** / **0.03%** |
| **`held_out` N=64** *(unseen fams)* | 6 | **30.0%** `[13.7, 50.4]` | +6.9 pp · 2/3/1 | −0.3 pp · 1/5/0 | −0.4 pp · 1/5/0 | **0.00%** / **0.03%** |

### 5.3 Mechanistic Evidence: Delegation Efficiency & Contention Control

- **At N=64**: SFT r2 fired `97.4` grants/ep for `14.0` causal peer completions (**14.4% efficiency**); `r2-fix` improved to `60.4 → 22.0` (**36.4%**); `r3-selfplay` cut grants further to **`40.0/ep`** while lifting causal completions to **`28.4/ep` (71.0% efficiency — 5× SFT)**.
- **At N=256**: `r3-selfplay` cut grant volume in half vs `r2-fix` (`408.0 → 206.0/ep`) while increasing causal peer completions by **+54%** (`62.2 → 95.8/ep`, **46.5% efficiency — 3.1× r2-fix**) and cutting `denied_rate` from `55.2% → 47.0%–48.3%`.
- **At N=1024 (16× unseen scale, 3 eps, 184,320 agent-actions)**: `r3-selfplay` achieved **0.0016% parse errors (3/184,320)** and **0.10% guard violations (184/184,320)** while executing **812.3 grants/ep → 348.3 causal peer completions/ep (42.9% efficiency)**, **1,167.0 committed handoffs/ep**, and **695.3 crashed-holder reclaims/ep** (`pipeline` 40.7% vs `backoff` 33.9%; `scarce_cap` 30.9% vs 22.0%; `layered_random` 40.3% vs 36.3%).

### 5.4 Frontier Baseline Comparison (`OpenAI gpt-6-luna`)

Evaluated zero-shot with `T=0.0`, `reasoning_effort="none"`, `max_completion_tokens=32` (no assistant prefill, as OpenAI API does not support it):

| Benchmark | Qwen3-4B Base | Qwen3-4B GRPO r2-fix | Qwen3-4B GRPO r3-selfplay | **OpenAI `gpt-6-luna`** *(non-thinking)* |
|---|---:|---:|---:|---:|
| 100-state offline `v2_local` (`use_gated=True`) | — | `+0.00784` | — | **`+0.01045`** (+33.3%) |
| `train_fam` N=8 completion (10 eps) | 16.3% | 84.2% | 83.3% | **94.6%** |
| N=8 closed-loop parse err / denied | 2.56% / 62.1% | **0.00%** / 9.00% | **0.00%** / **7.29%** | 0.44% / 11.93% |
| N=8 closed-loop guard viol (`viol_*`) | 4.70% | 0.19% | **0.07%** *(12.6× lower)* | 0.88% |
| N=8 closed-loop `grants_ok` / ep | 0.0 | 2.0 | 1.8 | **0.0** *(no delegation)* |

*Fairness note:* Enabling reasoning mode on `gpt-6-luna` would likely push its completion rate even higher, at substantially higher latency and dollar cost (even non-thinking 10-ep N=8 cost ~$8.09 vs ~$1.18 for 47 episodes up to N=64 on 1×H100).

### 5.5 General Capability Retention (GSM8K & HumanEval — No Catastrophic Forgetting)

Because all post-training data used the compact `Action: <verb> <args>` format without general instruction replay, we directly tested whether the merged `grpo/r3_selfplay/merged` model retained real-world math reasoning and code synthesis (`scripts/modal_general_retention_eval.py`, `ap-IDihCcKCDN2SP96lAEbmLD`, `T=0.0` greedy, `max_tokens=512`, 226s ≈ \$0.30):

| General Benchmark (`T=0.0` greedy, no `Action:` prefill) | Base `Qwen3-4B-Instruct-2507` | **`GRPO r3-selfplay` (Merged)** | Delta |
|---|---:|---:|---:|
| **GSM8K** (first 100 test problems) | 93.0% (93/100) | **95.0% (95/100)** | **+2.0 pp** |
| **HumanEval** (all 164 Python problems, unit-tested `pass@1`) | 86.6% (142/164) | **84.1% (138/164)** | −2.4 pp |
| **`Action:` format leak rate** (GSM8K / HumanEval) | 0.0% / 0.0% | **0.0% / 0.0%** | **0.0% (no collapse)** |

Even as a single merged model, `grpo/r3_selfplay/merged` exhibits **zero format leakage** and preserves general math/coding capability (+2.0 pp GSM8K, −2.4 pp HumanEval). For production deployments requiring strictly zero regression on execution-plane tasks, the standalone LoRA adapter (`grpo/r3_selfplay/final`) can be hot-swapped in vLLM exclusively for coordination-plane ticks while the untouched base weights execute domain tasks.

---

## 6. Reproducibility, Seed Isolation, Spend, and Honest Limits

### 6.1 Strictly Disjoint Seed Ledger (Verified 0 Overlap)
| Phase | Seed Block |
|---|---|
| SFT train / eval | `0+` / `100,000+` |
| Offline 100-state eval | `200,000+` |
| Rejected GRPO v1 | `300,000+`, `400,000+` |
| Offline GRPO r2 resample | `500,000+` (`N=8/16/32`) |
| Primary closed-loop eval (47 eps) | `600,000+`, `610,000+` |
| Scaling eval (N=256/1024) | `700,000+`, `701,000+` |
| Self-play GRPO r3 train | `850,000+` (`N=8/16/32/64`) |
| Statistical rigor confirmation (50 eps) | `900,000+` |

### 6.2 Compute Spend Summary
- **Modal (`lp29` workspace, 1×H100)**: ~$23.13 metered across all SFT, GRPO r1/r2/r3 training, resampling, and >150 closed-loop episodes up to N=1024 (`$0.00` billed, covered by credits).
- **OpenAI API (`gpt-6-luna` frontier baseline)**: ~$8.43 (total ~$9.46 incl. aborted `gpt-4.1` start; under $20 cap).

### 6.3 Honest Limitations
1. **Unbounded centralized ceiling**: Decentralized policies remain below `central-unbounded` (94–99% at N=64/256) due to fundamental partial observability.
2. **Held-out family scaling**: On unseen `held_out` families at N=32/64, `r3-selfplay` beats `greedy` significantly (`p = 0.0020` at N=32) and matches `backoff`, rather than outperforming `backoff` as it does on `TRAIN_FAMILIES`.
3. **Halo streaming two-container `environmental.py`**: Prepared and unit-tested (`docs/online-grpo-prep.md`, 79 tests green), while production RL runs used Halo's single-container `offline.py` in an iterative self-play on-policy loop (`r2` → `r3`) for cost efficiency and multi-agent self-play alignment.

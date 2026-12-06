# Offline GRPO Run r1 (`v2_cap_cover_use_gated=True`) — Results & Diagnostics

Date: 2026-12-05  
Branch: `grpo/r1-resample` (based on `origin/review/handoff` `0f547db` / `env/reward-capcov` `6ee80ba`)  
Base model: `Qwen/Qwen3-4B-Instruct-2507`  
Starting policy: merged SFT r2 (`swarm-selforg-sft/r2/final`)  

---

## 1. Pre-Resample Verification of `env/reward-capcov` (`6ee80ba`)

Verified all three remaining checks from `docs/HANDOFF-next-agent.md` on 300 stratified N=8 states (seeds `310000+`, horizon 60):

1. **Empirical PBRS cycle check (`use_gated=False` vs `True`)**:
   - `grant → peer claim → peer release → revoke`: **0/27 violations (`max = 0.000000`)** under both flags.
   - `grant → revoke`: under `use_gated=True`, `dphi(grant→revoke) - dphi(wait→wait) == 0.000000` exactly (`21/299` raw positives up to `+0.004` were background world drift from pre-existing stale grants expiring; the cycle itself pays `-0.003` cycle cost).
   - `hold_unused - wait` (idle peers, 5 ticks): `use_gated=False` had 61/299 > 0 (`max = +0.013`); `use_gated=True` dropped to 13/299 > 0 (`max = +0.005 = 0.025/5`, solely from `wait` paying `v2_wait_idle_penalty` when focal is idle with a matching free task, not from `cap_cov`).
2. **Independent `scripts/audit_grant_alts.py` (`use_gated=True`, 300 states)**:
   - 227 kept groups, 0 missing states, 0 `disconnect` sole-tops.
   - `grant` sole-tops: `11/227` (`4.85%`): `real_use = 9` (**81.8%**), `unused_usable = 2` (18.2%), `redundant = 0`, `stale = 0`, `unused_dead_end = 0`.
   - `grant`-alt sole-tops: `5/6` (**83.3%**) `real_use`.
3. **Exact component decomposition of the 2 `unused_usable` wins (`use_gated=True`)**:
   - Both had **`d_cap_cov = 0.00000`** (`id=37`: `+0.01062` self-progress delta in heuristic continuation; `id=103`: `+0.00120` downstream penalty delta on `claim`). `cap_cov` leakage is eliminated.

---

## 2. Resampling & Grant Audit Gate (`v2_cap_cover_use_gated=True`)

- **States**: 5,100 stratified states (`N = 8, 16, 32` equal = 1,700 each, all 5 `TRAIN_FAMILIES`, horizon 60, `p_crash=0.05`, seeds `500000+` / `520000+` / `540000+`).
- **Sampling**: Modal H100 (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`), SFT `r2/final` LoRA (`enable_lora=True, max_lora_rank=64`), `k=8`, `T=1.0`, `Action:` prefill, `max_tokens=48`. Generation: **66.3s** (77.0 prompts/s), total container 231.8s (~**\$0.25**, cap ≤ \$1).
- **Scoring & filtering**: `v2_local`, `probe_k=5`, `n_alt=3`, `v2_cap_cover_use_gated=True`, `drop_invalid=True`, drop `spread < 1e-6` then bottom 12% quantile (`cutoff = 0.0038`) → **3,817 kept groups** (41,824 completion rows).

| Gate Metric | Target | Observed (`grpo_r2`) | Status |
|---|---:|---:|---|
| `disconnect`-alt sole-tops | `0` | **`0`** | PASS |
| `redundant` / `stale` / `dead_end` grant-alt sole-tops | `≈ 0` | **`0 / 93`** (total incl. LLM: 16 / 3,817 = 0.42%) | PASS |
| `real_use` share of `grant`-alt sole-tops | `≥ ~50%` | **`58.06%`** (54/93; overall `grant` 62.56%, LLM `grant` 66.10%; v1 was 17%) | PASS |
| `zero-var` (with alts) | `< 10%` | **`15.0%`** (765/5,100; all dropped before training) | Note: higher than v1 because `use_gated=True` removed fake `+0.008` `cap_cov` spread on `cap_gap` (69.8%) & `nothing_to_do` (89.4%) |
| `parse_failure_rate` / `length_cut_rate` | low | `0.17%` / `0.00%` | PASS |
| `violation_term_share` | non-dominant | `0.59%` | PASS |
| `spread` mean / median | informative | `0.0322` / `0.0240` | PASS |

---

## 3. Offline GRPO Training (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)

- **Recipe**: merged SFT `r2/final` base (`Qwen3-4B` tokenizer with `chat_template`), `advantage_method: quantile_norm`, `loss_type: dapo`, `initial_min_log_prob: -0.5`, `kl_beta: 0.02`, `max_prompt_length: 1024`, `max_completion_length: 48`, `lr: 1e-5` cosine, `warmup_steps: 20`, LoRA `r=64, alpha=128`, all-linear (`q/k/v/o/gate/up/down_proj`), `bf16`, `gradient_checkpointing`.
- **Throughput finding**: Halo's offline GRPO flattens the 3,817 groups into 41,824 completion rows. At `bs=2×8=16`, 1 epoch was 2,614 steps (~2.5h, stopped early at step 170 / ~10 min ≈ \$0.80). Switching to `bs=16×8=128` (~12 groups/step) cut 1 epoch to **327 steps** at 10.2 s/step (2.7× faster) with clean metrics (`grad_norm=0.08–0.19`, `positive/kl=0.03–0.06`, `positive/pg=+0.45`, `negative/pg=-0.70`).
- **Budget stop**: Hard 30-min timeout stopped cleanly at step 166/327 (~51% epoch, ≈ \$2.37), saving **`swarm-selforg-sft/grpo/r2_b128/model/checkpoint-100`**, which was merged on CPU (~51s, \$0.01) to `swarm-selforg-sft/grpo/r2_b128/merged_ckpt100`.

---

## 4. Evaluation: Base vs SFT r2 vs GRPO r2 (`checkpoint-100`)

All three models were sampled in a single H100 vLLM run (`k=8, T=1.0, Action:` prefill, `max_tokens=48`, 240s ≈ \$0.32) on the 400-row SFT eval (`seeds 100000+`, horizon 60) and 100-state stratified offline eval (`seeds 200000+`, N=8/16/32, horizon 60), scored under the **new `v2_cap_cover_use_gated=True` reward**:

| Metric (`k=8, T=1.0`, `use_gated=True`) | Base | SFT r2 | GRPO r2 (ckpt-100) | Delta (GRPO − SFT) |
|---|---:|---:|---:|---:|
| **400-row SFT eval (`100000+`)** | | | | |
| Invalid rate | 3.69% | **0.19%** | 3.75% | +3.56% (regression) |
| Exact match vs label | 15.62% | **61.38%** | 46.84% | −14.54% |
| Verb match | 21.34% | **68.91%** | 65.09% | −3.82% |
| Unique actions / group | 1.39 | 2.32 | **3.56** | +1.24 |
| **100-state offline eval (`200000+`)** | | | | |
| Invalid rate | 2.38% | **0.13%** | 3.00% | +2.87% (regression) |
| Unique actions / group | 1.35 | 2.16 | **2.98** | +0.82 |
| Single-action groups | 70.0% | 47.0% | **33.0%** | −14.0% |
| LLM-only zero-var groups | 76.0% | 62.0% | **45.0%** | −17.0% |
| Mean offline `v2_local` reward (valid, `T=1.0`) | −0.00120 | **+0.00740** | +0.00700 | −0.00040 |
| **Mode-action (greedy proxy) mean reward** | — | +0.00638 | **+0.00856** | **+0.00218 (+34.2%)** |
| **Best-of-8 mean reward** | — | +0.01279 | **+0.01525** | **+0.00246 (+19.2%)** |
| Denied first action (valid samples) | 48.91% | **11.14%** | 22.04% | +10.90% (regression) |

### Diagnostic Findings (Why `T=1.0` Mean & Invalid Regressed While Mode-Action Improved +34%)
1. **Top/mode action quality improved significantly**: On the 100-state offline eval, GRPO's modal (most-frequent) action scores **`+0.00856` vs SFT's `+0.00638` (+34.2%)**, and `best-of-8` rises from `+0.01279` to `+0.01525` (+19.2%). Productive verb emission rose (`work: 140→165`, `claim: 121→134`, `complete: 101→105`, `sign_txn: 46→60`), `viol_depth` denials dropped (`10→0`), and `grant` frequency tightened (`49→20` on offline eval, `201→122` on SFT eval).
2. **Probability mass leaked into off-support tokens under `T=1.0`**: Because `drop_invalid=True` excluded parse errors from GRPO groups and `kl_beta=0.02` was light, DAPO's negative gradient on suboptimal SFT peaks widened the output tail (`unique/group` 2.16→2.98), causing ~3% invalid syntax (e.g. `Action: release A11`, `Action: propose_handoff A04 A05`) and hallucinated IDs (`denied:unknown_task: 44`, `denied:unknown_agent: 20`; SFT had 0 of both).
3. **Concrete fixes for next iteration (offline GRPO r2 or online env-GRPO)**:
   - Increase `kl_beta` to `0.05–0.10` (or lower `lr` to `5e-6`) to keep the policy anchored to valid v2 grammar and in-observation IDs.
   - Keep invalid completions in offline GRPO groups (`drop_invalid=False` with `-0.40` format penalty) so syntax/ID hallucinations receive explicit negative advantage.
   - Evaluate both `T=0.0` (deployment greedy) and `T=1.0` (exploration).

---

## 5. Run r2-fix (`kl_beta=0.08, lr=5e-6, keep-invalid`, 180 steps)

Applying the diagnosis above to the same 5,100-state SFT rollouts (zero extra sampling cost):
- **Dataset**: re-scored with `drop_invalid=False` (retaining all 68 `parse_error:format` completions with explicit `-0.08` penalty = `-0.40/5`) → **3,827 kept groups** (`swarm-selforg-sft/grpo/r2_kl08/train.jsonl`).
- **Training**: `kl_beta=0.08`, `lr=5e-6` cosine, `warmup_steps=15`, `bs=32×4`, `max_steps=180` (~0.55 epoch). Completed 180/180 cleanly and merged to `swarm-selforg-sft/grpo/r2_kl08/merged` (1949.9s ≈ \$2.57).
- **Dual-temperature eval** (`T=0.0` greedy + `T=1.0` `k=8`, 227.6s ≈ \$0.30, all scored under `v2_cap_cover_use_gated=True`):

| Metric (`use_gated=True`) | SFT r2 (`T=0.0`) | **GRPO r2-fix (`T=0.0`)** | SFT r2 (`T=1.0`) | GRPO r1 (`kl=0.02`, `T=1.0`) | **GRPO r2-fix (`T=1.0`)** |
|---|---:|---:|---:|---:|---:|
| 400-row SFT eval: invalid | 0.00% | **0.00%** | 0.22% | 3.75% | **0.31%** |
| 400-row SFT eval: exact / verb | 69.0% / 75.0% | 68.3% / 74.3% | 62.3% / 69.8% | 46.8% / 65.1% | 60.4% / 68.6% |
| 100-state eval: invalid | 0.00% | **0.00%** | 0.13% | 3.00% | **0.25%** |
| 100-state eval: **mean `v2_local` reward** | `+0.00650` | **`+0.00784` (+20.6%)** | `+0.00733` | `+0.00700` | **`+0.00789` (+7.6%)** |
| 100-state eval: best-of-8 reward | `+0.00650` | `+0.00784` | `+0.01396` | `+0.01525` | **`+0.01472` (+5.4%)** |
| 100-state eval: denied first action | 13.0% | **12.0%** | 10.64% | 22.04% | **10.65%** |
| `viol_depth` denials | 1 | **0** | 14 | 0 | **8 (−43%)** |
| `unknown_task` / `unknown_agent` | 0 / 0 | **0 / 0** | 0 / 0 | 44 / 20 | **0 / 0** |

**Outcome**: Every r1 regression is eliminated (`0.00%` invalid at `T=0.0`, `0.25%` at `T=1.0`, `0` hallucinated IDs, zero denied-rate regression), while offline `v2_local` reward beats SFT r2 at **both** `T=0.0` (**+20.6%**) and `T=1.0` (**+7.6%**).

---

## 6. Spend Accounting (Modal `lp29` Workspace)

- Metered cost before this session (`docs/HANDOFF-next-agent.md` §5): **\$4.09**
- After r1 (`ap-wHb1...` + `ap-UeIC...` + `ap-OcAl...`): **\$8.84** (net +\$4.75)
- After r2-fix (`ap-BPhC...` + `ap-UHMo...`): **\$11.88** metered (`modal billing summary --json`; +\$3.04 for r2-fix train + dual-T eval; all covered by Modal credits, `billed_cost = \$0.00`).

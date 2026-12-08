# Submission (`ft-mistral`)

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`
- Team lead: `@PatrickEleeve`
- Branch of the public fork that holds the final code: `ft-mistral`

## What changed and why

We post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` with a **2-stage Halo 1.3.0 Light-SFT + Online Multi-Turn Environmental GRPO recipe** on Modal (`1× H100` for Light-SFT, `2× H100` for colocated Halo `environmental.py` + vLLM 0.32.0 with full-weight NCCL sync, LoRA targeting only the language tower `.*language_model\.layers\.\d+\.(self_attn\..*|mlp\..*)` so the Pixtral vision tower remains bit-identical).

Our controlled 4-point ablation on `Ministral-3-8B` uncovered a sharp phase transition in SFT dosage before Online RL:
1. **Base `Ministral-3-8B`**: `30.95%` unseen-seed `N=64/256` completion, GSM8K `75.0%`, HumanEval `81.10%`.
2. **Heavy SFT (2 epochs, `lr=1e-4`) → Offline GRPO**: severe overfitting (`21.29%`, `-9.66 pp` completion; HumanEval `-12.81 pp`).
3. **Pure Zero-SFT Online Env-GRPO (30 steps, `$5.93`)**: avoids regression (`44.49%`, `+13.54 pp`, GSM8K `82.0%`, HumanEval `80.49%`), but stalls on large-scale coordination without action-prior warm-start.
4. **Surgical Light-SFT (80 steps = 0.16 epoch, `lr=2e-5`, `$0.34`) → 45-step Online Multi-Turn Env-GRPO (360 full 60-tick episodes, `beta=0.05`, `lr=5e-6`, `$7.90`, `0.0%` truncation)**: explodes to **`81.46%` (+50.51 pp / 2.63× Base, `0.000%` parse errors, `0.155%` guard violations)** while **improving** both GSM8K (`75.0% -> 88.0%`, `+13.0 pp`) and HumanEval (`81.10% -> 83.54%`, `+2.44 pp`) with `0.0%` format leak.

## Result

Headline metric: **81.46%** vs **30.95%** base `mistralai/Ministral-3-8B-Instruct-2512-BF16` (**+50.51 pp / 2.63×**) unseen-seed multi-agent DAG task completion across 10 disjoint `900000+` episodes (`standard8b`, 1× H100, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `bfloat16`, `max_model_len=3072`, `limit_mm_per_prompt={"image":0}`, `temperature=0.0`, `max_tokens=24`, `p_crash=0.05`, `max_ticks=60`):

- `train_fam N=64` (5 unseen eps, `900000..900004`): **36.56% -> 92.60%** (+56.04 pp, `0.000%` parse errors; `100.0%` on `diamond_mesh`, `95.3%` `layered_random`, `94.8%` `pipeline`, `91.1%` `fanout_fanin`, `81.8%` `scarce_cap`)
- `train_fam N=256` (5 unseen eps, `901000..901004`, 8× unseen scale): **25.34% -> 70.31%** (+44.97 pp, `0.000%` parse errors — nearly `2×` decentralized `backoff` `36.6%` and `6.3×` budgeted `central-greedy` `11.2%`; `central-unbounded` upper bound `94.21%`)
- `Clean Judge-Mirror Verification` (zero volumes, pulling `Patrick34811/swarm-selforg-ministral3-8b-online-grpo` directly from public HF Hub): **82.53%** (`N=64`: `92.92%`, `N=256`: `72.14%`, `0.001%` parse err, `841.5s`, exit 0)
- `train_fam N=1,024` (32× unseen scale, 3 eps `701000..701002`): **55.90%** (`pipeline` `63.54%`, `layered_random` `59.80%`, `scarce_cap` `44.37%`, `0.0000%` parse err — `1.82×` `backoff` `30.7%` and `16.9×` budgeted `central-greedy` `3.3%`)
- `held_out` unseen topologies: `N=8` **56.95%**, `N=32` **47.74%**, `N=64` **44.44%** (`bursty` `98.96%`)
- `GSM8K` general retention (100 test, no `Action:` prefill): **75.0% -> 88.0%** (**+13.0 pp**, `0.0%` leak)
- `HumanEval` general retention (164 Python `pass@1`, no `Action:` prefill): **81.10% -> 83.54%** (**+2.44 pp**, vs `-12.81 pp` with heavy SFT, `0.0%` leak)
- `SwarmCodeBench N=8..1024` (real-task dual-plane Python synthesis, same 8B weight): **100.0% DAG / 100.0% live unit tests** at `N=16` (12/12), `N=32` (24/24), `N=64` (48/48), `N=256` (144/144, 24 ticks), `N=512` (288/288, 25 ticks), and **`N=1,024` (384/384 modules in 30 ticks, `0.00%` parse err)** (`N=8`: `66.67%` = 4/6 due to 1 crash with 0 reclaims).
- `5-Domain N=1,024` (1,920 real Python modules across ETL, Graph, SQL, Financial Ledger, Full-Text Search): **100.00% DAG / 96.56% (1,854/1,920) live unit tests** (`etl` 100%, `graph` 100%, `sql` 82.81%, `ledger` 100%, `search` 100%, `0.00%` parse err, 29.8 avg ticks).
- `Full 20-ep Aligned standard` (`10×N=64` + `10×N=256`, `900000..900009` & `901000..901009`, public HF Hub): **29.55% [25.48, 33.67] -> 81.41% [73.51, 88.57]** (**+51.86 pp / 2.76×**, `20/20` wins, two-sided sign test `p < 1e-5`, `0.000%` parse err, `0.157%` guard viol; `N=64`: `94.17%`, `N=256`: `68.66%`)
- `Controlled 8B vs. 8B Cross-Family Comparison (20 eps)`: exact-matched 45-step `Qwen/Qwen3-8B r1` reaches `57.13% [52.62, 61.34]` (`Ministral-3-8B` wins `18/20`, `p=0.0004`); extended 90-step `Qwen/Qwen3-8B r2` reaches `65.29% [59.95, 70.53]` (`Ministral-3-8B` wins `18/20`, `p=0.0004`; Base `Qwen3-8B` GSM8K/HE `90.0%/83.54% -> 90.0%/84.76%`).
- `15-Seed Rigor Audit @ N=64 (95% Bootstrap CIs, deterministic simulator)`:
  - Guard-Off clean completion: Base `18.89% [12.6, 24.5]` (`281` corrupted tasks) vs `Ministral-3-8B online_r2` **`82.71% [68.4, 93.0]`** (`63` corrupted, 4.5× fewer) vs `Qwen3-4B r4` **`71.60% [64.1, 78.9]`** (`0` corrupted!).
  - No-`Action:`-Prefill parity: `Ministral-3-8B` **`93.89% [89.3, 97.5]`** (`0.0%` parse err), `Qwen3-8B r2` `73.13% [67.3, 78.3]`, `Qwen3-4B r4` `65.59% [58.5, 73.1]`.
  - Parameter-shift robustness (fixed action vocabulary): `tight_ttl=2 + freeze` `86.84%`, `single_claim=1 + d=1` `93.23%`, `long_ttl=8` `87.43%`.
  - Self-org dynamics: Load Gini `0.510 -> 0.437` (`Qwen3-4B`: `0.347`, `Qwen3-8B`: `0.523`), Crash Peer Recovery `49.06% -> 65.95%` (`Qwen3-4B`: `65.85%`, `Qwen3-8B`: `59.67%`).
- `SwarmCodeBench-Strict` (unsaturated, 164 distinct HumanEval tasks, `N=256`, `p_crash=0.10`, scarce `s2=10%`, **ZERO `ref_code` fallback — strict cascading failure**): Base `55.49%` (91/164) → `Ministral-3-8B online_r2` **`64.63%`** (106/164, `100%` DAG) | `Qwen3-4B r4` **`67.68%`** (111/164, `248 grants`) | `Qwen3-8B r2` **`69.51%`** (114/164, `100%` DAG).

## How to reproduce

```bash
python3 projects/swarm-selforg/scripts/run_submission_eval.py --model Patrick34811/swarm-selforg-ministral3-8b-online-grpo --suite standard8b --seed-offset 0
```

Runs on 1× H100 on the unmodified public Halo vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) with zero extra pip installs (~13.4 minutes for the fine-tuned 8B model; ~15 minutes for the base 8B model via `--model mistralai/Ministral-3-8B-Instruct-2512-BF16`). Full 2-stage training commands on Modal (`$0.34` Light-SFT + `$7.90` Online Env-GRPO = `$8.24` total) are in `finetune.command` in `competition/submission.yaml`.

## What it builds on

- White Circle Halo v1.3.0 (`https://github.com/whitecircle/halo`)
- `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`)

## Limits

- **Why 2-stage 8B models emit `0` peer `grant`s (vs. `248` on 4-stage `Qwen3-4B`)**: This reflects training-recipe differences rather than parameter count. `Qwen3-4B` used 2-epoch SFT + Offline GRPO + homogeneous Self-Play GRPO (where both grantor and grantee were trained policies), whereas both 8B models used 0.16-epoch Light-SFT (because 2-epoch SFT regressed Ministral-3-8B HumanEval by `-12.81 pp`) + single-focal Online Env-GRPO against scripted teammates. Under use-gated grant rewards (`v2_cap_cover_use_gated=True`), single-focal RL against heuristic peers favors high-throughput local `claim/work` (`81.41%` 20-ep Headline) and prunes rare bilateral `grant`s to 0. Multi-focal / homogeneous online self-play after Light-SFT is left to future work.
- **Simulator scope & parameter shifts**: All metrics are measured in our deterministic clean-room Python simulator (zero `loxeon-runtime` code). Parameter-shift tests (`tight_ttl`, `single_claim`, `long_ttl`) vary rule parameters under a fixed action vocabulary rather than introducing new primitives; self-organization dynamics vary across models (e.g., `Qwen3-8B` Load Gini `0.523` ≈ Base `0.510`).
- **Template vs. distinct coding**: The 5-domain `N=1,024` sweep replicates 6 parameterized templates across 64 microservices per domain; `SwarmCodeBench-Strict` (164 distinct HumanEval tasks, zero `ref_code` fallback, strict cascading failure) provides the unsaturated distinct-problem benchmark (`64.63%` Ministral vs `55.49%` Base).
- `central-greedy` is budget-bounded (`12/tick, view 48`); `central-unbounded` (`budget=view=N`) remains an upper bound.

## Acknowledgment

- Rules read and accepted by: @PatrickEleeve, 2026-12-07

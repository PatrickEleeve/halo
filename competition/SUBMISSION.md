# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`
- Team lead: `@PatrickEleeve`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `Qwen/Qwen3-4B-Instruct-2507` with **Halo 1.3.0** across a 4-stage curriculum—heuristic SFT warm-start (`r2`), stabilized Offline GRPO (`r2-fix`, `kl_beta=0.08`, `--keep-invalid`), Iterative Self-Play GRPO (`r3_selfplay`), and true **Online Multi-Turn Env-GRPO (`r4_online` via Halo 1.3.0 `environmental.py` + colocated vLLM 0.32.0 with 0.000 nats NCCL weight-sync parity)**—so 8 to 1,024 autonomous agents self-organize dependency-constrained task DAGs under strict $O(d)$ local observability, zero global broadcast, dynamic peer-mesh formation (`offer`/`accept`), atomic capability lending (`grant`/`revoke`), and 5% node crashes (`reclaim`). This raises unseen-seed `N=64/256` DAG completion from **4.75% (base)** to **61.87% (13.0×)**, scales zero-shot 16× to `N=1,024` (**40.48%**, 12.3× budgeted `central-greedy`, 0.0033% parse errors), beats decentralized `backoff` on unseen `held_out N=32/64` topologies, preserves general capabilities (`GSM8K` 94.0%, `HumanEval` 85.37%, 0.0% format leak), and completes 100% of DAG modules in 29 ticks with **81.25% live Python unit-test pass rate vs 2.60% base** on 1,024-agent `SwarmCodeBench` (384 real Python modules).

## Result

Headline metric: **61.87%** vs **4.75%** base `Qwen/Qwen3-4B-Instruct-2507` (**+57.12 pp / 13.0×**) unseen-seed multi-agent DAG task completion across 20 disjoint `900000+` episodes (1× H100, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `bfloat16`, `max_model_len=4096`, `temperature=0.0`, `max_tokens=24`, `p_crash=0.05`, `max_ticks=60`):

- `train_fam N=64` (10 unseen eps, `900000..900009`): **5.62% -> 70.89%** (+65.27 pp; 9/10 wins vs `backoff` `p=0.0215`, grant efficiency 73.4%)
- `train_fam N=256` (10 unseen eps, `901000..901009`, 4× unseen scale): **3.88% -> 52.85%** (+48.97 pp; +6.55 pp over `r3_selfplay`, 10/10 wins vs `backoff`/`greedy`/`central-greedy` `p=0.0020`, grant efficiency 72.3%)
- `train_fam N=1024` (3 unseen eps, `701000..701002`, 16× unseen scale): **40.48%** (+3.18 pp over `r3_selfplay`, 3/3 wins vs `backoff` 30.7%, `greedy` 20.4%, and budgeted `central-greedy` 3.3% [12.3×]; `central-unbounded` upper bound 88.2%; 0.0033% parse errors across 184,320 actions)
- `held_out N=32` & `N=64` (unseen topologies): **41.67%** & **35.85%** (both beating decentralized `backoff` and `greedy`, 0.000% parse errors)
- `SwarmCodeBench N=8..1024` (real-task dual-plane Python coding, `r4_online` vs base): **100.0% DAG** across all 7 scales; at `N=1,024` (384 modules): **81.25% (312/384) live unit tests passed vs 2.60% (10/384) base** (31.3×) in **29 ticks** (17% faster than `r3`'s 35 ticks), 517 peer grants, 17 crash reclaims, 0.00% parse errors
- `SwarmCodeBench 5-Domain N=1,024` (1,920 real Python modules across ETL, Graph, SQL, Financial Ledger, Full-Text Search): **`r4_online` achieves 100.0% DAG (1,920/1,920) and 91.04% live unit tests (1,748/1,920; 22.1× Base's 4.11% = 79/1,920)** with 2,752 peer grants, 110 crash reclaims, 0.00% parse errors, and 31.0 avg ticks (including **100.0% = 384/384** on Search and **98.18% = 377/384** on Financial Ledger)
- `GSM8K` (100 test, no `Action:` prefill): **93.0% -> 94.0%** (+1.0 pp, 0.0% leak) | `HumanEval` (164 Python `pass@1`): **86.6% -> 85.37%** (-1.23 pp, +1.27 pp recovery over `r3`, 0.0% leak)
- `15-Seed Rigor Audit @ N=64 (95% Bootstrap CIs, deterministic simulator)`:
  - **Guard-Off clean completion**: **`71.60% [64.1, 78.9]`** with **`0` corrupted tasks across all 15 episodes (2,880 tasks)** and `0.137%` unchecked violations (vs `281` corrupted tasks on Base `Ministral-3-8B`).
  - **No-`Action:`-Prefill parity**: **`65.59% [58.5, 73.1]`** (`0.000%` parse err).
  - **Parameter-shift robustness (fixed action vocabulary)**: `tight_ttl=2 + freeze` `71.56%`, `single_claim=1 + d=1` `83.54%`, `long_ttl=8` `74.65%`.
  - **Self-org dynamics**: strongest load balance across all tested models (**Load Gini `0.347`**, `91.3%` active participation, **Crash Peer Recovery `65.85%`**).
- `SwarmCodeBench-Strict` (unsaturated, 164 distinct HumanEval tasks, `N=256`, `p_crash=0.10`, scarce `s2=10%`, **ZERO `ref_code` fallback — strict cascading failure**): **`67.68%` (111/164) strict cascade**, `97.56%` DAG, `84.15%` raw tests, and the **only model emerging bilateral peer `grant` chains (`248 grants`, `157 reclaims`)** compared against 2-stage 8B controls (`Ministral-3-8B` `64.63%`, `0` grants; `Qwen3-8B` `69.51%`, `0` grants).

## How to reproduce

```bash
python3 projects/swarm-selforg/scripts/run_submission_eval.py --model Patrick34811/swarm-selforg-qwen3-4b-grpo-r4-online --suite standard --seed-offset 0
```

Runs on 1× H100 (or any 16+ GB GPU with vLLM) on the unmodified public Halo vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) with zero extra pip installs (~16 minutes for the fine-tuned model, verified end-to-end in a clean judge-mirror container pulling directly from HuggingFace Hub: `61.91%` overall, `0.002%` parse errors; ~15 minutes for the base model via `--model Qwen/Qwen3-4B-Instruct-2507`). Full end-to-end training recipes on Modal H100 are in `projects/swarm-selforg/scripts/modal_selfplay_collect_sample.py`, `modal_offline_grpo.py`, and `modal_online_grpo.py` (using `projects/swarm-selforg/configs/halo/env-grpo-qwen3-4b-instruct-2507.yaml`).

## What it builds on

- White Circle Halo v1.3.0 (`https://github.com/whitecircle/halo`)
- `Qwen/Qwen3-4B-Instruct-2507` (`https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507`)

## Limits

- `central-greedy` models a realistic budgeted central coordinator (12 actions/tick, 48-task view); an idealized `central-unbounded` oracle (`budget=view=N`) remains an upper bound (`88.2%` at `N=1,024`).
- `r4_online` improves substantially on large-scale zero-shot (`+6.55 pp` at `N=256`, `+3.18 pp` at `N=1,024`), unseen held-out topologies (`+3.17 pp` at `N=32`, `+5.85 pp` at `N=64`), `HumanEval` (`+1.27 pp`), and `SwarmCodeBench N=1,024` convergence speed (29 vs 35 ticks, 517 vs 576 grants), with minor trade-offs on `train_fam N=64` (`-2.41 pp`, still 9/10 `p=0.0215` vs `backoff`) and `held_out N=8` (`-1.71 pp`).

## Acknowledgment

- Rules read and accepted by: @PatrickEleeve, 2026-12-06

# Handoff: swarm-selforg SFT → offline GRPO → online GRPO (for the next agent)

Written 2026-12-05 3:55 PM CT by Grok Bot. Repo: https://github.com/PatrickEleeve/swarm-selforg (local clone `/workspace/swarm-selforg`).

## 1. Goal, deadline, hard rules
- **Goal:** train Qwen3-4B-Instruct-2507 to coordinate in the decentralised swarm env (v2 primitives, `v2_local` reward). Pipeline: SFT (done) → offline GRPO → online env-GRPO → scaling eval → frontier baseline → writeup.
- **Deadline: 2026-12-13 11:59 PM PT.**
- **Rules:**
  - No `git push` without Tony's explicit OK. Local branches are fine.
  - No HF upload. Never commit data (`data/`, `*.jsonl`, `states.pkl`) or `patches/`.
  - Secrets never go in files or commits (Modal token lives only in `~/.modal.toml`).
  - The private runtime project stays private: no its code, text, or internal names in the repo.
  - Make no formal-verification claims.
  - Budget caps (Tony): resample ≤ **$1**; offline GRPO train + eval ≤ **$4**; frontier baseline ≤ **$20**. Use Modal `timeout=` to enforce caps; stop early rather than overspend.
  - Writeup must state the **central-scheduler budget** whenever centralized vs decentralized numbers are compared. `central-greedy` defaults to 12 assignments/tick and view 48. With `budget = view = N`, central wins at N=256/1024 (~0.96/0.91 vs backoff ~0.46/0.37).
  - Commit identity: `-c user.name="Grok Bot" -c user.email="bot@example.invalid"` (or your own neutral identity).

## 2. Branches and commits (local clone)
| Branch | Commit | State |
|---|---|---|
| `main` | 1e926bf | initial; untouched |
| `review/round3-fixes` | 894eccc | pushed; SFT data spec `docs/HANDOFF-sft-data.md` |
| `env/sft-data` | 3cdd0e5 | Neon; SFT data generator |
| `review/sft-fixes` | 72a2ed8 | **pushed**; SFT label fixes + Halo SFT config + `docs/sft-run-r2.md` |
| `review/reward-capcov` | 8398794 | **pushed**; `docs/HANDOFF-reward-capcov.md` + `scripts/audit_grant_alts.py` |
| `env/reward-capcov` | 6ee80ba | **Neon, pushed**; reward fix + `docs/reward-capcov-report.md` |
| `review/grpo-r1` | 6ee80ba (no new commits) | local; intended home for `docs/grpo-run-r1.md` |
| `review/handoff` | this doc | local, **not pushed** |

### Review of env/reward-capcov 6ee80ba (partial)
Verified by me:
- `ruff check .` is clean and `pytest -q` gives 74 passed, 1 skipped.
- Diff read in full (`shaping.py`, `llm_offline.py`):
  - New `unmet_demand(world)` counts OPEN ready tasks plus held tasks whose holder lacks the cap.
  - `cap_cov` is gated on that demand.
  - With `v2_cap_cover_use_gated=True`, `cap_cov` counts `+v2_cap_cover_unit` per live grant whose grantee currently holds a matching-skill task. This is a pure state potential.
  - `stale_grants` = grants with no unmet demand whose grantee is not holding a matching task.
  - A redundant grant now gets the idle-dodge penalty.
  - `alternates()` drops `disconnect` and any grant that fails 3 usefulness checks.
  - `score_states` meta now includes `id` and `N`.
- My analytic read: `cap_cov` and `stale` don't depend on the subgraph, so their per-tick `step_dphi` sum telescopes exactly. A grant→revoke cycle therefore nets ≤ 0 (revoke step cost −0.006). Under `use_gated=True`, an unused grant is worth 0, so there's no incentive to hoard it. With no unmet demand a stale grant costs −0.008, so revoking nets +0.002, which is the right cleanup incentive. Under `use_gated=False`, an unused grant keeps +0.04 while unmet demand exists, which is an incentive to hold useless grants. Hence I lean `use_gated=True`.

NOT verified:
- The empirical PBRS cycle script `/workspace/halo-research/review/grpo-r1/pbrs_check.py` was written but failed to spawn (no output). Rerun it:
  `cd /workspace/halo-research/review/grpo-r1 && PYTHONPATH=/workspace/swarm-selforg/src /tmp/ssvenv/bin/python pbrs_check.py /workspace/halo-research/grpo-data/pilot/states.pkl 300`
  Expect grant→revoke ≤ 0, hold-unused − wait ≤ 0 under True, and grant,claim,release,revoke ≈ 0 + step costs.
- Neon's audit numbers (250 N=8 states with surrogate completions: real_use 41.7% False / 60% True; redundant/stale 0) and the CPU checks (12/12 PASS; argmax grant sole-top 22.0→14.5%).
- **Why `unused_usable` grants still win 40–50%** is open. Decompose them with `/workspace/halo-research/review/grpo/audit_grants.py`, which splits reward into main_done / dphi_cap_cov / stale / progress / penalties. Under `use_gated=True` an unused grant has 0 cap_cov, so remaining wins should come from continuation or opponent-penalty deltas.

## 3. Commands and layout
- **Venv:** `/tmp/ssvenv/bin/python` with modal, ruff and pytest. Use `PYTHONPATH=/workspace/swarm-selforg/src`. /tmp may vanish on box refresh; recreate with `python -m venv` and `pip install modal ruff pytest -e /workspace/swarm-selforg`.
- **Modal:** `env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET /tmp/ssvenv/bin/modal run <script>`. The token is in `~/.modal.toml`.
  - Spend check: `... modal billing summary --json` → `metered_cost`. It lags, so also estimate from container seconds × ~$4.74/h (H100 + 4 CPU + 32 GiB).
- **Image:** `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`
  - vLLM LoRA: `enable_lora=True, max_lora_rank=64`, `LoRARequest("sft",1,"/mnt/out/r2/final")`, `llm.chat(..., continue_final_message=True, add_generation_prompt=False)`.
  - Halo trainer (TRL HfArgumentParser) rejects `warmup_ratio`; use `warmup_steps`. The output_dir must not exist yet.
- **Volumes:**
  - `swarm-selforg-sft`:
    - `r2/final`: SFT LoRA adapter + tokenizer.
    - `r2/model/checkpoint-{900,992}`, `r2/train.log`.
    - `grpo/v1/`: old-reward dataset, **do not train on it**.
    - `grpo/{pilot,full}`: raw completions.
  - `swarm-selforg-smoke-hf`: HF cache.
- **Scripts (outside the repo, not ruff-clean):**
  - `/workspace/halo-research/review/sft/modal_sft.py`: SFT train + eval (base vs SFT, k=8).
  - `/workspace/halo-research/review/sft/{prep_eval,score_eval}.py`; eval prompts `eval/prompts.jsonl`, `eval/states100.pkl`.
  - `/workspace/halo-research/review/grpo/collect.py`: stratified states. Usage: `collect.py OUT N_PER_N 8,16,32 60 SEED_BASE`. Sets horizon 60.
  - `/workspace/halo-research/review/grpo/modal_sample.py`: vLLM + LoRA k-sampler, 12 min timeout. Usage: `--prompts --out-dir --tag`.
  - `/workspace/halo-research/review/grpo/score.py`: n_alt=3, drop spread<1e-6, global 12% quantile drop, stats. Usage: `score.py DIR 0.12 7`.
  - `/workspace/halo-research/review/grpo/audit_grants.py`, `make_v2.py`: v1 audit and filter.
- **Repo scripts:**
  - `scripts/audit_grant_alts.py --states A.pkl [B.pkl] --jsonl scored.jsonl --workers 7`
  - `scripts/run_v2_cpu_checks.py --out docs/v2-cpu-checks.md --n-states 300`
  - `scripts/gen_sft_data.py`
- **Data on box (not in git):**
  - `/workspace/halo-research/grpo-data/`: v1 and v2 datasets (old reward; superseded) plus `audit/`.
  - `/tmp/sftC/sft_{train,eval}.jsonl`: SFT data, 7925 / 400 rows.
- **Push recipe (only after Tony OKs):** `git -c credential.helper='!gh auth git-credential' push https://github.com/PatrickEleeve/swarm-selforg.git <branch>:<branch>`
- **Seed blocks:**
  - SFT train: 0+
  - SFT eval: 100000+
  - Offline 100-state eval: 200000+
  - GRPO v1: 300000+ and 400000+
  - **Resample: 500000+**

## 4. Remaining plan
1. **Finish the review**:
   - Run `pbrs_check.py`.
   - Explain the `unused_usable` wins.
   - Pick the flag. The default lean is `v2_cap_cover_use_gated=True`. To apply it in the off-repo scripts, monkeypatch `swarm_selforg.runner.branch.ShapingCfg = lambda: ShapingCfg(v2_cap_cover_use_gated=True)`, or better, add a CLI flag.
2. **Resample (≤ $1)**, same pipeline as v1:
   - Model: SFT `r2/final`, k=8, T=1.0, `Action:` prefill, max_tokens 48.
   - States: N=8/16/32 equal, all families, horizon 60 (`lo.ENV_CFG["max_ticks"]=60`).
   - Scoring: n_alt=3, `score_group` v2_local probe_k=5, drop spread<1e-6, then bottom 12%. Seeds 500000+, ~5,100 states, target ~4.5k kept groups.
   - v1 cost ~$0.30 for 5,100 states.
   - **Gate:** redundant/stale grant tops ≈ 0; real_use ≥ ~50% of grant-alt tops (`audit_grant_alts.py`); zero-var with alts < 10%; no disconnect-alt tops. If it fails, stop.
3. **Offline GRPO (≤ $4 incl. eval)**, 1 epoch on H100:
   - Start from SFT r2 (merge the adapter into the base so sampler and policy agree), base `configs/halo/offline-grpo-qwen3-4b-instruct-2507.yaml`.
   - Recipe: `advantage_method: quantile_norm`, `loss_type: dapo`, `initial_min_log_prob: -0.5`, `kl_beta: 0.02`, `max_prompt_length: 1024`, `max_completion_length: 48`, `learning_rate: 1e-5`, cosine, `warmup_steps: 20`.
   - LoRA r64 / alpha128 / all-linear, bs 2×8, gradient_checkpointing, fresh output dir.
   - Estimate ~25–35 min ≈ $2.5–3.
4. **Eval**: base vs SFT vs GRPO on the 400-row SFT eval plus the 100-state offline eval (seeds 200000+).
   - Metrics: invalid rate, exact match, unique actions/group, single-action groups, LLM-only zero-var, mean offline reward under the **new** reward (re-score SFT too), denied first action, per-verb emission.
   - Optional: closed-loop N=8/N=32 rollouts vs backoff.
5. **Online env-GRPO** with `configs/halo/env-grpo-qwen3-4b-instruct-2507.yaml`. Fix the horizon mismatch first: the yaml / `llm_offline.ENV_CFG` use 30 but SFT uses 60. Note `halo_env/env.py` builds `ShapingCfg()` with defaults, so set the chosen flag there too.
6. **ICRN scaling eval**: completion rate vs N for model vs heuristics, with the central-budget caveat.
7. **Frontier-model baseline** (≤ $20) on the same eval.
8. **Writeup** `docs/grpo-run-r1.md`, then the final report. Push only with Tony's OK.

## 5. Spend so far (Modal, metered; credits cover it)
| Item | Cost |
|---|---|
| Before SFT work (smoke etc.) | $1.56 |
| SFT r1 (failed) + r2 + base-vs-SFT eval | $2.36 |
| GRPO v1 sampling (pilot 300 + full 5,100 states) | ≈ $0.50 est. from container time (billing showed +$0.23 then lagged) |
| Reward audit, v2 filter, review | $0 (CPU) |
| **Month metered at 3:55 PM CT** | **$4.09** (summary fluctuates as credits post) |
No Modal job is running (`modal app list` showed none).

## 6. Key results so far
- **SFT r2** (16.7 min, loss 2.8→0.07), base → SFT:
  - 400-row eval: invalid 3.4%→0.2%, exact match 14.8%→63.3%, verb match 21.0%→70.6%, unique/group 1.37→2.41.
  - 100-state offline eval: single-action groups 74%→37%, LLM-only zero-var 81%→43%, denied first 51.7%→9.8%.
- **GRPO v1 (old reward)**: 4,587 kept groups, but 649 groups were won by random `grant` alternates. Only 17% of those were real use; the rest came from +0.008 = `v2_cap_cover_unit`/5 coverage. 26 disconnect-alt wins were artifacts. This led to the reward fix in 6ee80ba. Details are in `docs/HANDOFF-reward-capcov.md`.

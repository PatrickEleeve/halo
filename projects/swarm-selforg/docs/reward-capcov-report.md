# Reward `cap_cov` & Alternate Injection Fix Report (`env/reward-capcov`)

## 1. Summary of Fixes
1. **Unmet-demand `cap_cov` (§3.1, `reward/shaping.py`)**: Added `unmet_demand(world)` counting only `OPEN` ready tasks (`holder is None`) plus `CLAIMED`/`RUNNING` ready tasks whose current holder lacks the required capability. Capable claims reduce `unmet_demand` and never earn a coverage windfall.
2. **`stale_grants` alignment (§3.1, `reward/shaping.py`)**: Aligned `stale_grants` with `unmet_demand`, counting an outgoing grant as stale iff `edge.cap not in unmet_demand` **and** `edge.grantee` is not currently holding a matching `CLAIMED`/`RUNNING` task. Dead-end grants therefore score strictly `<= wait`, and `grant -> revoke` cycles telescope to `<= 0` in both unmet-demand and stale regimes.
3. **Redundant-grant idle-dodge closure (`reward/shaping.py`)**: A redundant `grant` (to a peer that already holds `cap`) when the focal agent is idle with a locally visible matching free task now incurs `v2_wait_idle_penalty`, closing the idle-dodge loophole.
4. **Use-gated coverage switch (§3.2, `ShapingCfg.v2_cap_cover_use_gated`)**: Implemented inside `local_subgraph_potential` (pure state potential, PBRS-safe, `grant -> revoke` nets `<= 0` both with and without use). **Default is `False`** to preserve anticipatory coverage for `pipeline` tasks and compatibility with `test_review_v2.py::test_pbrs_cycles_net_zero_shaping`; can be flipped to `True` in config for stricter use-only gating (see audit table below).
5. **Alternate filtering (§3.3 & §3.4, `data/llm_offline.py`)**: `alternates()` now drops all `disconnect` actions and any `grant` failing the 3 usefulness checks (peer lacks cap, `unmet_demand[cap] > 0`, peer has free claim slot or blocked/lost-cap hold), across all alternate sources (`greedy`, `backoff`, `legal`). `legal_actions()` remains unchanged. Added `id` and `N` to `score_states` row `meta` for direct `scripts/audit_grant_alts.py` compatibility.

## 2. `scripts/audit_grant_alts.py` Results (250 Stratified N=8 States, Surrogate Completions + `n_alt=3`)

| Config | Kept groups | Zero-var | Spread med | `grant` sole-top share | By src (`llm` / `alt`) | `real_use` share | `redundant` | `stale` | `unused_usable` | `unused_dead_end` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Pre-fix Modal v1 (§0) | 4587 | — | — | 14.2% (649) | 0 / 649 | 17.0% | 31% | 1% | 16% | 25% |
| **Fix (`use_gated=False`, default)** | 185 | 16.0% | 0.0228 | **6.49% (12)** | 0 / 12 | **41.7% (5/12)** | **0%** | **0%** | 50.0% (6) | 8.3% (1) |
| **Fix (`use_gated=True`)** | 184 | 16.4% | 0.0231 | **5.43% (10)** | 0 / 10 | **60.0% (6/10)** | **0%** | **0%** | 40.0% (4) | **0%** |

- Both `redundant` and `stale_or_no_demand` drop to **0%**; dead-end grants are eliminated (1/12 under `False`, 0/10 under `True`).
- If Modal resampling under `use_gated=False` still shows high `unused_usable` among `grant` alt sole-tops, flipping `v2_cap_cover_use_gated=True` raises `real_use` share to 60%+ with negligible effect on zero-var rate (+0.4 pp) and spread median (+0.0003).

## 3. SFT `best_of_k` Label Diff (§4, 150 Stratified States)

Comparing sole-top winners under old all-active demand vs new `unmet_demand`:
- `use_gated=False`: 106 active sole-top groups; action flip **15.1%** (16/106), verb flip **13.2%** (14/106). Old `grant` sole-tops: 32 → **11 flipped (34.4%)**, mostly `grant -> None` (6, dead-end grants dropped to tie/no-win) and `grant -> claim` (2); new `grant` sole-tops = 21.
- `use_gated=True`: action flip **17.8%** (19/107), verb flip **16.8%** (18/107); old `grant` sole-tops flipped **40.6%** (13/32).
- **Assessment**: The flip on `grant` is substantial (34.4%), removing dead-end `grant` labels from `best_of_k`. Since `r2/final` SFT already trained successfully and only 25% of SFT came from `best_of_k` (and offline GRPO is being resampled cleanly with the fixed reward), **SFT regeneration is optional unless post-resampling eval shows residual dead-end `grant` bias**; skipped in this ticket per §4.

## 4. CPU Regression Checks (`docs/v2-cpu-checks.md`, Before vs After)
- **Exploit-bot check (12/12 PASS)**: `spam` `v2_local` drops further (N=8 `scarce_cap` seed 0: `-0.0030` → `-0.0108`; N=32 `scarce_cap` seed 0: `-0.0029` → `-0.0111`), widening the gap vs `backoff`.
- **300-state argmax**: zero-var **1.0%** (was 1.3%), spread median **0.0452** (was 0.0441), violation share **0.06%**.
  - `grant` sole-top share dropped **22.0% → 14.5%** (43/297), `claim` rose **15.9% → 17.5%** (#1), `work` **10.8% → 11.1%**, `release` **1.7% → 2.0%**, `revoke` **1.0% → 1.3%**, `accept` **1.0% → 1.3%**.
  - L5 above-median coverage improved on `can_handoff -> propose_handoff` (16.7% → **26.7%**), `hoarding -> release` (35.0% → **40.0%**), `holder_crashed -> reclaim` (18.2% → **27.3%**), `offer_received -> accept` (51.5% → **54.5%**).

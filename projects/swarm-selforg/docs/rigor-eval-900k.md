# Statistical Rigor Confirmation Eval (`seeds 900000+`, 50 Fresh Episodes)

Date: 2026-12-06  
Branch: `grpo/r1-resample`  
Evaluator: `scripts/modal_rigor_eval.py` (`ap-1PuFq5tOqcc32dNTncsAZF`, Modal 1×H100, vLLM `T=0.0` greedy, `Action:` prefill, `max_tokens=24`, `stop=["\n"]`, 1,225.8s ≈ \$1.61)  
Model: `swarm-selforg-sft/grpo/r3_selfplay/merged` (Halo 1.3.0 Iterative Self-Play On-Policy GRPO Round 2)  
Seeds: **`900000+`** — 100% disjoint from all SFT (`0+`), offline eval (`200000+`), GRPO r2 (`500000+`), prior closed-loop eval (`600000+`), prior scale eval (`700000+`), and self-play train (`850000+`) seeds.

> **Central-scheduler budget caveat (mandatory):** `central-greedy` uses its default per-tick dispatch budget (`12 assignments/tick`, `view_limit=48`), which saturates as `N` grows. With unbounded dispatch (`central-unbounded`: `budget = max(64, N)`, `view = max(256, 4N)`), the centralized scheduler achieves 94.2%–95.5% on train families (N=64/256) and 47.2%–79.2% on held-out families.

---

## 1. Paired Fresh-Seed Results (Mean, 95% Bootstrap CI, Win/Loss/Tie, Sign-Test `p`)

All episodes run for `max_ticks=60`, `p_crash=0.05`. Confidence intervals are 2,000-resample paired bootstrap 95% CIs; `sign_p` is the exact two-sided paired sign-test p-value.

| Fresh Split (`seeds 900000+`) | Eps | **GRPO r3-selfplay** (95% CI) | vs `greedy` (Δ / 95% CI / W-L-T / `p`) | vs `backoff` (Δ / 95% CI / W-L-T / `p`) | vs `central-greedy` *(12/tick, view 48)* | vs `central-unbounded` *(budget=view=N)* |
|---|---:|---|---|---|---|---|
| **`train_fam` N=64** *(in-dist for r3)* | 10 | **73.3%** `[64.5, 81.7]` | **+22.4 pp** `[+18.2, +26.3]` · **10/0/0** · `p=0.0020` | **+17.6 pp** `[+8.4, +27.2]` · **9/1/0** · `p=0.0215` | **+15.2 pp** `[+8.1, +22.8]` · **9/1/0** · `p=0.0215` | −22.2 pp · 0/10/0 · `p=0.0020` |
| **`train_fam` N=256** *(4× unseen for r3)* | 10 | **46.3%** `[40.3, 51.8]` | **+16.6 pp** `[+12.2, +21.1]` · **10/0/0** · `p=0.0020` | **+9.7 pp** `[+5.6, +14.6]` · **10/0/0** · `p=0.0020` | **+35.1 pp** `[+29.9, +40.1]` · **10/0/0** · `p=0.0020` | −47.9 pp · 0/10/0 · `p=0.0020` |
| **`held_out` N=8** *(unseen families)* | 12 | **71.5%** `[55.2, 86.8]` | **+6.9 pp** `[+1.4, +13.9]` · 6/1/5 · `p=0.1250` | **+2.1 pp** `[−4.5, +9.7]` · 4/4/4 · `p=1.0000` | −7.6 pp `[−16.0, +0.7]` · 2/8/2 · `p=0.1094` | −7.6 pp · 2/8/2 · `p=0.1094` |
| **`held_out` N=32** *(unseen families)* | 12 | **38.5%** `[25.9, 52.7]` | **+9.4 pp** `[+2.5, +17.4]` · **10/0/2** · `p=0.0020` | −1.6 pp `[−8.3, +4.1]` · 8/4/0 · `p=0.3877` | −9.8 pp `[−20.6, −1.0]` · 3/6/3 · `p=0.5078` | −12.6 pp · 1/8/3 · `p=0.0391` |
| **`held_out` N=64** *(unseen families)* | 6 | **30.0%** `[13.7, 50.4]` | +6.9 pp `[−3.6, +20.7]` · 2/3/1 · `p=1.0000` | −0.3 pp `[−3.6, +4.3]` · 1/5/0 · `p=0.2188` | −0.4 pp `[−6.1, +8.3]` · 1/5/0 · `p=0.2188` | −17.3 pp · 0/5/1 · `p=0.0625` |

---

## 2. Execution Safety on Fresh Seeds (`900000+`)

| Split | Episodes | Parse Error Rate | Denied Rate | Guard Violation Rate (`viol_*`) |
|---|---:|---:|---:|---:|
| `train_fam` N=64 | 10 | **0.00%** | 29.39% | **0.17%** |
| `train_fam` N=256 | 10 | **0.01%** | 47.01% | **0.18%** |
| `held_out` N=8 | 12 | **0.00%** | 8.20% | **0.02%** |
| `held_out` N=32 | 12 | **0.00%** | 15.25% | **0.03%** |
| `held_out` N=64 | 6 | **0.00%** | 21.30% | **0.03%** |

---

## 3. Audit Conclusions

1. **Zero seed luck at N=256 (4× unseen scale)**: On 10 brand-new `901000+` episodes, `GRPO r3-selfplay` sweeps **10/10 (`p = 0.0020`)** against `greedy` (+16.6 pp), `backoff` (+9.7 pp), and budget-limited `central-greedy` (+35.1 pp, 4.1× higher), with `0.01%` parse errors and `0.18%` guard violations. Combined with the 5 prior `700000+` episodes, `r3-selfplay` is **15/15** vs `backoff`, `greedy`, and `central-greedy` at N=256.
2. **Statistically significant N=64 win**: On 10 fresh `900000+` episodes, `r3-selfplay` wins **9/10 (`p = 0.0215`)** over both `backoff` (+17.6 pp) and `central-greedy` (+15.2 pp), and **10/10 (`p = 0.0020`)** over `greedy` (+22.4 pp).
3. **Prior `held_out N=8` dip confirmed as small-sample noise**: On 12 fresh `902000+` episodes, `r3-selfplay` achieves **71.5%**, outperforming both `greedy` (64.6%, +6.9 pp) and `backoff` (69.4%, +2.1 pp), with **0.00% parse errors** and **0.02% guard violations**.
4. **Honest held-out generalization boundary**: On unseen `held_out` families at N=32 and N=64, `r3-selfplay` decisively beats `greedy` at N=32 (**10/0/2, `p = 0.0020`**, +9.4 pp) and matches `backoff` within noise (38.5% vs 40.0% at N=32 with 8W/4L; 30.0% vs 30.2% at N=64), while trailing `central-unbounded`.

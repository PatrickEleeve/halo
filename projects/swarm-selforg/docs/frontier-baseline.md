# Frontier Model Baseline (`gpt-6-luna` vs Base vs SFT r2 vs GRPO r2-fix vs Heuristics)

Date: 2026-12-05  
Branch: `grpo/r1-resample`  
Runner: `scripts/run_frontier_baseline.py` (stdlib HTTPS, canonical `SYSTEM_PROMPT` + `user_turn(obs)`, `T=0.0`, `max_completion_tokens=32`, `reasoning_effort="none"`, hard budget guard `--max-usd 16.5`)  
Target Frontier Model: OpenAI **`gpt-6-luna`** (zero-shot; no task-specific fine-tuning or assistant-turn prefill)

> **Central-scheduler budget caveat (mandatory):** `central-greedy` uses its default per-tick dispatch budget (`12 assignments/tick`, `view_limit=48`), which saturates as `N` grows. With unbounded dispatch (`central-unbounded`: `budget = max(64, N)`, `view = max(256, 4N)`), the centralized scheduler achieves `99.2%` on `train_fam` `N=8` (and `94.8%–97.5%` at `N=16..64`, `95.4%` at `N=256`, `83.0%` at `N=1024`).

---

## 1. Mode A — 100-State Offline Eval (`T=0.0`, `v2_local`, `v2_cap_cover_use_gated=True`)

Dataset: `data/grpo_r2_eval/states100.pkl` (`off_*` IDs, seeds `200000+`, horizon `60`, `N=8/16/32`), scored with `score_group(..., rule="v2_local", probe_k=5, shaping=ShapingCfg(v2_cap_cover_use_gated=True))` matching `docs/grpo-run-r1.md`.

| Policy / Model (`T=0.0`, `use_gated=True`) | Mean `v2_local` Reward | Invalid Rate | Denied First Action | `viol_depth` | `unknown_task` / `unknown_agent` |
|---|---:|---:|---:|---:|---:|
| SFT r2 (`Qwen3-4B`, `Action:` prefill) | `+0.00650` | `0.00%` | `13.0%` | `1` | `0 / 0` |
| GRPO r2-fix (`Qwen3-4B`, `Action:` prefill) | `+0.00784` | `0.00%` | **`12.0%`** | `0` | `0 / 0` |
| Frontier `gpt-4.1` *(zero-shot, offline only)* | `+0.00996` *(valid: `+0.01313`)* | `15.00%` *(bare `wait`)* | `18.8%` | `0` | `0 / 0` |
| **Frontier `gpt-6-luna` *(zero-shot, no prefill)*** | **`+0.01045`** | **`0.00%`** | `19.0%` | **`0`** | **`0 / 0`** |

- **`gpt-6-luna` offline verb distribution (100 states)**: `work: 31`, `wait: 24`, `claim: 22`, `complete: 16`, `sign_txn: 5`, `reclaim: 2` (`0` parse errors, `0` hallucinated IDs).
- **`gpt-6-luna` offline gain**: `+0.01045` beats GRPO r2-fix (`+0.00784`) by **`+33.3%`** and SFT r2 (`+0.00650`) by **`+60.8%`**, while GRPO r2-fix maintains a lower denied-first-action rate (`12.0%` vs `19.0%`).

---

## 2. Mode B — Closed-Loop `N=8` `train_fam` (10 Episodes, Seeds `600000..600009`)

Suite: all 10 `train_fam` `N=8` episodes from `scripts/modal_closed_loop_eval.py` (`pipeline`, `fanout_fanin`, `layered_random`, `diamond_mesh`, `scarce_cap` × 2 each; `max_ticks=60`, `p_crash=0.05`).

### 2.1 Overall Comparison (`train_fam` `N=8`, 10 eps)

| Policy / Model | Completion Rate (`G`) | Parse Err | Denied Rate | Guard Viol (`viol_*`) | Grants OK / ep | Causal Peer Done / ep | Handoffs / ep | Reclaims OK / ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-4B`) | `16.3%` | `2.56%` | `62.08%` | `4.70%` | `0.0` | `0.0` | `0.0` | `0.2` |
| SFT r2 (`Qwen3-4B`) | `80.4%` | `0.00%` | `10.94%` | `0.46%` | `4.2` | `2.1` | `7.8` | `8.7` |
| **GRPO r2-fix (`Qwen3-4B`)** | **`84.2%`** | **`0.00%`** | **`9.00%`** | **`0.19%`** | `2.0` | `1.2` | `3.3` | `6.1` |
| **Frontier `gpt-6-luna` *(zero-shot)*** | **`94.6%`** | `0.44%` | `11.93%` | `0.88%` | `0.0` | `0.0` | `0.0` | `2.7` |
| `greedy` (heuristic) | `84.2%` | — | — | — | — | — | — | — |
| `backoff` (heuristic) | `91.3%` | — | — | — | — | — | — | — |
| `central-greedy` *(12/tick, view 48)* | `99.2%` | — | — | — | — | — | — | — |
| `central-unbounded` *(budget=view=N)* | `99.2%` | — | — | — | — | — | — | — |

### 2.2 Per-Episode Breakdown (`gpt-6-luna`, `N=8` `train_fam`)

| Seed | Family | `G` (Done / Tasks) | Deadline Miss | Ticks | Actions | Parse Err | Denied | Guard Viol | Reclaims OK |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `600000` | `pipeline` | `87.5%` (21/24) | `33.3%` | `35` | `280` | `0` | `29` | `3` | `5` |
| `600001` | `pipeline` | `83.3%` (20/24) | `23.5%` | `43` | `344` | `0` | `30` | `4` | `1` |
| `600002` | `fanout_fanin` | **`100.0%`** (24/24) | `0.0%` | `28` | `224` | `0` | `27` | `2` | `2` |
| `600003` | `fanout_fanin` | `87.5%` (21/24) | `30.0%` | `48` | `384` | `4` | `37` | `1` | `3` |
| `600004` | `layered_random` | `87.5%` (21/24) | `14.3%` | `38` | `304` | `0` | `33` | `0` | `5` |
| `600005` | `layered_random` | **`100.0%`** (24/24) | `0.0%` | `32` | `256` | `4` | `40` | `3` | `0` |
| `600006` | `diamond_mesh` | **`100.0%`** (24/24) | `0.0%` | `40` | `320` | `0` | `44` | `4` | `4` |
| `600007` | `diamond_mesh` | **`100.0%`** (24/24) | `0.0%` | `32` | `256` | `2` | `39` | `2` | `5` |
| `600008` | `scarce_cap` | **`100.0%`** (24/24) | `0.0%` | `39` | `312` | `1` | `35` | `5` | `1` |
| `600009` | `scarce_cap` | **`100.0%`** (24/24) | `0.0%` | `35` | `280` | `2` | `39` | `2` | `1` |
| **Mean / Total** | **10 eps** | **`94.6%`** | **`10.1%`** | **`37.0`** | **`2,960`** | **`0.44%`** | **`11.93%`** | **`0.88%`** | **`2.7 / ep`** |

---

## 3. Key Takeaways

1. **Strong zero-shot frontier ceiling at `N=8`**: Zero-shot `gpt-6-luna` reaches **`94.6%`** completion on `train_fam N=8` (`6/10` episodes at `100%`, `37.0` avg ticks) — outperforming `greedy` (`84.2%`), `backoff` (`91.3%`), and our 4B GRPO r2-fix (`84.2%`, `+10.4 pp`), and trailing only the centralized scheduler (`99.2%`).
2. **4B post-training closes 86.7% of the Base-to-Frontier gap with stronger guard discipline**: Starting from `Qwen3-4B` Base (`16.3%`), SFT r2 + Offline GRPO r2-fix (`84.2%`) closes **`86.7%`** of the gap to zero-shot `gpt-6-luna` (`94.6%`) while achieving **lower parse errors** (`0.00%` vs `0.44%`), **lower denied-action rate** (`9.00%` vs `11.93%`), and **4.6× lower guard violations** (`0.19%` vs `0.88%`).
3. **Delegation vs pure task execution**: Zero-shot `gpt-6-luna` never initiates capability delegation (`grants_ok = 0.0/ep`) or atomic handoffs (`handoffs_committed = 0.0/ep`), relying purely on disciplined local `claim`/`work`/`complete`/`reclaim`. In contrast, GRPO r2-fix learned targeted delegation (`2.0 grants/ep`, `1.2 causal peer completions/ep`, `60%` grant efficiency), which is critical in larger/more capability-constrained regimes.

---

## 4. Exact Token & USD Spend Accounting (Hard Cap `<= $20.00`)

| Run | Calls | Prompt Tokens | Completion Tokens | Pricing Rate (In / Out per 1M) | Est. USD |
|---|---:|---:|---:|---|---:|
| `gpt-6-luna` smoke (5 offline states) | `5` | `3,165` | `54` | `$5.00 / $15.00` *(conservative)* | `$0.0166` |
| `gpt-6-luna` Mode A (100 offline states) | `100` | `64,307` | `984` | `$5.00 / $15.00` *(conservative)* | `$0.3363` |
| `gpt-6-luna` Mode B (10 eps N=8 closed-loop) | `2,605` | `1,538,324` | `25,407` | `$5.00 / $15.00` *(conservative)* | `$8.0727` |
| **Subtotal (`gpt-6-luna` full eval)** | **`2,710`** | **`1,605,796`** | **`26,445`** | `$5.00 / $15.00` *(conservative)* | **`$8.4257`** |
| Earlier `gpt-4.1` smoke + aborted partial run *(before switch to `gpt-6-luna`)* | `~700` | `~440k` | `~3k` | `$2.00 / $8.00` | `~$1.0305` |
| **Session Total** | | | | **Hard cap: `$20.00`** | **`~$9.46`** |

*(Raw artifacts saved in gitignored `data/frontier_eval/openai_gpt-6-luna_{offline.jsonl,offline_summary.json,closed_loop.json}`.)*

---

## 5. Reproduction Commands

```powershell
# Load key from Windows User environment (never print or commit keys)
$env:OPENAI_API_KEY = [System.Environment]::GetEnvironmentVariable("OPENAI_API_KEY", "User")

# 5-prompt smoke check
.venv\Scripts\python.exe scripts/run_frontier_baseline.py --mode smoke --provider openai --model gpt-6-luna --max-usd 1.0

# Full Mode A (100 offline states) + Mode B (10 eps N=8 train_fam)
.venv\Scripts\python.exe scripts/run_frontier_baseline.py --mode both --provider openai --model gpt-6-luna --episodes 10 --workers 8 --max-usd 16.5
```

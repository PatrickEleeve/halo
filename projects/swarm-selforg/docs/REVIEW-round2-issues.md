# Review of env v2-round2 (94c0e46) — issues for Neon

后续开发起点：分支 `review/round2-fixes`（含下面 A 节全部修复）。提交前请先 `pytest` + `ruff` 全过。
本审查基于 94c0e46 的复现与代码审阅；Modal 冒烟（Qwen3-4B-Instruct-2507，N=8/32 分层状态）已跑完，结论见 D 节。不要把冒烟数据提交进仓库。

## A. 已在 `review/round2-fixes` 上修好（请保留）

1. **去中心化启发式抢同一任务（herding）**：`policies/heuristic.py` 里 `GreedyLocalPolicy` 对匹配能力的空闲任务一律取 `_free_ready_tasks` 的 `candidates[0]`（全局按 deadline / priority / id 排序），同能力的 agent 整群扑向同一任务，吞吐不随 N 放大。现改为按 agent 的确定性 hash 在队列里取偏移（`claim_spread`，约 L277–L278）。
2. **grant 刷屏**：同文件约 L232–L242，原先只要「全局 demand > `len(mine)+1`」就继续 grant，不管已有多少人持有该 cap。N=1024 时 30 tick 内会出现约 6k 次 grant，agent 把回合耗在重复转授上。现仅当 demand 超过已持有该 cap 的 agent 数时才 grant。
3. **中心调度器视野轮转后丢掉已派工的人**：`CentralGreedyPolicy`（约 L361、L437、L494/L506）只给当前 `view_limit=48` 窗口里的 agent 下 `work`/`complete`。窗口每 tick 轮转后，刚被 `claim` 的任务失去调度，lease 到期，吞吐掉到接近 0（N=256 `scarce_cap` T=15 完成率 0.000）。现增加 `_managed` 集合，调度器记住自己派过工的 agent，即使滚出窗口也继续驱动。
4. **奖励消融开关**：`reward/shaping.py` L54–L56、L361 为 `_TIE_BREAK` 和若干固定 verb bonus 加了 `v2_tie_break_scale`、`v2_sign_txn_bonus`、`v2_release_blocked_bonus`（默认仍等于 Neon 原值，可用 0 关掉）。**这些默认值仍会进训练奖励，必须按 B 节 L1/L2 改掉，不能只靠开关。**
5. **新测试**：`tests/test_round2_review.py`（中心调度器记忆与平滑退化、claim 分散、grant 上限、消融开关默认值）。在 Neon 的启发式上其中 4 项会失败。

`backoff` 完成率（C），T=30，seed 0，修前 / 修后：

| N | `scarce_cap` 修前 | `scarce_cap` 修后 | `layered_random` 修前 | `layered_random` 修后 |
|---:|---:|---:|---:|---:|
| 8 | 0.773 | 0.773 | 0.955 | 1.00 |
| 32 | 0.275 | 0.40 | 0.56 | 0.90 |
| 256 | 0.212 | 0.30 | 0.216 | 0.475 |
| 1024 | 0.082 | 0.26 | 0.085 | 0.33 |

`central-greedy` 完成率（修后；T=15 / 30 / 60；修前 N=256 T=15 为 0.000）：

| N | `scarce_cap` | `layered_random` |
|---:|---|---|
| 8 | 0.55 / 0.96 / 1.00 | 0.55 / 1.00 / 1.00 |
| 32 | 0.42 / 0.82 / 0.98 | 0.58 / 0.99 / 0.99 |
| 256 | 0.05 / 0.10 / 0.20 | 0.05 / 0.13 / 0.26 |
| 1024 | 0.02 / 0.04 / 0.07 | 0.02 / 0.04 / 0.08 |

中心调度器因每 tick 12 次派工上限，从 N=256 起仍低于去中心化启发式，这是预期的对照故事。N=32 `scarce_cap` 的 `backoff` 完成率仍只有 0.40，未到 40–70% 目标；更大的剩余缺口见 B 节（统一 horizon、观测窗口、任务排序）。

## B. 必须修（L1、L2、L3、L4、L6）

**L1. 去掉写进奖励的 verb tie-break。** `reward/shaping.py` L282–L296 的 `_TIE_BREAK` 表，经 L361 加在组内第一个动作上（`complete` 最大、`wait` 为 0）。它不只用于报告，而是进入 `v2_local` 训练奖励：组内奖励接近时，排名完全由这张表决定，GRPO 归一化会放大它。`wait` 永远赢不了平局。请删除该表。组内 spread 低于 epsilon 的组直接丢掉，或用**按组 seed 的随机平局打破**（不要按 verb 偏好）。开关 `v2_tie_break_scale=0` 只是临时消融，不是最终方案。

**L2. 用结果势能取代固定 verb bonus。** 同文件 L53–L57、L329 / L338 / L343 / L354 给 `sign_txn` +0.025、过期 cap 的 `revoke` +0.008、释放受阻任务的 `release` +0.006、有用的 `accept` +0.004。这些不看结果，会把「每个 verb ≥3% sole-top」的 argmax 闸门抬高（见下表）。请改成结果势能：会签真正提交、fanout 槽被腾出、能力覆盖真实上升，才给分。

400 组分层状态、每 verb 最多 2 个合法候选时的 sole-top 占比（括号内为并列榜首的组数）：

| Verb | 合法出现组数 | Neon 原样 | 去掉 tie-break | 再去掉固定 bonus |
|---|---:|---|---|---|
| claim | 227 | 14.2% | 12.3% (14) | 12.7% (19) |
| work | 161 | 21.2% | 17.3% (16) | 17.3% (27) |
| complete | 47 | 5.5% | 3.5% (8) | 3.6% (10) |
| release | 237 | 1.8% | 1.3% (7) | 0.8% (15) |
| reclaim | 46 | 2.0% | 1.5% (4) | 1.6% (6) |
| offer | 379 | 3.0% | 2.8% (38) | 2.3% (75) |
| accept | 47 | 1.2% | 1.3% (7) | 0.3% (14) |
| grant | 397 | 38.5% | 31.7% (51) | 23.5% (90) |
| revoke | 89 | 2.2% | 2.3% (3) | 1.3% (11) |
| propose_handoff | 229 | 3.8% | 3.5% (20) | 3.6% (36) |
| sign_txn | 56 | 5.0% | 5.0% (2) | 2.8% (11) |
| disconnect | 256 | 1.2% | 1.3% (1) | 1.3% (1) |
| drop_txn | 66 | 0.2% | 0.3% (2) | 0.3% (8) |
| wait | 400 | 0.0% | 0.0% (41) | 0.0% (79) |
| 跨 verb 并列榜首的组 | | 0 | 64 | 111 |

Neon 在 120 组上的「每 verb ≥3%」结论偏高。400 组、去掉人为加分后，多数协作/清理动词仍低于 3%。`grant` 的 35% 有一部分是 artifact（tie-break + bonus 贡献约 15 个百分点，且候选最多），但去掉后仍是最高频榜首动词（约 24%）。

**L3. 给每个 agent 不同的 board 窗口。** `text/observe.py` `_visible_tasks`（L95–L126）的排序键是「匹配 skill → 空闲/可收回 → deadline → priority → `_dispersion(agent, task)`」。`_dispersion` 只是最后一档，deadline 不同时所有同能力 agent 仍看到同一批 top-K 任务。N=1024 时 LLM 会和启发式一样扎堆。请在 deadline 桶（或更粗的紧急度桶）内部用 per-agent hash 排序，使窗口真正因人而异。

**L4. 统一评测 horizon，并加大样本。** `scripts/run_v2_cpu_checks.py` L104 在 exploit 对照里用 `max_t = 30 if n <= 32 else 20`；L117 在中心 vs 去中心曲线里用 `max_t = 25 if n <= 32 else 15`。生成器的关键路径约 23 tick，`max_ticks_auto` 约 63，且与 N 无关。N=256/1024 的 horizon 短于关键路径，完成率被评测脚本压垮，不能当作环境本身的规模崩溃。请在所有 N 上使用同一 horizon（≥ `max_ticks_auto`，或至少覆盖关键路径，例如 ≥ 60 tick），N=256/1024 多用几个 seed，并把 argmax 闸门跑在 **≥ 300 组** 上。同时统一表 1 与表 2 的 horizon（Neon 原文 N=8 完成率 0.65–1.0 对 0.409，来自 30 vs 25 tick）。

**L6. `_free_ready_tasks` 仍是全局同一排序。** `policies/heuristic.py` L33–L41 按 `(deadline, -priority, id)` 排序，无 per-agent 分散。这被 `central-greedy` 的就绪队列、冲突回退（约 L328 仍取 `candidates[0]`）以及一切调用该辅助函数的地方共用。A 节只改了主 claim 路径的偏移。请让排序本身带上 per-agent 分散（可与 L3 的观测窗口同一套规则），并改掉冲突回退。

## C. 留给 Tony 拍板（L5）

**L5. argmax 闸门怎么定。** 现行「每个目标 verb 在 ≥3–5% 的组里拿 sole-top」即使修完 L1/L2 也很难达到：`release` / `disconnect` / `drop_txn` / `offer` 等清理、建链动作在多数状态下本来就不该赢过 `work`/`grant`。**建议改为：在「该状态确实需要该动作」的组里，该 verb 的奖励高于组内中位数（ranked above median when the state calls for it）。** 例如 `txn_pending` 看 `sign_txn`，持有者崩溃看 `reclaim`，过期 grant 看 `revoke`。3% sole-top 闸门是否保留，**等 Tony 决定**；未决定前 Neon 两套数字都报：sole-top 全表，以及按决策类型的「高于中位数」覆盖率。

## D. 冒烟结论与本轮验收

**冒烟（不阻塞 N=8/32 采样，但说明必须先 SFT）：** 240 个分层状态（N=8 共 160，N=32 共 80），k=8，T=1.0，`Action:` prefill，vLLM H100。解析失败 2.1%，全部 `stop`、无长度截断。74.6% 的组只有 1 个不重复的合法动作（组均 1.27）。仅 LLM 候选时零方差组 77.9%；每组再注入 3 个合法备选后为 0%，极差均值 0.044 / 中位数 0.036。基座模型原始动词分布：`claim` 65.9%、`work` 25.2%、`offer` 5.5%、`complete` 2.5%、`reclaim` 0.8%；**从未发出** `grant` / `revoke` / `release` / `accept` / `disconnect` / `wait` 以及任何会签动词。38% 的分支候选第一步就被拒。LLM 样本均奖励 0.0059，备选 0.0102。含义：稀有动词目前只能从注入的启发式备选里学，等于蒸馏。**正式采样前先做 SFT**，或加多、加好备选，这些动词才会在模型输出里出现。

**验收：**
- 从 `review/round2-fixes` 拉新分支 `env/v2-round3` 开发；不要改 `main` 或 PR #1。
- `pytest -q` 全过，`ruff check .` 干净；A 节测试继续通过；为 L1–L4、L6 补测试（去掉 tie-break 后奖励不再按 verb 偏好排序；固定 bonus 关闭后签成/释放不再凭空加分；不同 agent 的 board 窗口在同一 deadline 桶内应对不齐；检查脚本在各 N 使用统一且足够的 horizon）。
- 重跑 `scripts/run_v2_cpu_checks.py`，更新 `docs/v2-cpu-checks.md`：统一 horizon 下的 coop vs idle vs spam（多 seed）、中心 vs 去中心 8→1024、**≥ 300 组** 的 per-verb argmax（并按 C 节同时报「高于中位数」覆盖率）、零方差比例、极差分布、违规项占比、会签完成率、真实 tokenizer 观测长度、N=1024 每 tick 耗时。
- 提交到 `env/v2-round3` 后告诉 Tony 分支名，再进入正式离线采样。

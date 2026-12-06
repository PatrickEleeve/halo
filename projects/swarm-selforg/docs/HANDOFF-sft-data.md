# SFT 数据生成规格（交给 Neon）

后续开发起点：从 `review/round3-fixes`（提交 `5b07781`）拉新分支 **`env/sft-data`**。本文只写规格，请 Neon 写代码；不要在 `review/round3-fixes` 上直接实现。提交前请先 `pytest` + `ruff` 全过。在本地生成数据，**不要把大数据提交进仓库**。

本规格对应 round-3 环境（L1–L6 已落地：无 verb tie-break、无固定 verb bonus、按紧急度桶的 per-agent 分散、统一 horizon 60）。中心 vs 去中心对照的数字注意见 §2。

## 0. 目标：为什么先做 SFT

Halo 路线是 SFT → 离线 GRPO（保底）→ 在线 env-GRPO。Qwen3-4B-Instruct-2507 基座在 v2 动作集上几乎不会发出协作 / 清理 / 会签动词，直接做 GRPO 学不到这些动作。

Modal 冒烟证据（N=8/32 分层状态，k=8，`Action:` prefill，vLLM H100；数据未入库）：

- 74.6% 的组只有 1 个不重复的合法动作（组均 1.27 个）。仅 LLM 候选时零方差组 77.9%。
- 基座原始动词分布：`claim` 65.9%、`work` 25.2%、`offer` 5.5%、`complete` 2.5%、`reclaim` 0.8%。
- **从未发出** `grant` / `revoke` / `release` / `accept` / `disconnect` / `wait` 以及任何会签动词（`propose_handoff` / `sign_txn` / `drop_txn`）。
- 38% 的分支候选第一步就被拒。LLM 样本均奖励低于注入的合法备选。

因此正式离线采样前，先用启发式教师 + 离线打分的 best-of-k 做一轮 SFT，把稀有动词教进模型。本票只做**数据生成**；SFT 训练（Modal H100）是数据验收之后的下一步，不在本分支范围内。

## 1. 起点与分支

- 基线分支：`review/round3-fixes`（`5b07781`，含 round-3 修复与 `docs/REVIEW-round3-notes.md`）。
- 新开分支：`env/sft-data`，所有实现只进这个分支。
- 不要改 `main`，不要改 PR #1，不要往本规格分支 `review/round3-fixes` 推实现代码。
- 不提交密钥（Modal / HF / 任何 token）。不提交生成的 JSONL。
- 本阶段只在 CPU 上跑；不要为生成数据或试训去花 Modal。

仓库里已有一个更简单的旧构建器 `src/swarm_selforg/data/build_sft.py`（horizon 30、默认只跑 N=8 的 `backoff`、`wait` 上限 30%、无动词地板、无 best-of-k、无 `central-unbounded`）。**不要沿用它的默认值。** 可以复用其写 JSONL、去重、调用 `make_policy` 的写法，但请按下面 §8 落到新文件，并以本文为准。

## 2. 写任何中心 vs 去中心数字时必须声明预算

round-3 表 2 里 N≥256 时 `backoff` 反超 `central-greedy`，是**调度预算假设**的结果，不是环境本身的交叉点。`central-greedy` 默认每 tick 最多 12 次派工、视野 48；同一套调度器在 `budget = view = N`（`central-unbounded`）时，N=256 / 1024 完成率仍约 0.96 / 0.91，而 `backoff` 约 0.46 / 0.37。交叉大约只在预算 < ~N/8 时出现。任何报告、文档或 commit message 引用这条曲线，都要写明中心预算。本数据任务用 `central-unbounded` 当教师之一，正是为了避开那个任意的 12/tick 上限。

## 3. 数据来源与配比

全部在 CPU 上生成，不要用前沿 API（无外部模型、无付费 completion）。目标配比按**最终写入训练集的条数**计，允许 ±3 个百分点的抽样误差，但必须在 `docs/sft-data-stats.md` 里如实汇报。

| 来源 `source` | 配比 | 怎么采 |
|---|---:|---|
| `teacher_decentral` | ~60% | 去中心化教师：`backoff` 与 `greedy` 各一半（可按 episode 交替或按 seed 划分）。N ∈ {8, 16, 32}，`TRAIN_FAMILIES` 全部家庭（`pipeline` / `fanout_fanin` / `layered_random` / `diamond_mesh` / `scarce_cap`），`max_ticks=60`（覆盖关键路径 ~23 与 `max_ticks_auto`）。队友同策略。启发式在等价合法目标上用**按 seed 的随机平局打破**（不要总拿排序后的 `candidates[0]`），使同一紧急度桶内的目标能散开。 |
| `best_of_k` | ~25% | 在分支状态上枚举 `legal_actions(s)`，用已有 `score_group(..., rule="v2_local", probe_k=5)` 打分。只保留**唯一榜首**（单一 verb/动作严格高于第二名，避免跨 verb 平局）且组内 spread 不低于现有 `quantile_drop=0.12` 截断（与 `score_states` 同一规则）的组，写入榜首动作。主要用来补齐教师轨迹里很少出现的稀有动词。状态用已有 `collect_states`（`stratify=True`，`DEFAULT_TYPE_WEIGHTS`）在 N=8/16/32、horizon 60 上采。 |
| `teacher_central` | ~15% | `CentralGreedyPolicy(max_assignments_per_tick=N, view_limit=N)`（即 unbounded）在同样的 N / 家庭 / horizon=60 上跑。把调度器派给某个 agent 的动作，**配对到该 agent 自己的局部观测**（不要把全局/中心视野写进 prompt）。只保留对该 agent 合法且会被守卫接受的动作。 |

不要为了凑配比去复制同一 `(seed, tick, agent_id, verb, 动作文本)`。去重键至少包含观测 + assistant 文本。

## 4. 规模、动词配额与分层

- 先生成 **8k** 条训练样本；接口要能扩到 **12k**（例如 `--n-train 12000`），但默认 8k。
- 另写一份约 5% 的 held-out 集（8k 时约 400 条，12k 时约 600 条），**按 seed 划分**，见 §7。
- 常见动词上限：`claim` / `work` / `wait` / `offer` 各 ≤ 12%。超了按来源与决策类型分层下采样，不要只从单一家庭砍。
- 稀有动词地板：`grant`、`revoke`、`release`、`sign_txn`、`drop_txn`、`propose_handoff`、`accept`、`reclaim`、`complete` 各 4–6%。先靠 `best_of_k` 补；若某动词仍低于 4%，在该决策类型上加采（例如 `can_revoke` 补 `revoke`，`txn_pending` 补 `sign_txn` / `drop_txn`，`hoarding` 补 `release`，`holder_crashed` 补 `reclaim`，`ready_to_complete` 补 `complete`），不要用非法或被拒动作凑数。
- 其余动词（`disconnect`、`send` 等）不做地板，但要出现在统计里；不要让 `send` 刷屏。
- 按决策类型分层：用 `decision_tags` + `primary_type`，目标权重为 `DEFAULT_TYPE_WEIGHTS`（`src/swarm_selforg/data/decision_types.py`）。训练集的类型分布应接近该权重（允许小样本偏差，在 stats 里对照列出）。

## 5. 过滤（写入前丢掉）

1. **解析失败或守卫拒绝的动作**：只保留 `parse_action` 成功、且 `validate_action` / 实际 step 的 `status` 为 `ok` 或 `pending`（会签提出后等待对方签）的样本。丢掉 `denied`、全部 `viol_*`、格式错误。
2. **有匹配空闲任务时的 `wait`**：若该 agent 空闲（手里没有进行中的任务）且观测里有能力匹配、依赖已满足、未过截止的空闲任务，丢掉这条 `wait`（与奖励里的 idle-dodge 一致）。
3. **过期 grant / revoke 循环**：丢掉「对当前无 active demand 的 cap 做 `grant`」；丢掉同一 episode 里对同一 `(grantee, cap)` 短期内 `grant↔revoke` 来回刷的样本（建议窗口 ≤ 3 tick，或同一 agent 连续两步互为逆操作）。`revoke` 本身若确实在清零需求的过期授权，可以保留（这是有用的清理）。
4. **中心教师的非局部动作**：若 `central-unbounded` 给某 agent 的动作无法从该 agent 的局部观测合法发出，丢掉，不要改写观测去迁就中心视野。

过滤在配比与配额统计之前执行；不够的配额用加采而不是放宽过滤。

## 6. 格式与 JSONL schema

与现有 `text/prompts.py` 及 `configs/halo/sft-qwen3-4b-instruct-2507.yaml` 对齐，避免 user 末尾和 assistant 开头各写一次 `Action:`。

- `prompt` 字段是对话列表（Halo `conversation_field: prompt`）：
  - `system` = 现有 `SYSTEM_PROMPT`
  - `user` = `user_turn(observation)`，即 `Observation: ` + 观测文本，并去掉观测末尾的 `Action:` cue
  - 同一条对话里的 `assistant` = `canonical_completion(action_text)`，**只有一行** `Action: <verb> <args>`，前后无其它文本、无解释
- Halo 训练配置保持：`conversation_field: prompt`、`assistant_message_template: "<|im_start|>assistant\n"`、`train_on_completions_only: true`。loss 只打在 assistant 那一行（几个 token）。在线采样 / vLLM 继续用 `ACTION_PREFILL = "Action:"`，与这条训练分布一致。
- 每条 JSONL 额外带 metadata（可平铺在顶层，或放在 `meta` 对象里，但字段名必须有，stats 脚本要读得到）：

| 字段 | 含义 |
|---|---|
| `source` | `teacher_decentral` / `best_of_k` / `teacher_central` |
| `N` | agent 数（8 / 16 / 32） |
| `family` | 场景家族 |
| `seed` | 场景 seed |
| `tick` | 决策时所在 tick |
| `agent_id` | 焦点 agent |
| `decision_type` | `primary_type(decision_tags(...))` |
| `verb` | 规范化后的动词（与 `parse_action` 的 `kind` 一致） |

建议一行一个 JSON 对象，`ensure_ascii=True`，键稳定排序，便于 diff 和去重。输出目录为仓库根下的 `data/`（见 §8 的 gitignore）。训练 / 评估文件名例如 `data/sft_train.jsonl`、`data/sft_eval.jsonl`。yaml 里的 `dataset: data/sft.jsonl` 可在实现时改成指向训练集，或由生成脚本写一份拷贝 / 符号链接，不要把大数据路径提交进 git。

## 7. 划分与确定性

- **按 seed 划分，不要按条随机拆。** 同一 `seed`（建议再加上 `family` 与 `N`，即同一局）的全部样本只能进入 train 或 eval 一侧。
- 训练 seed 与 held-out eval seed 不相交。建议训练用一块连续区间（例如 `0..999` 起按需取），held-out 用另一块（例如 `100_000` 起，与 `llm_offline.py` 的 `DEFAULT_SEED_START` 对齐也可，但必须在文档和 CLI 默认值里写死）。
- 另留**第三块完全不相交的 seed**，专供 SFT 之后的 **100 个状态离线评估**（`score_group` / 分层状态，不是 JSONL 里那 5%）。生成脚本不必跑这次评估，但要在 CLI 或常数里预留 seed 区间（例如 `200_000` 起），并在测试里断言三块不相交，防止以后泄露。
- 整个流水线必须**有 seed、可复现**：同命令、同代码、同环境连续跑两次，两条 JSONL 与 stats 报告（除机器耗时）字节级一致。用已有 `swarm_selforg.core.rng.rng` / `stable_hex`，不要用未播种的 `random` 或 `hash()`（后者随 `PYTHONHASHSEED` 变）。
- 观测必须是该 agent 的局部观测（`observe` 的标准文本），与训练、在线 env 同一套。

## 8. 建议的文件与 CLI

| 路径 | 职责 |
|---|---|
| `src/swarm_selforg/data/sft.py` | 生成、过滤、配额、划分、写 JSONL 的库函数（可测） |
| `scripts/gen_sft_data.py` | CLI 入口，调用上面的库 |
| `docs/sft-data-stats.md` | 生成结束后写出的统计报告（**要提交**） |
| `.gitignore` | 增加 `/data/`（只忽略仓库根目录的数据目录，**不要**忽略 `src/swarm_selforg/data/`） |

建议 CLI（名称可微调，但要覆盖这些选项）：

```bash
python scripts/gen_sft_data.py \
  --n-train 8000 \
  --n-eval 400 \
  --horizon 60 \
  --n-agents 8,16,32 \
  --families pipeline fanout_fanin layered_random diamond_mesh scarce_cap \
  --mix teacher_decentral=0.60,best_of_k=0.25,teacher_central=0.15 \
  --seed 0 \
  --train-seed-start 0 \
  --eval-seed-start 100000 \
  --holdout-eval-seed-start 200000 \
  --out-dir data/ \
  --stats docs/sft-data-stats.md
```

`--stats` 报告至少包含：最终条数（train / eval）、来源配比、动词分布（对照上限/地板）、决策类型分布（对照 `DEFAULT_TYPE_WEIGHTS`）、观测 token 长度（优先用 Qwen3-4B-Instruct-2507 真实 tokenizer，否则写明 `chars/3.5` 回退）、按 N 与 family 的交叉表、过滤掉了多少条（按过滤原因）、train/eval seed 区间。不要把样例观测全文大段贴进文档。

默认 `--out-dir data/`。CI 里的单元测试用临时目录，不要在测试中写仓库里的 `data/`。

## 9. 验收

1. `pytest -q` 全过，`ruff check .` 干净。新测试建议放在 `tests/test_sft_data.py`（或同等路径），至少覆盖：
   - **动词配额**：过滤 + 配额函数在夹具或一次小规模生成（几十到几百条，可在临时目录，不要 8k）上满足 §4 的上限与地板；或对纯函数喂计数器，断言裁剪结果。
   - **格式往返**：每条样本的 assistant 经 `canonical_completion` 幂等，且 `parse_action` 成功，得到的 `kind` 等于 metadata 里的 `verb`；`prompt` 结构符合 §6（system / user / assistant，user 由 `user_turn` 构造，assistant 以 `Action: ` 开头且只有一行）。
   - **train / eval 不泄露**：训练集与 5% held-out 的 `(family, N, seed)` 不相交；预留的 100-state 离线评估 seed 区间与前两者也不相交。
2. 本地跑一遍默认 8k 生成（CPU，几分钟到一刻钟量级），提交 `docs/sft-data-stats.md`，**不要提交** `data/*.jsonl`。确认 `.gitignore` 已忽略 `/data/`。
3. 提交到 `env/sft-data` 后告诉 Tony 分支名，再进入 SFT 训练（本票不做训练、不花 Modal）。

## 10. 参考

- 环境与奖励：`docs/design-v2.md`，round-3 说明 `docs/REVIEW-round3-notes.md`，CPU 报告 `docs/v2-cpu-checks.md`
- 现成可调用：`legal_actions` / `score_group` / `score_states` / `collect_states` / `canonical_completion` / `make_prompt`（`src/swarm_selforg/data/llm_offline.py`）；`decision_tags` / `primary_type` / `DEFAULT_TYPE_WEIGHTS`（`src/swarm_selforg/data/decision_types.py`）；`CentralGreedyPolicy` / `make_policy`（`src/swarm_selforg/policies/heuristic.py`）；`user_turn` / `SYSTEM_PROMPT` / `ACTION_PREFILL`（`src/swarm_selforg/text/prompts.py`）
- Halo SFT 配置：`configs/halo/sft-qwen3-4b-instruct-2507.yaml`
- 旧构建器（仅作参考，默认值不要沿用）：`src/swarm_selforg/data/build_sft.py`

# 离线 GRPO 的 cap_cov / 备选注入修复（交给 Neon）

后续开发起点：从 `review/reward-capcov`（提交见本分支最新 commit）拉新分支 **`env/reward-capcov`**。本文只写规格与验收，请 Neon 改奖励与备选注入；不要在 `review/reward-capcov` 上直接实现。提交前请先 `pytest` + `ruff` 全过。

Tony 已决定：**不要在现有 `grpo_train_v2.jsonl`（过滤后的数据集）上训练。** 先修奖励与备选注入，再由 Grok Bot 用 SFT 模型在 Modal 上重新采样，然后才做离线 GRPO 训练。本票只做修复；不要为试修或重新采样去花 Modal。

不提交密钥（Modal / HF / 任何 token）。不提交生成的 JSONL、`states.pkl` 或其它数据文件。不要写入任何内部项目或运行时名称。

## 0. 背景：v1 离线采样出了什么问题

用 Qwen3-4B-Instruct-2507 + SFT LoRA（`swarm-selforg-sft` 卷上的 `r2/final`）跑了现有 `llm_offline` 流水线：分层状态、`DEFAULT_TYPE_WEIGHTS`、N ∈ {8, 16, 32} 各三分之一、全部 `TRAIN_FAMILIES`、`max_ticks=60`（观测头为 `tick t/60`，与 SFT 一致）、k=8、T=1.0、`Action:` prefill、最多 3 个注入的合法备选、`score_group`（`rule="v2_local"`，`probe_k=5`）、先丢 spread < 1e-6，再丢 spread 最低的 12% quantile。种子在 300000+ / 400000+，与 SFT eval（100000+）和离线 100-state eval（200000+）都不相交。

合并后的 v1 数据集（不在仓库里，只作诊断）：4587 个保留组。其中 **649** 组的唯一最高分动作是随机注入的 `grant` 备选（`alternates` 里 `src="legal"`；另有 2 组是 `src="greedy"`）。LLM 自己只在 4.8% 的样本里发出 `grant`。另有 **26** 组的唯一最高分是注入的 `disconnect` 备选。中位分差恰好是 **+0.008**。

这 649 组已在 CPU 上用原 snapshot 重放，存储的 `v2_r` 与分解 **651/651 一致**（含 2 条 greedy）。相对组内最佳非 `grant` 候选的分量差如下。`cap=.008` 表示分差几乎就是一个 `v2_cap_cover_unit / 5`（见 §1）。

| 标签 | n | 占比 | margin | d_main | d_cap | d_stale | d_prgS | d_prgP | d_pen | cap=.008 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `redundant`（对方已有该 cap） | 202 | 31% | +0.0091 | +0.0023 | +0.0016 | −0.0001 | +0.0023 | +0.0006 | +0.0024 | 43 |
| `pbrs_dead_end`（需求来自已被有能力者占用的任务，无 OPEN） | 164 | 25% | +0.0082 | −0.0025 | **+0.0080** | 0 | +0.0026 | +0.0001 | 0 | **164** |
| **`real_use`**（对方当时没有该 cap，并在 5-tick 窗口内 claim / work / complete 了匹配任务） | **112** | **17%** | +0.0168 | +0.0027 | +0.0068 | 0 | +0.0024 | **+0.0043** | +0.0006 | 94 |
| `pbrs_usable_unrealized`（有 OPEN 任务且对方有空位，但窗口内没用上） | 106 | 16% | +0.0086 | −0.0036 | **+0.0081** | 0 | +0.0032 | +0.0001 | +0.0009 | 105 |
| `anticipatory_pbrs`（t0 无需求；窗口内依赖完成后面 `cap_cov` 才亮，仍未使用） | 34 | 5% | +0.0093 | −0.0029 | **+0.0080** | 0 | +0.0038 | 0 | +0.0004 | 34 |
| `opponent_penalty` | 20 | 3% | +0.0052 | 0 | 0 | −0.0004 | +0.0005 | −0.0004 | +0.0054 | 0 |
| `stale`（无需求、无 coverage；多半是对上了被罚的 `wait`） | 7 | 1% | +0.0042 | 0 | 0 | −0.0005 | +0.0008 | 0 | +0.0040 | 0 |
| `continuation_artifact` / `other` | 4 | 1% | — | — | — | — | — | — | — | 0 |

**真正有用的信号只有 17%；其余 83% 是 artifact，或只靠 PBRS coverage 项取胜。** `v2_stale_grant_pot`（过期 / 零需求授权的负向 potential）不是这些 `grant` 取胜的原因——它是负的。真正的来源是 demand-gated 的 `cap_cov` 项。

按 (N, family) 分层抽了 30 组，构成一致（9 dead-end、6 unused-but-usable、5 real use、4 redundant、4 anticipatory、1 stale、1 opponent-penalty）。典型对照：

- 真信号：`grant A02 s2`，对方当时没有 s2，有 2 个匹配 OPEN 任务，窗口内 claim 了 T007 并 work 到 1/3。margin +0.0455 = d_main +0.0325 + d_cap +0.008 + d_prog_peer +0.005。
- Dead end：需求来自已被占用的任务，`matching_open_n=0`，对方未使用，对 `wait` / `offer` / `accept` 的分差恰好 +0.008。
- Redundant：对方已经通过另一条 live grant 持有该 cap，completion 分量的移动来自 continuation，不是这条注入的 `grant`。

这 649 组里，LLM 自己也采样了 `grant` 的只有 55 组（75 条）。**没有一条**与取胜备选是同一 peer + 同一 cap。35 条是同一 cap 授给了另一个 peer，8 条是同一 peer 不同 cap，28 条被拒，75 条全部低于取胜备选（均值 −0.023）。在 112 个 real-use 组里，这是「更好的授权对象」对照，应该保留；在 artifact 组里，备选只是因为 coverage 抬分才赢。

26 个 `disconnect` 备选独占最高分的组也全部是 artifact（动作本身合法，并付了 `v2_step_cost_cycle`，均 `other_pen` ≈ −0.0057）：

| 标签 | n | margin | 主要来源 |
|---|---:|---:|---|
| `progress_delta`（断开协作边后 heuristic continuation 的进度差） | 12 | +0.0121 | d_prgS +0.0103，d_prgP +0.0083 |
| `opponent_penalty` | 10 | +0.0064 | d_pen +0.0084 |
| `cap_cov_via_disconnect`（之后 backoff 自己又发出了 grant） | 2 | +0.0091 | d_cap +0.0107 |
| continuation 完成差 | 2 | +0.0273 | d_main +0.0588 |

全数据集里有 2621 组被注入了至少一条 `grant` 备选，其中 1009 组的最高分集合里含有 `grant` 备选（不限于唯一最高）。所以只删「唯一最高是 grant 备选」的组不够，要修奖励定义，并停止注入无用的 `grant` / `disconnect` 备选。

## 1. 机制：为什么中位分差恰好是 +0.008

`ShapingCfg.v2_cap_cover_unit = 0.04`（`src/swarm_selforg/reward/shaping.py` 第 45 行）。组内一旦出现 `grant` / `offer` / `propose_handoff`，`lookahead_for_action` + `branch_rollouts` 会把**整组**的窗口拉到 `v2_lookahead_long = 5`（第 17、56、60–65 行；`src/swarm_selforg/runner/branch.py` 里 `group_k` 取候选最大窗口）。`v2_local_reward` 把 per-tick 的 `step_dphi` 之和再除以 `n_ticks`（`shaping.py` 第 283–284 行）。

因此：在 t0 发出一条 live grant，若 `cap_cov` 立刻 +0.04、并在窗口内保持，则对 `dphi`（从而对 `v2_r`）的贡献是 `0.04 / 5 = 0.008`。这就是对 `wait` 的免费分差——revoke 本可以把这项抵消，但 5-tick 窗口里看不到 revoke。

## 2. 根因

### 2.1 `cap_cov` 把「已被满足的需求」也算进去了

`local_subgraph_potential`（`src/swarm_selforg/reward/shaping.py` 第 111–186 行）里，需求在第 137–145 行累计：

```python
# Demand = ACTIVE tasks (ready, not terminal, deadline not passed), whether or not they are
# claimed, so claim/release do not move the coverage term (see review: an OPEN-only demand made
# every claim cost -v2_cap_cover_unit and every release pay +v2_cap_cover_unit).
if (
    task.state in (TaskState.OPEN, TaskState.CLAIMED, TaskState.RUNNING)
    and world.deps_done(task)
    and (task.deadline is None or task.deadline > world.tick)
):
    open_demand[task.skill] = open_demand.get(task.skill, 0) + 1
```

随后第 147–169 行：焦点 agent 自己的 live outgoing grant，若对方不以该 cap 为 base skill、且 `edge.cap in open_demand`，就按 `v2_cap_cover_unit * min(open_demand[cap], n_grants)` 计入 `cap_cov`。

问题：`CLAIMED` / `RUNNING` 且 **holder 已经具备该 cap** 的任务也被算进需求。于是对一个无法领取任何任务的 peer 随机 `grant`（对方空闲、没有匹配的 OPEN 任务，需求全是别人正在做的活）仍然把 Phi 抬高 0.04。这就是 164 个 `pbrs_dead_end` 组（其中 161 个 `matching_open_n=0`）以及绝大多数恰好 +0.008 的分差。

注释里用「全部 active 任务」而不是「仅 OPEN」，是为了避免 claim/release 单独移动 coverage。§3.1 的「未满足需求」定义仍然对 claim/release 保持这一不变性：有能力者 claim 掉一个 OPEN 任务，未满足需求减少（需求被满足）；缺 cap 的 holder 继续占着任务，未满足需求不变。不要退回「只数 OPEN」。

`v2_stale_grant_pot`（第 46、171–184 行）按 `edge.cap not in open_demand` 计数。若 `open_demand` 改成未满足需求，一条「世界里还有该 skill 的任务、但需求已被有能力者满足」的 grant 会被当成 stale，Phi 下降，revoke 再抬回来。这样 grant↔revoke 仍然望远镜，而且无用 grant 会严格差于 `wait`。请明确选用哪种 stale 集合，并在循环测试里验证（见 §3.1 与 §5）。

### 2.2 注入的合法备选没有「是否有用」检查

`alternates`（`src/swarm_selforg/data/llm_offline.py` 第 161–196 行）按层注入：先 `greedy` / `backoff`，再把 `legal_actions(s)` 打乱后依次加入（`src="legal"`），再加 `wait`。`legal_actions` 在第 114–119 行对焦点可见的前 4 个 peer、对每个可授权 cap，只要守卫通过就列出 `grant`；第 103–108 行列出对每个协作邻居的 `disconnect`。这些候选只要合法就会进入打乱后的备选池，**不检查**对方是否已有该 cap、是否存在未满足需求、对方有没有空位或被卡住的持有。这就是 649 条随机 `grant` 备选成为唯一最高分的来源。

## 3. 必须落地的修复

请只在 `env/reward-capcov` 上改。保持 PBRS 望远镜性质与 grant/revoke、offer/disconnect、claim/release 循环净收益 ≤ 0（`docs/design-v2.md` 与 `shaping.py` 模块文档里的既有约定）。coverage 相关的加分必须是**状态的 potential**（`local_subgraph_potential` 的纯函数），不要做成一次性 bonus，否则 PBRS 会坏。

### 3.1 （必须）`cap_cov` 只对未满足需求计价

把第 137–145 行的需求集合改成 **unmet demand**：

- `TaskState.OPEN`、holder 为空、依赖已满足、截止日期未过、skill 等于该 cap 的任务；
- 加上 `TaskState.CLAIMED` 或 `RUNNING`、依赖已满足、截止日期未过、**且 holder 当前不具备该 cap**（用 `effective_caps` / `has_cap`，与守卫一致）的任务。

`cap_cov`（第 147–169 行）必须用这个集合做 demand gate 和 `min(demand, n_grants)` 封顶。不要再为「已被有能力者占用的任务」发 coverage。

关于 `stale_grants`（第 175 行）建议与 unmet demand 用同一集合：对无未满足需求的 cap 做 outgoing grant，应降低 Phi，revoke 再恢复。这样死路 grant 会严格 ≤ `wait`。若你保留「任意 active 任务」作为 stale 的定义，死路 grant 的 `cap_cov` 为 0、stale 也不触发，对 `wait` 大约打平（也满足 ≤ `wait` 的验收），但要在报告里写清楚，并证明 grant↔revoke 净收益仍 ≤ 0。

在注释和测试里写明：有能力者 claim 一个 OPEN 任务会减少 unmet demand；缺 cap 的 holder 继续占着则 unmet 不变；不要让「有能力者的 claim」单独产生一笔 coverage 风报。

### 3.2 （建议，配配置开关）使用后才给 coverage（use-gated）

只修 3.1 的话：死路 grant 不再拿到 +0.008（主要 artifact，164 组）会消失；但「有匹配 OPEN、对方有空位、5 tick 内却没用上」的 grant 仍然会立刻拿到 `0.04/5`（106 组）。建议再加一档 **use-gated coverage**：只有当这条 live grant 的对方**当前持有**（`CLAIMED` / `RUNNING`）一个匹配 skill 的任务时，才把该 grant 计入 `cap_cov`。这仍是状态的 potential：grant 但未使用 → 0；对方 claim / 开始 work → +unit；release 或 revoke → −unit。未使用就 grant↔revoke，净收益 0，望远镜性质保持。

请实现 3.1，并把 3.2 放在 `ShapingCfg` 的开关后面（建议名 `v2_cap_cover_use_gated: bool`）。**默认建议先开 3.1、关上 3.2**，理由：3.1 是需求定义的最小正确修复；它保留「对尚未被领走的 OPEN 需求先授权」的 anticipatory coverage，这对 `pipeline` 家庭是有意义的信号。请用 §5 的检查器跑一遍 CPU 诊断：若在 3.1 + 3.3 之后，`grant` 独占最高分里仍有很高比例是「窗口内未使用」，再考虑把默认改成 `True`，并在报告里写明选择和理由（必须包括循环安全性）。

不要把 use-gated 做成「第一次 claim 给一笔与状态无关的奖励」——一定要写进 `local_subgraph_potential`。

### 3.3 （必须）注入的 `grant` 备选必须通过有用性检查

在 `alternates`（以及任何把 `grant` 放进备选池的路径）里，一条 `grant <peer> <cap> <0|1>` 只有同时满足下面三条才能注入，不论 `src` 是 `legal`、`greedy` 还是 `backoff`：

1. 对方当前**没有**该 cap（不是 base skill，也不在 `effective_caps` 里）；
2. 该 cap 存在 §3.1 的未满足需求；
3. 对方还有 claim 空位（`holder_count < max_claims`），**或者**正持有一个该 skill 但自己缺 cap 的任务（blocked / lost-cap hold）。

通不过的 `grant` 从备选池里拿掉，继续往后取其它合法动作。`legal_actions` 仍应列出所有守卫通过的 `grant`（模型自己采样需要完整动作集）；限制只作用于**注入的备选**。

### 3.4 （必须）不要再把 `disconnect` 当作备选注入

`alternates` 不得再注入 `disconnect`（不要从打乱后的 `legal` 池、也不要从 scripted greedy/backoff 动作里加入）。`legal_actions` 仍可返回 `disconnect`，启发式与模型都可以选用。备选方案（只做兜底、不能代替停注）：若唯一最高分仍是注入的 `disconnect`，在 `score_states` 里丢掉它再重算 spread。请默认直接停注。

## 4. SFT 数据要不要重生成

现有 SFT 训练 / eval JSONL 不在本票必须重做的范围内。但 `best_of_k` 标签来自同一套 `score_group(..., rule="v2_local")`，改 `cap_cov` 可能翻转部分 `grant` vs `wait`（以及其它对照）的唯一榜首。

请 Neon 做一次 **label diff** 并写进报告：在同一批状态（或一次小规模、可复现的 `best_of_k` 重跑）上，比较修复前后的榜首动作 / 动词，给出翻转比例，尤其是 `grant`。若 `best_of_k` 的 `grant` 标签发生实质性变化，再重生成 SFT 数据、更新 `docs/sft-data-stats.md`，并报告差异；若变化可以忽略，写明依据并跳过重生成。不要把 JSONL 提交进仓库。本票的 CPU 检查本身不依赖重生成 SFT。

## 5. 验收

1. 从 `review/reward-capcov` 拉出 **`env/reward-capcov`**，所有实现只进这个分支。不要改 `main`，不要往本规格分支推实现代码。
2. `pytest -q` 全过，`ruff check .` 干净。新测试建议放在 `tests/test_reward_capcov.py`（或同等路径），至少覆盖：
   - **死路 grant ≤ wait**：对一个不能使用该 cap 的 peer 随机 `grant`（对方已有 cap，或没有匹配的未满足需求 / 没有空位也没有 blocked hold），其 `v2_local` 分数 ≤ 同一状态上的 `wait`。
   - **有用 grant > wait**：对一个当时没有该 cap 的 peer 授权，且对方在 lookahead 内开始做匹配任务，分数 > `wait`。
   - **grant→revoke 循环净收益 ≤ 0**：包括「有未满足需求」和「无未满足需求 / stale」两种；开和关 `v2_cap_cover_use_gated` 都要过。
   - **备选池不再含 `disconnect`**：对若干含有协作边的夹具状态，`alternates(...)` 返回的文本里没有 `disconnect`。无用的 `grant` 也不会被注入；有用的 `grant` 仍可出现。
3. 重跑 `python scripts/run_v2_cpu_checks.py --out docs/v2-cpu-checks.md --n-states 300`（或该脚本现有默认）。对抗检查仍须 **PASS**，argmax 仍是 300 组。把更新后的 `docs/v2-cpu-checks.md` 提交上来，并在说明里对照修复前的数字，标出任何明显变化。
4. 用下面的检查器（或行为相同的工具）报告：(a) **`grant` 独占最高分的比例**（唯一最高分动词是 `grant` 的组数 / 组数，并按 `src=llm` vs 注入备选拆开）；(b) **这些 `grant` 最高分里 real use 的比例**（对方当时没有该 cap，且在打分窗口内 claim / work / complete 了匹配 skill 的任务，或焦点是该匹配完成的 causal enabler）。修复后，注入备选独占最高分的 `grant` 应大部分是 real use；死路 / redundant 不应再靠 +0.008 取胜。

检查器已放在 `scripts/audit_grant_alts.py`（本规格分支，ruff 干净）。在已打分的离线 JSONL 与对应 `states.pkl` 上跑：

```bash
PYTHONPATH=src python scripts/audit_grant_alts.py \
  --states path/to/states.pkl \
  --jsonl path/to/scored.jsonl \
  --out grant_alt_audit.json
```

JSONL 格式与 `score_states` 的输出一致（`completions`、`rewards`、`meta.src`、`meta.id`）。`meta.id` 须与 `states.pkl` 里的 `id` 对应（若有 `pilot_` / `full_` 这类前缀会自动剥掉）。脚本会重放每个 `grant` 独占最高分组，打印并写出上述两个比例。不需要 Modal；可在一次小规模 CPU 重打分上跑（例如修复后 `collect_states` + 启发式或已有 completions）。Grok Bot 在 Modal 重采样之后也会再跑一遍。

5. 在分支说明或 `docs/` 短文里报告：3.2 开关的默认值及理由；stale 集合是否与 unmet demand 对齐；§4 的 SFT label diff；第 3 步 CPU 检查与第 4 步检查器的数字。不要提交数据集。

6. 推到 `env/reward-capcov` 后告知 Tony。之后由 Grok Bot 用 SFT 模型在 Modal 上按修复后的奖励与备选规则重新采样，再训离线 GRPO（本票不采样、不训练、不花 Modal）。

## 6. 参考

- 奖励与 PBRS：`src/swarm_selforg/reward/shaping.py`（`local_subgraph_potential`、`step_dphi`、`v2_local_reward`、`ShapingCfg`），`docs/design-v2.md`
- 备选注入与打分：`src/swarm_selforg/data/llm_offline.py`（`legal_actions`、`alternates`、`score_group`、`score_states`）
- 分支窗口：`src/swarm_selforg/runner/branch.py`（`branch_rollouts` 的 `group_k`）
- CPU 回归：`scripts/run_v2_cpu_checks.py`，`docs/v2-cpu-checks.md`
- `grant` 最高分检查器：`scripts/audit_grant_alts.py`
- SFT 数据规格（label diff 时对照）：`docs/HANDOFF-sft-data.md`，`docs/sft-data-stats.md`

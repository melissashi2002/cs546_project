# ConPath Preliminary Experiments：设计与结果

> 对应 proposal 第 2 点 **Ancestor retrieval**：在依赖图上沿路径检索当前需要的证据，并与 semantic-only、bounded traversal、full ancestry 对比，同时测试对错边和缺边的鲁棒性。
> 第 1 点（节点粒度）、第 3 点（多 agent 交换）、第 4 点（错误整理）不在 preliminary 范围内。

## 0. 核心假设

> 当前 query 需要的证据，常常**和 query 语义上不像**，但**在依赖链上与 query 相连**。在相同 token 预算下，沿依赖边做 path activation 能比 flat top-k 找回更多必要证据。

例子（MuSiQue）：*"Who is the spouse of the Green performer?"*
第 1 跳：Green → performer = Steve Hillage（第 10 段）；第 2 跳：Steve Hillage → spouse（第 5 段）。
第 5 段讲的是 Steve Hillage，但问题里**没有出现这个名字**，flat 检索很难找到它；沿 "Green → Steve Hillage" 这条边走过去就能找到。

## 1. 实验总览

| 实验 | 回答的问题 | 需要 LLM? | 状态 |
|---|---|---|---|
| E0 诊断 | flat 检索是否系统性地漏掉"依赖前一步"的证据？ | 否 | ✅ 全量已跑 |
| E1 主实验 | 相同 budget 下，图检索是否优于 flat？oracle 图和自建图分别如何？ | 检索层否；QA 和 LLM 建图需要 | ✅ 检索层已跑；⏳ QA、LLM 图待接 endpoint |
| E2 ablation | path activation 的各项设计（深度、seed 数、混合系数、衰减、方向）怎么选？ | 否 | ✅ |
| E3 噪声 | 图中有错边或缺边时，收益还剩多少？ | 否 | ✅ |

## 2. 数据

| 数据 | 用途 | 规模 |
|---|---|---|
| MuSiQue-Ans dev | 主数据：每道题约 20 个段落作为 memory pool，每一跳有标注的 supporting paragraph，子问题间用 `#k` 标出依赖（即 gold DAG） | E0 全量 2417；E1–E3 用分层样本 `data/splits/musique_dev200.json`（2/3/4 跳各 66 条，seed=0） |
| MemoryArena `bundled_shopping` | 只在 E0 中做诊断 | 150 任务 × 6 步 |

`progressive_search`、`group_travel_planner` 和 MuMu-QA 暂未接入，见第 6 节。

## 3. 各实验设计

### E0：dependency gap 诊断（`scripts/e0_diagnostics.py`）
- **做法**：对每一跳的 gold 段落，用三种 query 检索，记录它的排名。
  - `flat`：原始问题（baseline）
  - `path`：原始问题 + 祖先跳的 gold 答案（模拟沿边激活，是一个**上限**）
  - `sub-q`：该跳的子问题（oracle）
- **分组**：按该跳在 decomposition DAG 中的**深度**统计（深度 0 = 不依赖任何前序跳）。
- **指标**：Recall@k；全链覆盖率（整条链的段落都进入 top-k 的比例）。
- **判据**：深度 ≥1 的召回率明显低于深度 0，且 `path` 能补回来，前提才成立；否则需要换方向。
- **shopping**：gold 依赖用属性词匹配推出（第 t 步兼容规则中提到的属性出现在第 j 步所买商品里），比较 recency、BM25 和 dense。

### E1：matched-budget 策略比较（`scripts/e1_context.py`）
- **预算**：256 / 512 / 1024 token（段落平均约 112 token，大约对应 2 / 4 / 9 段）。按分数从高到低贪心装入，装不下的跳过。
- **方法**：

  | 方法 | 说明 |
  |---|---|
  | full history | 全部段落，不受预算限制，作为参考上界 |
  | flat bm25 / flat dense | semantic-only baseline（dense 用 bge-small-en-v1.5） |
  | ppr [graph] | HippoRAG 式 personalized PageRank，以 dense top-3 为 seed |
  | conpath [graph] | spreading activation：dense top-s 作为 seed，沿边传播 d 步，每步乘以衰减系数 λ，最终分数 = α·sim + (1-α)·activation |

- **图**：
  - `mention`：如果段落 v 的标题出现在段落 u 的正文里，就连 u→v。不用 LLM，代表现实中可行的廉价建图。
  - `oracle`：mention 边加上 gold 依赖边，用来测方法上限。
  - `llm`（待跑）：由 LLM 抽取实体后连边，用 `--llm-graph` 开启。
- **指标**：evidence recall、full-chain coverage、context token；`--qa` 开启后再加 EM/F1。

### E2：path activation ablation（`scripts/e2_ablation.py`）
budget 固定为 512，从默认配置（seeds=3, depth=2, λ=0.7, α=0.5, 无向图）出发，每次只改一个参数：depth ∈ {0,1,2,3}、seeds ∈ {1,3,5}、α ∈ {.3,.5,.7}、λ ∈ {.5,.7,.9}、有向或无向，另外对比 PPR 的 seed 数。depth=0 等价于 flat dense。

### E3：边噪声（`scripts/e3_noise.py`）
在 oracle 图上随机删除 10/30/50% 的边，或加入同等比例的随机错边。比较 conpath 和 ppr，并以 flat dense 作参照。

## 4. 结果

### E0（MuSiQue 全量，dense Recall@5）

| 依赖深度 | n | flat | path（上限） | sub-q |
|---|---|---|---|---|
| 0 | 2768 | .88 | .88 | .96 |
| 1 | 2417 | .48 | .84 | .96 |
| 2 | 973 | .48 | .88 | .96 |
| 3 | 246 | .45 | .85 | .90 |

- 依赖前序跳的证据，flat 检索的召回率减半（.88 → 约 .47）；加入祖先答案后回到约 .86，且不随深度下降。
- 用 flat 覆盖整条链代价很高：4 跳题的中位数需要取 14/20 段；如果 k 等于跳数，2/3/4 跳的全链覆盖率只有 23% / 7% / 4%。
- **shopping 不适合测检索**：79% 的依赖指向紧邻的上一步，recency 的 R@1 就是 1.0；完整历史平均只有 2.2k token。

### E1（dev200，evidence recall / full-chain）

| 方法 | B=256 | B=512 | B=1024 |
|---|---|---|---|
| flat bm25 | .33 / .03 | .46 / .08 | .62 / .23 |
| flat dense | .44 / .09 | .58 / .22 | .75 / .44 |
| ppr [mention] | .44 / .10 | .61 / .28 | .78 / .52 |
| conpath [mention] | .44 / .10 | .61 / .31 | .77 / .51 |
| ppr [oracle] | .48 / .16 | **.72 / .48** | **.90 / .79** |
| conpath [oracle] | .46 / .11 | .69 / .41 | .88 / .72 |
| full history | 1.0 / 1.0（平均 2397 token） | | |

### E2（B=512，evidence recall）
- **深度**：oracle 图 0→1 跳从 .58 升到 .67，到 2 跳为 .69，3 跳不再提升。mention 图在 1 跳时就已饱和（.61）。
- **seed 数**：越少越好（oracle 图上 seeds=1 为 .73，seeds=5 为 .65）。seed 太多时，activation 被分散到无关的起点上。
- **α**：.3 与 .5 接近，.7（偏向 sim）明显更差。activation 的权重需要足够大。
- **λ、方向**：影响很小（±.02）。

### E3（oracle 图，B=512，evidence recall）

| 噪声 | conpath | ppr |
|---|---|---|
| 无 | .69 | .72 |
| 删 10% / 30% / 50% | .69 / .66 / .63 | .70 / .67 / .63 |
| 加 10% / 30% / 50% | .69 / .68 / .68 | .71 / .71 / .70 |
| flat dense 参照 | .58 | .58 |

## 5. 结论

1. **前提成立**（E0）：依赖链上的证据会被 flat 检索系统性漏掉，而沿路径检索能找回来。
2. **图检索在相同预算下有效**（E1）：B=512 时，full-chain 从 .22（flat）提升到 .31（mention 图）和 .41–.48（oracle 图）。预算越紧，相对提升越大。
3. **瓶颈在建图，而不在传播算法**：
   - mention 图只覆盖了 **33%** 的 gold 依赖边（平均每题约 10 条边），这就是 mention 与 oracle 之间的差距（.61 vs .69–.72）。
   - E3 显示**漏边的伤害远大于错边**：删 50% 的边掉 .06，加 50% 的错边只掉 .01–.02。所以建图应**偏向高召回**，宁可多连。
4. **目前的 spreading activation 还没有赢过 PPR**：同一张图上 PPR 高 .01–.03。ConPath 要成为贡献点，必须在激活机制上做出 PPR 没有的东西（见下一节），否则只能算"更好的建图 + PPR"。
5. **路径不需要很长**：1–2 跳的传播就已经拿到全部收益，这和 MuSiQue 最多 4 跳的结构一致。

## 6. 局限与下一步

**局限**
- E0 的 `path` 用的是 gold 祖先答案；oracle 图包含 gold 边，这两者都是上限。
- 目前只报告检索层指标，还没有测下游 QA（EM/F1），需要接 LLM。
- 每题只有 20 段的 memory pool，比真实 agent 的历史小得多。
- shopping 的依赖标注是启发式的；只用了一个 embedder（bge-small）。

**下一步（按优先级）**
1. **接 LLM endpoint，跑 `--qa`**：确认 evidence recall 的提升能转化为 EM/F1。
2. **LLM 建图（`--llm-graph`）**：目标是边召回率显著高于 mention 图的 33%。E3 说明多连一些错边代价很小。
3. **让 activation 区别于 PPR**，可以尝试：
   - **query-conditioned 边权**：用 LLM 或 embedding 判断这条边对当前 query 是否相关；
   - **迭代激活**：先读 seed，抽取出中间实体，再用它继续激活（即在线版的 E0 `path` 条件）；
   - **path 级打分**：按整条路径打分，而不是对节点独立打分，类似 PathRAG。
4. **扩大 memory pool**：把多道题的段落混在一起（例如 200 段），制造真实的预算压力。
5. **接入更长程的数据**：MemoryArena `progressive_search` / `group_travel_planner`，以及 MuMu-QA（需先确认数据是否公开）。

## 7. 如何运行

```bash
# 环境（项目内 venv，不影响全局 Python）
python3 -m venv .venv && .venv/bin/pip install datasets rank_bm25 sentence-transformers tiktoken openai

.venv/bin/python scripts/download_data.py      # 下载 MemoryArena + MuSiQue 到 data/
.venv/bin/python scripts/e0_diagnostics.py     # E0，全量约 10 分钟 -> results/e0_diagnostics.json
.venv/bin/python scripts/e1_context.py         # E1 -> results/e1_context.json
.venv/bin/python scripts/e2_ablation.py        # E2 -> results/e2_ablation.json
.venv/bin/python scripts/e3_noise.py           # E3 -> results/e3_noise.json

# 加 QA / LLM 建图（任意 OpenAI-compatible endpoint，例如 vLLM）
export CONPATH_BASE_URL=http://localhost:8000/v1 CONPATH_MODEL=Qwen/Qwen3-8B OPENAI_API_KEY=x
.venv/bin/python scripts/e1_context.py --qa --llm-graph
```

**代码结构**

```
conpath/
  data.py      Episode/Unit 数据结构，MuSiQue loader，分层抽样（固定 split 文件）
  graph.py     mention / oracle / llm 三种建图方式，以及 E3 的边噪声
  retrieve.py  bm25、dense、PPR、ConPath spreading activation，按 token 预算选择
  llm.py       OpenAI-compatible 客户端（带磁盘缓存），QA prompt
  metrics.py   evidence recall、full-chain、EM/F1
  run.py       method × budget 网格评估与汇总
scripts/
  download_data.py  e0_diagnostics.py  e1_context.py  e2_ablation.py  e3_noise.py
```

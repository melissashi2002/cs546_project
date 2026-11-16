# Node Representation：Preliminary Design

> 对应 proposal 第 1 点 **Topical node representations**：把一轮交互拆成话题连贯的片段（topical span），给每段标注角色（constraint / decision / evidence / action / outcome），再与 whole-round、fixed-size 两种节点对比，看更细的粒度带来的收益是否值得多花的抽取成本。
> 场景按 Option A：记忆是逐轮增长的多轮交互历史。

## 0. 核心假设

> 一轮交互里常常混着多个话题，真正需要的证据只占其中一小部分。
> 以整轮为节点时，每选中一个节点都会带进大量无关内容，浪费 token 预算。
> 拆成话题片段后，同样的预算能装下更多必要证据。
> **风险**：拆得太碎会丢失上下文（代词、省略、前提条件），导致片段单独看不懂。

所以要回答两个问题：(1) 更细能否装进更多证据？(2) 更细会不会让证据变得读不懂？

## 1. 数据

| 数据 | 为什么用 | "轮"的定义 | gold 证据 |
|---|---|---|---|
| **LongMemEval-S**（proposal 原定 benchmark） | 真实的多话题对话；每题约 50 个 session、约 115k token，预算压力是真实的 | 一次 user 发言 + assistant 回复 | 数据集标注了哪些 turn 包含答案（`has_answer`）*（字段名需下载后核实）* |
| **多轮 MuSiQue（自建，受控）** | 可以**人为控制每轮混几个话题**，gold 精确到句子 | 一轮里放 m 道不同题目的子问题、答案和证据，m ∈ {1, 2, 4} | 构造时就知道每句话属于哪个话题 |

MuSiQue 的多轮版本和 Option A 主实验用的是同一个数据构造器，可以复用。

## 2. 对比的节点粒度

检索方法**固定**为 flat dense，token 预算也固定，只改节点怎么切。这样差异只来自粒度。

| 编号 | 节点粒度 | 需要 LLM? | 说明 |
|---|---|---|---|
| G1 | whole-round | 否 | 一整轮一个节点（ContextWeaver 的做法） |
| G2 | fixed-size | 否 | 每 128 token 切一块 |
| G3 | sentence | 否 | 每句一个节点，最细的规则切分 |
| G4 | topical span | 是 | LLM 把一轮切成若干话题连贯的片段 |
| G5 | topical span + role | 是 | 在 G4 基础上标注角色，角色标签一起参与 embedding |
| G6 | topical span + 回溯到原轮 | 是 | 用片段检索，选中后放入它所在的整轮（small-to-big），检验"碎片化"问题 |
| Oracle | gold 话题切分 | 否 | 仅多轮 MuSiQue 有，作为上限 |

## 3. 实验步骤

### N0：诊断，值不值得拆（不用 LLM）
- **做法**：在 LongMemEval 中，对包含答案的轮次计算**证据密度** = 证据 turn 的 token 数 / 整轮（或整个 session）的 token 数。
- **判据**：
  - 证据密度普遍很低（比如 < 30%），说明整轮节点浪费严重，值得拆；
  - 证据密度普遍很高（> 70%），说明拆分空间小，保持整轮即可，这时可以直接沿用 ContextWeaver 的做法。

### N1：粒度对比（主实验）
- **做法**：每种粒度在相同预算（例如 1k / 2k / 4k token）下做 flat dense 检索。
- **规则粒度先跑**：G1–G3 和 Oracle 不需要 LLM，先跑，看拆分有没有空间；G4–G6 等接上 LLM 后再跑。
- **多轮 MuSiQue 额外看**：随混合程度 m 增大，whole-round 的劣势是否越来越明显。

### N2：角色标签有没有用
- **做法**：比较 G4 和 G5，再加一个变体：**constraint 节点始终保留**，不参与预算竞争。
- **理由**：约束（比如预算、偏好、"避免某某"）往往和当前问题语义不像，但对决策至关重要。这和第 2 点里"依赖证据和问题不像"是同一类问题。

### N3：粒度 × 建图（与第 2 点衔接，可选）
- **做法**：在 G1 和 G4 上分别用 LLM 建依赖边，比较边的准确率，以及 ConPath 检索的效果。
- **问题**：更细的节点能不能让依赖边更准？整轮节点之间的边往往是"部分相关"的。

## 4. 指标

| 类别 | 指标 | 回答的问题 |
|---|---|---|
| 覆盖 | **evidence recall**：gold 证据 token 被选入上下文的比例 | 装进了多少需要的内容 |
| 纯度 | **context precision**：上下文中属于 gold 证据的 token 比例 | 浪费了多少预算 |
| 下游 | QA EM/F1（需要 LLM） | 装进来的片段能不能用、看不看得懂 |
| 成本 | 切分和标注消耗的 LLM token；节点数量 | 拆分是否划算 |

**碎片化的检测方法**：如果 G4 的 recall 比 G1 高，但 QA 反而下降，而 G6（回溯到原轮）能把 QA 补回来，就说明问题出在碎片化。

## 5. 结果怎么解读

| 结果 | 结论 |
|---|---|
| G3/G4 的 recall 明显高于 G1，且接近 Oracle | 细粒度有价值，LLM 切分可行 |
| G3（句子级）≈ G4（LLM 切分） | 规则切分就够了，不需要花 LLM 成本 |
| G4 recall 高但 QA 低，G6 能补回来 | 碎片化是主要问题，应该"用小片段检索、送入大片段" |
| 各粒度之间差别很小 | 粒度不是瓶颈，保持整轮（与 ContextWeaver 一致），精力转向第 2 点 |
| G5 > G4，或"保留 constraint"有效 | 角色标签有用 |

## 6. 与 ContextWeaver 的关系

ContextWeaver 固定用"一步一个节点"，没有研究粒度。N1 直接回答了一个问题："一轮一个节点是不是最优的？"即使结论是"整轮就够了"，这也是对 ContextWeaver 设计选择的一次验证。

## 6.5 Preliminary 结果（子集，不用 LLM）

运行：`scripts/n0_density.py`（LongMemEval 100 题）和 `scripts/n1_granularity.py --n-lme 20`（LongMemEval 20 题；MuSiQue-mix 每个 m 约 50 个目标题）。检索固定为 bge-small dense。

**N0 证据密度（中位数）**：LongMemEval 中，证据句占所在 turn 的 40%、所在 round 的 **6%**、所在 session 的 1%（每题约 103k token）。MuSiQue-mix 中，证据句占所在 round 的比例为 32% / 15% / 7%（m = 1 / 2 / 4）。

**N1 evidence recall（dense）**

| 粒度 | LME B=512 | LME B=1024 | Mix m=4 B=512 | Mix m=4 B=1024 |
|---|---|---|---|---|
| session | .00 | .10 | — | — |
| round | .17 | .42 | .20 | .37 |
| turn | .70 | .80 | — | — |
| fixed128 | .63 | .85 | .38 | .53 |
| sentence | **.89** | **.94** | **.65** | **.78** |
| oracle span | — | — | .58 | .71 |

- 整轮节点浪费严重：LME 在 B=512 时，round 的 recall 是 .17，sentence 是 .89。
- 话题混合越多，整轮节点越差：MuSiQue-mix 中 B=512 时，round 的 recall 从 .60（m=1）降到 .20（m=4），而 sentence 稳定在 .65–.68。
- 句子级甚至略高于 oracle span，因为证据句本身很短，句子级能装进更多候选。
- BM25 的趋势相同，但句子级的优势较小（LME B=512 时，sentence .80，turn .80）。

**注意**：
- 这些都只是检索指标。句子级节点单独看可能读不懂（碎片化问题），需要 QA 和 G6（用小片段检索、放回整轮）来验证。
- session 和 round 节点超过了 embedding 模型 512 token 的上限，会被截断，对粗粒度节点不利。
- 样本量小（LME 20 题）。

## 7. 实现计划

| 文件 | 内容 | 状态 |
|---|---|---|
| `noderep/data.py` | History/Turn；LongMemEval loader；MuSiQue-mix 构造器（可控混合度 m） | ✅ |
| `noderep/segment.py` | G1–G3、oracle 切分 | ✅；G4–G6（LLM 切分、角色标注、small-to-big）待做 |
| `noderep/metrics.py` | span 级 evidence recall / all-hit / context precision | ✅ |
| `noderep/retrieve.py` | flat dense / BM25 打分，按 token 预算贪心选择 | ✅ |
| `noderep/llm.py` | OpenAI-compatible 客户端（磁盘缓存），给 G4–G6 用 | ✅ |
| `scripts/n0_density.py`、`scripts/n1_granularity.py` | N0、N1 | ✅ |
| `scripts/n2_roles.py` | N2 | 待做 |

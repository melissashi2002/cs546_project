# Part 2, Ancestor Retrieval: Design and Results

> Proposal part 2, **ancestor retrieval**: retrieve the evidence the current query needs by following dependency
> edges in the memory graph, compared with semantic-only retrieval, bounded traversal and full ancestry, and tested
> for robustness to wrong and missing edges.
> (Ported from `archive/docs/preliminary_design.md`; earlier name of this part: ConPath.)

## 0. Hypothesis

The evidence a query needs is often **semantically unlike the query** but **connected to it along a dependency
chain**. At the same token budget, following dependency edges recovers more of the needed evidence than flat top-k.

Example (MuSiQue): *"Who is the spouse of the Green performer?"*
Hop 1: Green → performer = Steve Hillage (paragraph 10). Hop 2: Steve Hillage → spouse (paragraph 5).
Paragraph 5 is about Steve Hillage, a name that **does not appear in the question**, so flat retrieval rarely finds
it; following the edge "Green → Steve Hillage" does.

## 1. Data

| Data | Use | Size |
|---|---|---|
| MuSiQue-Ans validation | Memory pool = the question's 20 paragraphs; gold = each hop's supporting paragraph; `#k` references in the decomposition give the gold dependency DAG | E0: all 2,417 questions; E1–E3: fixed stratified sample `splits/musique_dev200.json` (66 each of 2/3/4 hops, seed 0) |
| MemoryArena `bundled_shopping` | E0 diagnosis only | 150 tasks × 6 steps |

## 2. Methods

**Graphs** (directed edges between paragraphs)

| Graph | Construction | LLM? |
|---|---|---|
| mention | u → v if v's title is mentioned in u's text | No |
| oracle | mention edges + the gold dependency edges (upper bound on edge quality) | No |
| llm | u → v if the LLM lists v's title among the entities u mentions (one call per paragraph) | Yes |

**Retrieval at a token budget B** (greedy fill by score; paragraphs average ~112 tokens)

| Method | Description | Proposal role |
|---|---|---|
| flat bm25 / flat dense | similarity only (dense: bge-small-en-v1.5) | semantic-only baseline |
| bounded traversal | top-3 by similarity as seeds, then graph neighbours breadth-first up to 2 hops, within B | bounded ancestor traversal |
| full ancestry | seeds + everything reachable, **no budget** | unconstrained reference |
| ppr | personalized PageRank seeded by the top-3 similarities (HippoRAG-style) | random walk |
| conpath | spreading activation: seeds propagate along edges for d hops with decay λ; score = α·sim + (1−α)·activation | activation-based traversal |
| full history | all 20 paragraphs, no budget (~2.4k tokens) | reference |

Edges are traversed in both directions: in MuSiQue the question names the first-hop entity, so later evidence is
reached forward from the seed; in an interaction history, the prerequisites of the current request lie backwards.

**Metrics**: evidence recall (share of gold paragraphs selected), full-chain coverage (all gold paragraphs selected),
context tokens, QA EM/F1 (Qwen2.5-7B-Instruct), and for graphs: gold-edge recall and edges per paragraph.

## 3. Experiments

- **E0, dependency gap** (`scripts/e0_diagnostics.py`, no LLM): for each hop's gold paragraph, its rank under
  `flat` (the question), `path` (question + gold answers of ancestor hops: simulates following an edge; upper bound)
  and `sub-q` (the hop's own sub-question; oracle), grouped by the hop's depth in the dependency DAG.
- **E1, matched-budget comparison** (`scripts/e1_context.py`): all methods above at B = 256 / 512 / 1024 on the
  mention, oracle and (with `--llm-graph`) llm graphs; `--qa` adds EM/F1 at B = 512 and for the references.
- **E2, ablation** (`scripts/e2_ablation.py`): ConPath depth, seeds, α, λ, direction at B = 512.
- **E3, edge noise** (`scripts/e3_noise.py`): drop or add 10/30/50% of the oracle graph's edges.

## 4. Retrieval results (no LLM)

### E0 (all MuSiQue validation, dense Recall@5)

| Dependency depth | n | flat | path (upper bound) | sub-q |
|---|---|---|---|---|
| 0 | 2768 | .88 | .88 | .96 |
| 1 | 2417 | .48 | .84 | .96 |
| 2 | 973 | .48 | .88 | .96 |
| 3 | 246 | .45 | .85 | .90 |

- Evidence that depends on an earlier hop: flat recall halves (.88 → ~.47); adding the ancestors' answers brings
  it back to ~.86, independent of depth.
- Covering a whole chain with flat retrieval is expensive: 4-hop questions need a median of 14 of 20 paragraphs;
  with k = number of hops, full-chain coverage is only 23% / 7% / 4% for 2/3/4 hops.
- **Shopping is not a retrieval test**: 79% of dependencies point to the immediately preceding step (recency R@1 =
  1.0), and the whole history is only ~2.2k tokens.

### E1 (dev200, evidence recall / full-chain coverage)

Graph quality: the mention graph contains **30%** of the gold dependency edges (0.50 edges per paragraph); the
oracle graph contains all of them by construction.

| Method | B=256 | B=512 | B=1024 |
|---|---|---|---|
| flat bm25 | .33 / .03 | .46 / .08 | .62 / .23 |
| flat dense | .44 / .09 | .58 / .22 | .75 / .44 |
| bounded traversal [mention] | .44 / .10 | .61 / .29 | .78 / .52 |
| ppr [mention] | .44 / .10 | .61 / .28 | .78 / .52 |
| conpath [mention] | .44 / .10 | .61 / .31 | .77 / .51 |
| bounded traversal [oracle] | .45 / .10 | .68 / .39 | .87 / .72 |
| ppr [oracle] | .48 / .16 | **.72 / .48** | **.90 / .79** |
| conpath [oracle] | .46 / .11 | .69 / .41 | .88 / .72 |

Unbudgeted references: full history recall 1.00 at 2,397 tokens; full ancestry [oracle] .96 (chain .96) at 952
tokens; full ancestry [mention] .72 (chain .41) at 822 tokens.

### E2 (B = 512, evidence recall)

- **Depth**: on the oracle graph 0 → 1 hop raises recall .58 → .67, 2 hops .69, 3 hops no further gain; on the
  mention graph 1 hop already saturates (.61).
- **Seeds**: fewer is better (oracle: 1 seed .73, 5 seeds .65); too many seeds spread activation over irrelevant
  starting points.
- **α**: .3 ≈ .5; .7 (more weight on similarity) is clearly worse, so activation needs enough weight.
- **λ, direction**: small effect (±.02).

### E3 (oracle graph, B = 512, evidence recall)

| Noise | conpath | ppr |
|---|---|---|
| none | .69 | .72 |
| drop 10% / 30% / 50% | .69 / .66 / .63 | .70 / .67 / .63 |
| add 10% / 30% / 50% | .69 / .68 / .68 | .71 / .71 / .70 |
| flat dense reference | .58 | .58 |

### Retrieval findings

1. **The premise holds (E0)**: flat retrieval systematically misses evidence along a dependency chain, and
   following the path recovers it.
2. **Graph retrieval helps at the same budget (E1)**: at B = 512 full-chain coverage rises from .22 (flat) to
   .28–.31 (mention graph) and .39–.48 (oracle graph); the tighter the budget, the larger the relative gain.
3. **The bottleneck is graph construction, not propagation**: the mention graph has only 30% of the gold edges,
   which is the gap between mention (.61) and oracle (.68–.72).
4. **Missing edges hurt far more than wrong ones (E3)**: dropping 50% of edges costs .06, adding 50% wrong edges
   costs .01–.02, so graph construction should favour recall.
5. **Spreading activation does not beat PPR**: on the same graph PPR is .01–.03 higher. The contribution is
   graph construction + graph retrieval, not a new propagation rule.
6. **Paths need not be long**: 1–2 hops capture all of the gain, matching MuSiQue's ≤ 4-hop structure.

## 5. Results with an LLM (Colab, Qwen2.5-7B-Instruct-AWQ)

Run with `notebooks/for_colab.ipynb` on a Colab T4; results in `results/e1_context_qa.*` (6a) and
`results/e1_context_llm.*` (6b, which repeats 6a and adds the LLM graph). Retrieval numbers are identical to
`e1_context_retrieval`. 198 questions, so one standard error on F1 is roughly ±.03.

### QA at B = 512 (EM / F1)

| Method | mention graph | oracle graph | LLM graph |
|---|---|---|---|
| flat bm25 | .19 / .24 | | |
| flat dense | .22 / .29 | | |
| bounded traversal | .24 / .32 | **.27** / .34 | .24 / .32 |
| ppr | .23 / .31 | .26 / .34 | .22 / .31 |
| conpath | .24 / **.32** | .26 / **.35** | .24 / .32 |

Unbudgeted references (EM / F1, tokens):

| Reference | EM / F1 | Tokens | Evidence recall |
|---|---|---|---|
| full history | .31 / .39 | 2,397 | 1.00 |
| full ancestry [oracle] | **.40 / .50** | 952 | .96 |
| full ancestry [mention] | .28 / .37 | 822 | .72 |
| full ancestry [llm] | .27 / .36 | 825 | .71 |

By hop count (F1, B = 512): graph retrieval helps on 2- and 3-hop questions (flat dense .28 / .32 → conpath
[oracle] .38 / .41) but not on 4-hop questions (.25 for every graph method), where even the oracle graph leaves
most chains incomplete at 512 tokens.

### LLM-built graph

| Graph | Gold-edge recall | Edges per paragraph | LLM cost |
|---|---|---|---|
| mention | .30 | .50 | none |
| llm | .28 | .55 | 3,956 calls, 751k prompt + 281k completion tokens (~5.2k tokens per question) |
| oracle | 1.00 | .57 | (gold) |

The LLM graph is no better than the title-mention heuristic: retrieval (.60 vs .61 at B = 512) and QA (.32 vs .32
F1) are the same. Asking a 7B model which titled entities a paragraph mentions mostly rediscovers the explicit
mentions; the missing gold edges are bridges where paragraph u's *answer* (e.g. a person's name) is the title of
paragraph v, which neither method sees.

### Findings from the LLM runs

7. **The retrieval gain turns into better answers**: at B = 512, F1 rises from .29 (flat dense) to .32 with the
   mention graph and .34–.35 with the oracle graph (+.03 / +.06, i.e. about 1 and 2 standard errors). BM25 is clearly
   worse (.24).
8. **Precise context beats more context**: full ancestry on the oracle graph (952 tokens) gets F1 .50, well above
   the full history (.39 at 2,397 tokens). The 7B reader is hurt by the 16 distractor paragraphs, so a correct
   dependency graph helps even without a budget. With imperfect graphs (mention, llm), full ancestry drops 28% of
   the evidence and falls below the full history (.36–.37).
9. **Graph construction is still the bottleneck**: the LLM-built graph recovers .28 of the gold edges, the same as
   the mention graph, so the oracle gap (.32 → .35 F1 at B = 512; .37 → .50 unbudgeted) remains open. Edge
   construction that looks at a paragraph's answer, not just the entities it mentions, is the next step.
10. **Propagation rule matters least**: on every graph, bounded traversal, PPR and spreading activation are within
    .01–.02 F1 of each other.

Not run (future work): GNN-based edge/node scoring (needs training data and training time); beam search from
roots (PPR and activation already cover random-walk and backward-search style traversal); a memory pool larger
than 20 paragraphs (e.g. mixing questions as in part 1's MuSiQue-mix) for more realistic budget pressure.

## 6. Limitations

- E0's `path` uses gold ancestor answers and the oracle graph contains the gold edges: both are upper bounds.
- QA uses one 7B reader and EM/F1 only (no LLM judge); 198 questions, and no per-question scores were saved,
  so differences of ~.03 F1 are about one standard error.
- The LLM graph uses the same 7B model; a stronger model might build better edges.
- Each question's pool is only 20 paragraphs, far smaller than a real agent history.
- One embedder (bge-small); shopping dependencies are heuristic.

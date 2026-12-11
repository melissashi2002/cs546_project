# Node Representation: Preliminary Design

> Corresponds to point 1 of the proposal, **Topical node representations**: split each interaction round into topically coherent spans, label each span with a role (constraint / decision / evidence / action / outcome), and compare against whole-round and fixed-size nodes to see whether the gains from finer granularity justify the extra extraction cost.
> Setting (Option A): memory is a multi-round interaction history that grows round by round.

## 0. Core hypothesis

> A single interaction round often mixes several topics, and the evidence actually needed is a small fraction of it.
> With whole rounds as nodes, every selected node drags in a lot of irrelevant content and wastes the token budget.
> With topical spans as nodes, the same budget can hold more of the necessary evidence.
> **Risk**: splitting too finely loses context (pronouns, ellipsis, preconditions), so a span may not be understandable on its own.

So there are two questions: (1) does finer granularity fit more evidence into the budget? (2) does finer granularity make that evidence harder to use?

## 1. Data

| Dataset | Why | Definition of a "round" | Gold evidence |
|---|---|---|---|
| **LongMemEval-S** (benchmark named in the proposal) | Real multi-topic conversations; ~50 sessions and ~115k tokens per question, so budget pressure is real | One user message + the assistant reply | Turns annotated with `has_answer` |
| **Multi-round MuSiQue (built by us, controlled)** | We can **control how many topics are mixed into each round**, and gold is sentence-level | Each round holds paragraphs from m different questions, m ∈ {1, 2, 4} | Known at construction time which sentence belongs to which topic |

The multi-round MuSiQue construction reuses the same data builder as the Option A main experiments.

## 2. Node granularities compared

Retrieval is **fixed** to flat dense retrieval and the token budget is fixed; only the way nodes are cut changes, so any difference comes from granularity.

| ID | Granularity | Needs LLM? | Description |
|---|---|---|---|
| G1 | whole-round | No | One node per round (the ContextWeaver choice) |
| G2 | fixed-size | No | 128-token chunks |
| G3 | sentence | No | One node per sentence; the finest rule-based split |
| T | TextTiling | No | Non-LLM topical split: cut where adjacent-sentence embedding similarity has a deep valley |
| G4 | topical span | Yes | LLM splits a round into topically coherent spans |
| G5 | topical span + role | Yes | G4 plus a role label; the role and topic label are included in the embedding key |
| G6 | topical span → parent round | Yes | Retrieve with spans, then hand the model the whole round each selected span came from (small-to-big); tests the fragmentation problem |
| Oracle | gold topical split | No | MuSiQue-mix only; upper bound |

## 3. Experiments

### N0: diagnosis — is splitting worth it? (no LLM)
- **Method**: on LongMemEval, for rounds that contain the answer, compute **evidence density** = tokens of the evidence / tokens of the whole turn (or round, or session).
- **Decision rule**:
  - If density is generally low (e.g. < 30%), whole-round nodes waste a lot of budget and splitting is worthwhile.
  - If density is generally high (> 70%), there is little room to gain from splitting; keep whole rounds, as ContextWeaver does.

### N1: granularity comparison (main experiment)
- **Method**: for each granularity, flat dense retrieval at the same budgets (e.g. 512 / 1k / 2k tokens).
- **Rule-based granularities first**: G1–G3, TextTiling and Oracle need no LLM, so they run first to see whether there is room to gain; G4–G6 run once an LLM is connected.
- **Extra on MuSiQue-mix**: check whether the disadvantage of whole-round nodes grows as the mixing level m increases.
- **N1b, segmentation quality**: on MuSiQue-mix, compare each segmentation against the oracle topical blocks (boundary P/R/F1, fragmentation, purity) and report its LLM cost.

### N2: are role labels useful?
- **Method**: compare G4 with G5, plus one variant: **constraint nodes are pinned** — a share of the budget (25%) is reserved for the best-scoring constraint nodes.
- **Rationale**: constraints (budgets, preferences, "avoid X") are often semantically unlike the current question but critical for the decision. This is the same kind of problem as in point 2, where the needed evidence does not look like the question.

### N3: granularity × graph construction (bridges to point 2)
- **Method**: on G1 and G4 nodes, build prerequisite edges with an LLM, inferred separately from topical similarity: when a node arrives, its K most similar earlier nodes are shortlisted and the LLM decides which are genuine prerequisites. Parents always precede children, so the graph is acyclic by construction (also verified explicitly). Compare edge accuracy against a similarity-only baseline, and measure whether adding parents of selected nodes improves coverage of all hops.
- **Question**: do finer nodes make dependency edges more accurate? Edges between whole-round nodes are often only "partially" relevant.

## 4. Metrics

| Category | Metric | Question it answers |
|---|---|---|
| Coverage | **evidence recall**: share of gold evidence included in the context | How much of what is needed got in |
| Purity | **context precision**: share of context tokens that are gold evidence | How much budget is wasted |
| Downstream | QA EM/F1 (MuSiQue), LLM judge (LongMemEval) | Can the selected spans actually be used and understood |
| Cost | LLM tokens spent on segmentation and labelling; number of nodes | Is splitting worth it |

**Detecting fragmentation**: if G4 has higher recall than G1 but lower QA, and G6 (expanding back to the round) recovers QA, the problem is fragmentation.

## 5. How to read the results

| Result | Conclusion |
|---|---|
| G3/G4 recall clearly above G1 and close to Oracle | Finer granularity helps; LLM segmentation is viable |
| G3 (sentence) ≈ G4 (LLM) | Rule-based splitting is enough; the LLM cost is not needed |
| G4 recall high but QA low, and G6 recovers it | Fragmentation is the main issue; retrieve small, hand over big |
| Little difference between granularities | Granularity is not the bottleneck; keep whole rounds (as ContextWeaver) and focus on point 2 |
| G5 > G4, or pinning constraints helps | Role labels are useful |

## 6. Relation to ContextWeaver

ContextWeaver fixes "one step per node" and does not study granularity. N1 directly answers whether one node per round is optimal. Even if the answer is "whole rounds are enough", that is a validation of ContextWeaver's design choice.

## 6.5 Preliminary results (subset, no LLM)

Runs: `scripts/n0_density.py` (100 LongMemEval questions) and `scripts/n1_granularity.py --n-lme 20` (20 LongMemEval questions; ~50 target questions per m on MuSiQue-mix). Retrieval fixed to bge-small dense.

**N0 evidence density (median)**: on LongMemEval, the evidence sentence is 40% of its turn, **6%** of its round, and 1% of its session (~103k tokens per question). On MuSiQue-mix, the evidence sentence is 32% / 15% / 7% of its round (m = 1 / 2 / 4).

**N1 evidence recall (dense)**

| Granularity | LME B=512 | LME B=1024 | Mix m=4 B=512 | Mix m=4 B=1024 |
|---|---|---|---|---|
| session | .00 | .10 | — | — |
| round | .17 | .42 | .20 | .37 |
| turn | .70 | .80 | — | — |
| fixed128 | .63 | .85 | .38 | .53 |
| sentence | **.89** | **.94** | **.65** | **.78** |
| oracle span | — | — | .58 | .71 |

- Whole-round nodes are very wasteful: on LME at B=512, round recall is .17 vs .89 for sentence.
- The more topics are mixed, the worse whole rounds get: on MuSiQue-mix at B=512, round recall drops from .60 (m=1) to .20 (m=4), while sentence stays at .65–.68.
- Sentence-level is even slightly above the oracle spans, because evidence sentences are short and sentence nodes fit more candidates.
- BM25 shows the same trend, but the sentence-level advantage is smaller (LME B=512: sentence .80, turn .80).

**Caveats** (being addressed in the current runs):
- These are retrieval metrics only. Sentence nodes may not be understandable on their own (fragmentation); QA and G6 are needed to check this.
- Session and round nodes exceeded the 512-token limit of the embedding model and were truncated, which hurts coarse granularities. *(Fixed: long nodes are now scored by max-sim over 400-token chunks.)*
- LME gold was the sentence containing the answer string verbatim, which favours sentence-sized nodes and keeps only extractive questions. *(Fixed: a turn-level gold using the `has_answer` turns, covering all non-abstention question types, is now the default; sentence gold is kept for comparison.)*
- Small sample (20 LME questions).

## 6.6 Results with the LLM (MuSiQue-mix)

Setup: Qwen2.5-7B-Instruct (AWQ 4-bit, vLLM on a Colab T4) for segmentation, role labels and QA; bge-small dense
retrieval; ~50 target questions per m. LongMemEval-S with the LLM is still pending (cost); N3 is in Section 6.7.

**N1b: segmentation quality against the gold topic blocks** (20 histories per m; TextTiling depth 0.6, tuned on
a disjoint dev split)

| m | Segmenter | Nodes (gold) | Boundary F1 | Boundary P / R | Fragmentation | Purity | LLM tokens per 1k history tokens |
|---|---|---|---|---|---|---|---|
| 2 | sentence | 204 (40) | .23 | .13 / .97 | .94 | 1.00 | 0 |
| 2 | TextTiling | 40 | **.61** | .62 / .61 | **.12** | .88 | 0 |
| 2 | LLM (G4) | 106 | .40 | .25 / .94 | .68 | **.99** | 4044 |
| 4 | sentence | 412 (80) | .31 | .18 / .97 | .94 | 1.00 | 0 |
| 4 | TextTiling | 111 | **.66** | .56 / .82 | **.25** | .92 | 0 |
| 4 | LLM (G4) | 197 | .51 | .35 / .91 | .60 | **.99** | 2979 |

- The LLM finds almost every true topic boundary (recall .91–.94) and almost never mixes two topics in one node
  (purity .99), but it splits each topic into ~2.5 nodes (precision .25–.35), so it over-segments.
- TextTiling, with no LLM, gets the best boundary F1 and the right number of nodes. The LLM costs about 3–4× the
  history length in tokens.

**N1: evidence recall at B = 512 tokens (dense)**

| Method | m=1 | m=2 | m=4 |
|---|---|---|---|
| round (G1, ContextWeaver-style) | .60 | .37 | .19 |
| fixed128 (G2) | .61 | .45 | .38 |
| sentence (G3) | **.68** | **.66** | **.65** |
| oracle topic block | .60 | .60 | .58 |
| TextTiling (no LLM, tuned depth) | .60 | .49 | .52 |
| sentence → round (G6, rule) | .64 | .59 | .53 |
| LLM span (G4) | .62 | .56 | .52 |
| LLM span + role/topic key (G5) | .65 | .63 | .59 |
| LLM span → round (G6) | .63 | .48 | .49 |

**QA F1 at B = 512 tokens (dense; EM in brackets)**

| Method | m=1 | m=2 | m=4 |
|---|---|---|---|
| round (G1) | .29 (.18) | .24 (.12) | .21 (.15) |
| fixed128 (G2) | .27 (.16) | .29 (.22) | .19 (.08) |
| sentence (G3) | .29 (.12) | .25 (.08) | .24 (.08) |
| oracle topic block | .29 (.18) | .29 (.18) | .30 (.21) |
| TextTiling (no LLM, tuned depth) | .29 (.18) | .24 (.14) | .31 (**.23**) |
| sentence → round (G6, rule) | .31 (.20) | **.33** (.18) | .28 (.19) |
| LLM span (G4) | **.36** (.22) | .32 (.18) | .31 (.15) |
| LLM span + role/topic key (G5) | .34 (.18) | .28 (.14) | **.32** (.15) |
| LLM span → round (G6) | .34 (.20) | .25 (.12) | .25 (.15) |

TextTiling rows come from a rerun with the tuned depth (0.6); the first run had used the untuned default (0.12)
because the tuned value was not found (fixed in `scripts/n1_granularity.py`). The committed
`results/n1_granularity_mix_llm.{json,log}` are from the rerun; only the TextTiling rows changed.

**Findings**
1. **Whole-round nodes break down as topics mix.** Recall falls .60 → .37 → .19 from m=1 to m=4, and QA F1 is the
   lowest at m=4 (.21).
2. **Highest recall is not highest QA: fragmentation is real.** Sentence nodes have the best recall at every m but
   among the worst QA F1 (.24–.29). Expanding the same sentences to their rounds (G6) lowers recall but raises QA
   (e.g. m=2: .25 → .33). This is the fragmentation pattern from Section 4.
3. **LLM topical spans give the best or near-best QA** (.31–.36), above whole rounds and sentences at every m,
   despite lower recall than sentences: the spans keep enough context to be usable.
4. **Role/topic labels in the retrieval key help retrieval** (G5 > G4 recall at every m, e.g. m=4 .52 → .59); the
   QA effect is mixed.
5. **Cost:** LLM segmentation costs ~3–4k LLM tokens per 1k history tokens, while TextTiling (no LLM) matches the
   gold topics better and, at m=4, matches LLM spans on QA (F1 .31 vs .31–.32; best EM .23). At m=2 it does not
   (.24 vs .32), and at m=1 it behaves like whole rounds (21 nodes vs 20 rounds; F1 .29 vs .36 for LLM spans).
   So the LLM's advantage over a cheap topical split is not consistent at this sample size.

**Caveats:** ~50 questions per cell, so QA differences of ~.05 are within noise (no significance test yet). Absolute
QA is low because MuSiQue is hard multi-hop and the model is a 4-bit 7B. Single run, single model.

## 6.7 N3: prerequisite edges

MuSiQue-mix m=2, 25 histories / 50 questions, 82 gold prerequisite edges (from the question decompositions);
`results/n3_edges_m2_full.*`. Candidate parents = the 6 most similar earlier nodes. *sim* links each node to its most
similar earlier node; *llm* lets the LLM (Qwen2.5-7B-Instruct-AWQ) pick the true prerequisites among the 6 candidates.
An earlier 10-question pilot (17 edges) is in `results/n3_edges_m2.*`; it is superseded by this run (see the note
at the end).

| Nodes | Edges | Recall | Precision | Shortlist recall | Edges per node | LLM cost |
|---|---|---|---|---|---|---|
| round (G1) | sim | .18 | .18 | .67 | 0.95 | |
| round (G1) | llm | .09 | .22 | .67 | 0.21 | 475 calls, 552k tokens |
| oracle block | sim | .27 | **.27** | **.78** | 0.97 | |
| oracle block | llm | .16 | .25 | **.78** | 0.31 | 975 calls, 884k tokens |
| LLM span (G4) | sim | **.30** | .14 | .76 | 0.99 | |
| LLM span (G4) | llm | .22 | .15 | .76 | 0.52 | 2,619 calls, 1.24M tokens |

All-hop hit / evidence recall when each selected node also brings its parents ("deps"):

| Nodes | Selection | B=256 | B=512 | B=1024 |
|---|---|---|---|---|
| round | plain | .00 / .21 | .06 / **.37** | .16 / **.47** |
| round | deps:sim | .00 / .21 | .06 / .33 | .04 / .42 |
| round | deps:llm | .00 / .21 | .04 / .35 | .16 / .46 |
| oracle | plain | .10 / **.45** | .20 / **.60** | .48 / **.75** |
| oracle | deps:sim | .04 / .37 | .16 / .53 | .46 / .73 |
| oracle | deps:llm | .10 / .44 | .18 / .57 | .44 / .74 |
| LLM span | plain | .10 / **.45** | .18 / **.56** | .44 / **.74** |
| LLM span | deps:sim | .08 / .44 | .18 / .54 | .40 / .73 |
| LLM span | deps:llm | .10 / .44 | .12 / .51 | .36 / .70 |

**Findings (n = 82 edges)**
1. **Many true prerequisites do not look like their dependents.** Even with 6 candidates, 22–33% of true parents are
   never in the similarity shortlist, which caps recall for any similarity-seeded method. This supports moving
   beyond similarity for ancestor retrieval (part 2).
2. **Finer nodes make prerequisites easier to find:** shortlist recall .67 (round) → .78 (oracle) / .76 (LLM span),
   and similarity-edge recall .18 → .27 / .30. Round nodes mix topics, so their links are only partly relevant.
3. **LLM verification does not produce better edges with a 7B model.** It keeps only 0.2–0.5 edges per node and
   loses a third to a half of the recall (.18 → .09, .27 → .16, .30 → .22) for no real precision gain (±.04).
   The model often rejects true prerequisites that it sees among the candidates.
4. **Adding parents to the context never helps here.** At every budget and node type, plain selection is equal or
   better: each parent takes budget from a directly relevant node, and with edge precision ≤ .27 most added parents
   are not evidence. Dependency expansion only pays off with high-precision edges, consistent with part 2 where the
   oracle graph helps and noisy graphs help little.

*Pilot vs. full run.* The pilot's headline (LLM edges 3× more precise than similarity on round nodes, .60 vs .18) and
its small deps gains (+.1 all-hop on finer nodes) came from 17 edges and do not hold on 82 edges; findings 1 and 2
hold in both.

## 6.8 LongMemEval-S (turn-level gold, no LLM segmentation)

40 questions, turn-level gold (all `has_answer` turns, all non-abstention question types), bge-small dense
retrieval; QA by Qwen2.5-7B-Instruct with an LLM judge at B = 1024.

| Method | Nodes / history | Token recall B=512 | B=1024 | B=2048 | QA judge acc. B=1024 |
|---|---|---|---|---|---|
| session | 48 | .00 | .05 | .21 | .07 |
| round (G1) | 246 | .20 | .44 | .65 | .35 |
| turn | 495 | **.66** | **.76** | .88 | .45 |
| fixed128 (G2) | 1102 | .60 | .72 | **.90** | .47 |
| sentence (G3) | 5480 | .49 | .59 | .66 | **.60** |
| sentence → round (G6) | 5480 | .56 | .69 | .87 | .47 |
| TextTiling* | 4278 | .50 | .61 | .70 | .55 |

\*Confirmed: this run used the untuned default depth (0.12), so TextTiling is nearly sentence-level here; do not use
this row.

QA judge accuracy at B = 1024 by question type (small n per type):

| Type | n | round | turn | fixed128 | sentence | sentence → round |
|---|---|---|---|---|---|---|
| single-session-user | 5 | 1.00 | 1.00 | .80 | 1.00 | 1.00 |
| single-session-assistant | 6 | .83 | .67 | .83 | .83 | .67 |
| knowledge-update | 7 | .43 | .71 | .86 | **1.00** | .86 |
| multi-session | 8 | .12 | .12 | .12 | **.38** | **.38** |
| temporal-reasoning | 13 | .00 | .23 | .23 | **.31** | .08 |
| single-session-preference | 1 | .00 | .00 | .00 | .00 | .00 |

The sentence-level advantage comes from the question types that need several facts from different sessions
(multi-session, knowledge-update, temporal). On single-session questions all fine-grained units tie.

**Findings**
1. **Whole rounds are again among the worst** (QA .35 vs .45–.60 for finer units); whole sessions fail (.07).
2. **The sentence-gold bias was real.** With sentence gold (Section 6.5) sentences had the best recall (.94 at 1k);
   with turn gold they cover less of the gold turns than turn/fixed nodes (.59 vs .76).
3. **But sentences give the best QA (.60).** In chat, one user sentence usually carries the fact on its own
   ("I graduated with a degree in Business Administration"), and small nodes let the budget reach many sessions,
   which multi-session questions need: the gain is on multi-session (.38 vs .12 for rounds), knowledge-update
   (1.00 vs .43) and temporal questions (.31 vs .00), while single-session questions tie. Expanding sentences
   to rounds (G6) lowers QA here (.60 → .47).
4. **The best node unit depends on the data.** In multi-hop documents (MuSiQue-mix) sentences are fragments and
   coherent units (LLM spans, small-to-big) answer best; in conversations, sentence nodes answer best. Whole rounds
   lose on both.
5. Token recall measures how much of each gold turn is included, which under-credits small nodes that include only
   the answer-bearing sentence; QA is the more relevant metric here.

## 7. Implementation

| File | Contents | Status |
|---|---|---|
| `noderep/data.py` | History/Turn (with speaker, date); LongMemEval loader with sentence or turn gold; MuSiQue-mix builder (controllable m, hop-ordered paragraphs, gold prerequisite edges) | ✅ |
| `noderep/segment.py` | Node schema (source spans, round, speakers, role, topic, validity, token cost); G1–G3, TextTiling, LLM topical spans + roles (G4/G5), oracle; segmentation quality vs oracle | ✅ |
| `noderep/retrieve.py` | Dense (chunked max-sim) / BM25 scoring; budgeted selection: plain, small-to-big (G6), constraint pinning (N2), dependency expansion (N3) | ✅ |
| `noderep/edges.py` | LLM prerequisite edges with similarity shortlist, similarity-only baseline, acyclicity check, edge evaluation | ✅ |
| `noderep/qa.py` | Context assembly with provenance; QA; EM/F1 and LongMemEval-style LLM judge | ✅ |
| `noderep/llm.py` | OpenAI-compatible client with disk cache, parallel prefetch, per-tag token accounting | ✅ |
| `noderep/metrics.py` | Span-level evidence recall / token recall / all-hit / precision; QA EM/F1 | ✅ |
| `noderep/experiment.py` | Shared runner: segmentation × selection × budget, per-type breakdown, cost | ✅ |
| `scripts/n0_density.py` | N0 | ✅ |
| `scripts/n1_granularity.py` | N1, G4–G6, N2, QA | ✅ (MuSiQue-mix with the LLM; LongMemEval rule-based only) |
| `scripts/n1b_segmentation.py` | N1b segmentation quality | ✅ (20 histories per m, Colab) |
| `scripts/n3_edges.py` | N3 | ✅ (50 questions, Colab) |

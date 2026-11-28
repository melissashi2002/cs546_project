# Exploring Self-Improving Agentic Systems with DAG Memory

CS546 (Advanced NLP) project, UIUC. Agent memory is kept as a DAG of interaction records with edges from
supporting to dependent records, and each query gets a budgeted view of it. With the LLM held fixed, the project
studies four memory operations ([proposal](docs/proposal/proposal.pdf)):

| Part | Question | Status | Where |
|---|---|---|---|
| 1. Node representation | What should a memory node be: whole round, chunk, sentence, or topical span with a role? | Done | `noderep/`, [design doc](docs/node_representation_design.md) |
| 2. Ancestor retrieval | Can walking prerequisite edges recover evidence that flat retrieval misses? | Retrieval-level results on gold edges; QA and LLM-built edges missing | `archive/` (ConPath, E0–E3) |
| 3. Multi-agent context exchange | What should a coordinator give each worker, and how are results merged back? | Not started in this repo | – |
| 4. Error consolidation | Does compacting resolved errors into lessons reduce repeated mistakes? | Not started in this repo | – |

## TODO

**Part 1: node representation (wrap-up)**
- [ ] Replace `results/n1_granularity_mix_llm.{json,log}` with the rerun from Drive (the committed files predate
      the TextTiling depth fix; the design doc already has the correct numbers)
- [ ] Add a cross-dataset summary and a limitations list to the design doc (§6.9)
- [ ] Optional: N3 at full scale (`n3_edges.py --groups 25`, ~50 questions; the current run is a 10-question pilot)
- [ ] Optional: LLM segmentation on LongMemEval-S (`--n-lme 10`; ~10k LLM calls for 40 questions)
- [ ] Optional: N2 constraint pinning (`llm_role+pin`), which only runs together with LLM segmentation on LongMemEval

**Part 2: ancestor retrieval**
- [ ] Bring ConPath back from `archive/` onto the shared code in `noderep/`
- [ ] QA for flat vs. graph retrieval (reuse `noderep/qa.py`)
- [ ] Graph retrieval on LLM-built edges (from `noderep/edges.py`) instead of gold edges
- [ ] Decide on GNN scoring: needs training data and time; otherwise state it as future work

**Part 3: multi-agent context exchange**
- [ ] Owner and benchmark (option: MuSiQue decompositions as subtasks, reusing the retriever and QA)
- [ ] Compare our exchange vs. full history sharing vs. result-only handoff (task success, team tokens)

**Part 4: error consolidation and self-improvement**
- [ ] Owner and benchmark (ALFWorld or MemoryArena: tasks with failures and retries)
- [ ] Compare no pruning vs. pruning vs. pruning + lessons; evolving memory vs. frozen snapshot

**Baselines (proposal)**
- [ ] Sliding window (easy to add to `noderep/retrieve.py`)
- [ ] Rolling summary (needs an LLM)
- [ ] G-Memory, Reflexion: full reimplementation; otherwise compare in related work only

**Final deliverables**
- [ ] Final presentation (5 min): fill the `TBD` placeholders on the results slides
- [ ] Final report: explain changes from the proposal (MuSiQue instead of HotpotQA; what was not run)

## Part 1: node representation

What should a memory node be (session / round / turn / fixed-size / sentence / TextTiling / LLM topical span
with roles), measured at matched token budgets with retrieval held fixed, plus prerequisite edges between nodes.
Design, results and findings: [docs/node_representation_design.md](docs/node_representation_design.md).

### Layout

```
noderep/          the code (source of truth)
  data.py         Turn/History; LongMemEval loader (sentence or turn gold); MuSiQue-mix builder
  segment.py      node schema + segmenters: round, turn, fixed128, sentence, TextTiling, LLM spans (+roles), oracle
  retrieve.py     dense (chunked max-sim) / BM25 scoring; budgeted selection: plain, small-to-big, pinning, deps
  edges.py        LLM prerequisite edges, similarity baseline, acyclicity check, edge evaluation
  qa.py           context assembly, QA, EM/F1 and LLM judge
  metrics.py      evidence / token recall, precision, QA scores
  llm.py          OpenAI-compatible client with disk cache, parallel prefetch, token accounting
  experiment.py   shared runner: segmentation x selection x budget (+QA), per-type breakdown, cost
scripts/          one script per experiment (N0, N1, N1b, N3) + data download
notebooks/
  for_colab.ipynb          runs the LLM experiments on a Colab GPU; it embeds copies of noderep/ and
                           scripts/ (one %%writefile cell per file), so edit the .py files, not the notebook
  for_colab_result.ipynb   the executed run with its outputs (record of the reported results)
results/          final results (.json + .log); cache/ = LLM responses (git-ignored)
  preliminary/    early runs referenced in the design doc (sentence gold, 20 questions)
docs/
  node_representation_design.md   design, results, findings
  proposal/       proposal, proposal feedback, proposal slides (PDF)
archive/          earlier work outside node representation (ConPath / part 2, E0–E3, MemoryArena)
data/             datasets (git-ignored; see Setup)
```

### Setup

```bash
python3 -m venv .venv && .venv/bin/pip install datasets huggingface_hub rank_bm25 sentence-transformers tiktoken numpy openai
.venv/bin/python scripts/download_data.py   # MuSiQue (validation) + LongMemEval-S (cleaned) -> data/
```

### Experiments

Without an LLM (CPU is enough):

```bash
.venv/bin/python scripts/n0_density.py --n 100                          # N0 evidence density
.venv/bin/python scripts/n1b_segmentation.py                            # N1b segmentation quality (+ TextTiling tuning)
.venv/bin/python scripts/n1_granularity.py --n-lme 40 --lme-gold turn   # N1 granularity x budget
```

With an LLM (any OpenAI-compatible endpoint: `NODEREP_BASE_URL`, `NODEREP_MODEL`, `OPENAI_API_KEY`,
`NODEREP_WORKERS`). The reported results used Qwen2.5-7B-Instruct-AWQ on a Colab T4 via
[notebooks/for_colab.ipynb](notebooks/for_colab.ipynb):

```bash
.venv/bin/python scripts/n1b_segmentation.py --llm --groups 20 --ms 2,4                     # -> n1b_segmentation_llm
.venv/bin/python scripts/n1_granularity.py --skip-lme --llm --qa --tag mix_llm              # MuSiQue-mix, G4-G6 + QA
.venv/bin/python scripts/n1_granularity.py --skip-mix --n-lme 40 --qa --tag lme_rule        # LongMemEval + QA
.venv/bin/python scripts/n3_edges.py --m 2 --groups 5 --nodes round,oracle,llm             # N3 edges (pilot)
```

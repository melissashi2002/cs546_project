# Node Representation for Agent Memory

CS546 project, part 1 (**topical node representations**): what should a memory node be (session / round /
turn / fixed-size / sentence / TextTiling / LLM topical span with roles), measured at matched token budgets
with retrieval held fixed, plus prerequisite edges between nodes.

Design, results and findings: [docs/node_representation_design.md](docs/node_representation_design.md).

## Layout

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

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install datasets huggingface_hub rank_bm25 sentence-transformers tiktoken numpy openai
.venv/bin/python scripts/download_data.py   # MuSiQue (validation) + LongMemEval-S (cleaned) -> data/
```

## Experiments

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

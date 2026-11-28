# Part 1: Node Representation

What should a memory node be (session / round / turn / fixed-size / sentence / TextTiling / LLM topical span with
roles), measured at matched token budgets with retrieval held fixed, plus prerequisite edges between nodes. Data:
LongMemEval-S and MuSiQue-mix (1, 2 or 4 MuSiQue questions mixed into each round).

Design, results and findings: [docs/design.md](docs/design.md).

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
scripts/          one script per experiment: n0_density, n1_granularity, n1b_segmentation, n3_edges
notebooks/
  for_colab.ipynb          runs the LLM experiments on a Colab GPU; it embeds copies of noderep/, scripts/ and
                           ../download_data.py (one %%writefile cell per file), so edit the .py files, not the notebook
  for_colab_n3_full.ipynb  N3 only, at full scale (50 questions); writes results/n3_edges_m2_full.*
  for_colab_result.ipynb   the executed run with its outputs (record of the reported results; written before the
                           repo was split into part folders, so its paths are /content/cs546/noderep etc.)
results/          final results (.json + .log); n3_edges_m2.* = 10-question pilot, n3_edges_m2_full.* = reported; cache/ = LLM responses (git-ignored)
  preliminary/    early runs referenced in the design doc (sentence gold, 20 questions)
docs/design.md    design, results, findings
```

## Run

Uses the repo's `.venv` and `data/` (from `download_data.py` at the repo root). Without an LLM (CPU is enough):

```bash
cd part1_node_representation
../.venv/bin/python scripts/n0_density.py --n 100                          # N0 evidence density
../.venv/bin/python scripts/n1b_segmentation.py                            # N1b segmentation quality (+ TextTiling tuning)
../.venv/bin/python scripts/n1_granularity.py --n-lme 40 --lme-gold turn   # N1 granularity x budget
```

With an LLM (any OpenAI-compatible endpoint: `NODEREP_BASE_URL`, `NODEREP_MODEL`, `OPENAI_API_KEY`,
`NODEREP_WORKERS`). The reported results used Qwen2.5-7B-Instruct-AWQ on a Colab T4 via
[notebooks/for_colab.ipynb](notebooks/for_colab.ipynb):

```bash
../.venv/bin/python scripts/n1b_segmentation.py --llm --groups 20 --ms 2,4                     # -> n1b_segmentation_llm
../.venv/bin/python scripts/n1_granularity.py --skip-lme --llm --qa --tag mix_llm              # MuSiQue-mix, G4-G6 + QA
../.venv/bin/python scripts/n1_granularity.py --skip-mix --n-lme 40 --qa --tag lme_rule        # LongMemEval + QA
../.venv/bin/python scripts/n3_edges.py --m 2 --groups 5 --nodes round,oracle,llm             # N3 edges (pilot, superseded)
../.venv/bin/python scripts/n3_edges.py --m 2 --groups 25 --nodes round,oracle,llm --tag full  # N3 full
```

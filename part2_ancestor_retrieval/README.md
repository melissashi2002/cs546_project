# Part 2: Ancestor Retrieval

Retrieve the evidence a query needs by following dependency edges in the memory graph (personalized PageRank,
spreading activation, bounded traversal), compared with flat retrieval and full ancestry at matched token budgets,
on MuSiQue (198 questions, 66 each of 2/3/4 hops, 20 paragraphs each).

Design, results and findings: [docs/design.md](docs/design.md).

## Layout

```
conpath/          the code (source of truth)
  data.py         MuSiQue episodes: paragraphs, gold evidence, gold dependency edges
  graph.py        mention / oracle / LLM-built graphs, edge noise, gold-edge recall
  retrieve.py     flat bm25 / dense, bounded traversal, full ancestry, PPR, spreading activation, budgeted selection
  llm.py          OpenAI-compatible client (disk cache, parallel prefetch, token accounting), QA prompt
  metrics.py      evidence recall, full-chain coverage, EM / F1
  run.py          evaluation loop, graph report, results + log writer
scripts/          e0_diagnostics (dependency gap), e1_context (main comparison), e2_ablation, e3_noise
splits/           the fixed 198-question sample (named dev200: 200 // 3 = 66 per hop count)
notebooks/
  for_colab.ipynb runs the LLM steps (QA, LLM-built graph) on a Colab GPU; it embeds copies of conpath/,
                  scripts/common.py, scripts/e1_context.py and the split, so edit the .py files, not the notebook
  for_colab_result.ipynb  the executed run with its outputs (written before the folder rename, so its paths are
                  /content/cs546/ancestor_retrieval)
results/          one file per script run (E1 runs have a .json and a .log; E0, E2 and E3 have a .json only):
                  e0_diagnostics (E0), e1_context_retrieval (E1, no LLM), e1_context_qa (E1 + QA, Colab),
                  e1_context_llm (E1 + QA + LLM-built graph, Colab), e2_ablation (E2), e3_noise (E3);
                  cache/ (git-ignored)
docs/design.md    design, results, findings
```

## Setup

Uses the repo's `.venv` and `data/` (MuSiQue validation from `download_data.py` at the repo root).

## Run

Without an LLM (CPU, ~30 s each):

```bash
cd part2_ancestor_retrieval
../.venv/bin/python scripts/e0_diagnostics.py                     # E0 dependency gap (all of MuSiQue)
../.venv/bin/python scripts/e1_context.py --tag retrieval         # E1 retrieval only
../.venv/bin/python scripts/e2_ablation.py                        # E2
../.venv/bin/python scripts/e3_noise.py                           # E3
```

With an LLM (`CONPATH_BASE_URL`, `CONPATH_MODEL`, `OPENAI_API_KEY`; the `NODEREP_*` names from part 1 also work),
or on Colab with [notebooks/for_colab.ipynb](notebooks/for_colab.ipynb):

```bash
../.venv/bin/python scripts/e1_context.py --qa --tag qa                  # + QA at B=512
../.venv/bin/python scripts/e1_context.py --qa --llm-graph --tag llm     # + LLM-built graph
```

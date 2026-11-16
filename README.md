# Node Representation for Agent Memory

CS546 project, point 1 (**topical node representations**): what granularity should a memory
node have (session / round / turn / fixed-size / sentence / LLM topical span), measured at
matched token budgets with retrieval held fixed.

Design, preliminary results and plan: [docs/node_representation_design.md](docs/node_representation_design.md).

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install datasets huggingface_hub rank_bm25 sentence-transformers tiktoken numpy openai
.venv/bin/python scripts/download_data.py   # MuSiQue validation + LongMemEval-S -> data/
```

## Experiments

```bash
.venv/bin/python scripts/n0_density.py --n 100                     # N0 evidence density -> results/n0_density.json
.venv/bin/python scripts/n1_granularity.py --n-lme 20 --groups 50  # N1 granularity x budget -> results/n1_granularity.json
```

LLM-based granularities (G4–G6) will use an OpenAI-compatible endpoint:
`NODEREP_BASE_URL`, `NODEREP_MODEL`, `OPENAI_API_KEY`.

## Layout

```
noderep/
  data.py      Turn/History, LongMemEval loader, MuSiQue-mix builder (m topics per round)
  segment.py   segmenters: session, round, turn, fixed128, sentence, oracle
  metrics.py   span-level evidence recall / all-hit / context precision
  retrieve.py  dense (bge-small) and BM25 scoring, token-budget selection
  llm.py       cached OpenAI-compatible client (for G4–G6)
scripts/       download_data.py, n0_density.py, n1_granularity.py
data/          longmemeval/, musique/validation.jsonl
results/       n0_density.json, n1_granularity.json, n1_run.log
archive/       everything not about node representation (ConPath / point 2, E0–E3, MemoryArena)
```

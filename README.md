# Exploring Self-Improving Agentic Systems with DAG Memory

CS546 (Advanced NLP) project, UIUC. Agent memory is kept as a DAG of interaction records with edges from
supporting to dependent records, and each query gets a budgeted view of it. With the LLM held fixed, the project
studies four memory operations ([proposal](docs/proposal/proposal.pdf)). Parts 1 and 2 each have their own folder with
code, Colab notebook, results and design doc; Parts 3 and 4 share one folder.

| Part | Question | Status | Folder |
|---|---|---|---|
| 1. Node representation | What should a memory node be: whole round, chunk, sentence, or topical span with a role? | Done | [part1_node_representation/](part1_node_representation/README.md) |
| 2. Ancestor retrieval | Can walking prerequisite edges recover evidence that flat retrieval misses? | Done | [part2_ancestor_retrieval/](part2_ancestor_retrieval/README.md) |
| 3. Multi-agent context exchange | What should a coordinator give each worker, and how are results merged back? | Done | [part3_4_exchange_consolidation/](part3_4_exchange_consolidation/README.md) |
| 4. Error consolidation | Does compacting resolved errors into lessons reduce repeated mistakes? | Done | [part3_4_exchange_consolidation/](part3_4_exchange_consolidation/README.md) |

## Layout

```
part1_node_representation/       code, scripts, Colab notebooks, results, docs/design.md, README
part2_ancestor_retrieval/         same structure
part3_4_exchange_consolidation/   Parts 3 and 4 (shared code base): prototypes/, recorded data, run.py, README
download_data.py                  downloads the shared datasets into data/
data/                             datasets shared by all parts (git-ignored)
figures/                          figures used in the final report
docs/proposal/                    proposal, proposal feedback, proposal slides (PDF)
archive/                          earlier ConPath code (now in part2_ancestor_retrieval/) and MemoryArena data
```

## Setup (shared by all parts)

```bash
python3 -m venv .venv && .venv/bin/pip install datasets huggingface_hub rank_bm25 sentence-transformers tiktoken numpy openai
.venv/bin/python download_data.py   # MuSiQue (validation) + LongMemEval-S (cleaned) -> data/
```

Each part's README says how to run it. The LLM experiments of Parts 1 and 2 run on a free Colab T4 with the
part's `notebooks/for_colab.ipynb` (Qwen2.5-7B-Instruct-AWQ served with vLLM). Parts 3 and 4 reproduce their
reported results from recorded model decisions with `python3 run.py` in `part3_4_exchange_consolidation/`
(standard library only); fresh runs use GPT or a local Qwen3-8B server.

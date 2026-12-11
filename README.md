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

## Key results

Each part's README or design doc has the full tables; Parts 3 and 4 are reproduced by `run.py`.

- **Node representation.** Whole-round nodes waste the budget once rounds mix topics: on MuSiQue-mix at 512
  tokens their evidence recall falls from .60 to .19 as the number of questions per round grows from 1 to 4. LLM
  topical spans give the best or near-best QA F1 on multi-hop documents (.31–.36), while sentence nodes answer best
  on LongMemEval-S conversations (judge accuracy .60 vs. .35 for whole rounds).
- **Ancestor retrieval.** Following dependency edges recovers evidence that flat retrieval misses: at 512 tokens,
  full-chain coverage on MuSiQue rises from .22 (flat dense) to .28–.31 with a title-mention graph and .39–.48
  with the gold graph. On the gold graph, the full ancestry (952 tokens) reaches F1 .50, above the full 2.4k-token
  history (.39). Edge quality, not the traversal algorithm, is the bottleneck.
- **Context exchange.** On the order follow-up task (GPT worker), answers correct out of 3 are 0 without returned
  worker results, 1 with the final result only, and 2 with all worker records, whether passed flat or as a DAG
  subgraph, at both 1,024 and 2,048 tokens.
- **Error consolidation.** On the parcel checkpoints, pruning a resolved error alone hurts (GPT 8/8 → 6/8,
  Qwen3-8B 3/8 → 2/8), while pruning with a verified lesson node keeps or improves success with fewer actions
  (GPT 8/8 in 17 actions, Qwen3-8B 7/8 in 16 actions vs. 25 for the full history).

## Layout

```
part1_node_representation/       code, scripts, Colab notebooks, results, docs/design.md, README
part2_ancestor_retrieval/         same structure
part3_4_exchange_consolidation/   Parts 3 and 4 (shared code base): prototypes/, recorded data, run.py, README
download_data.py                  downloads the shared datasets into data/
data/                             datasets shared by all parts (git-ignored)
figures/                          figures used in the final report and the script that draws the appendix plots
requirements.txt                  Python dependencies for Parts 1 and 2
docs/proposal/                    proposal, proposal feedback, proposal slides (PDF)
archive/                          earlier version of the Part 2 code and results, kept for reference
```

## Setup (shared by all parts)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python download_data.py   # MuSiQue (validation) + LongMemEval-S (cleaned) -> data/
```

Each part's README says how to run it. The LLM experiments of Parts 1 and 2 run on a free Colab T4 with the
part's `notebooks/for_colab.ipynb` (Qwen2.5-7B-Instruct-AWQ served with vLLM). Parts 3 and 4 reproduce their
reported results from recorded model decisions with `python3 run.py` in `part3_4_exchange_consolidation/`
(standard library only); fresh runs use GPT or a local Qwen3-8B server.

## Team

Melissa Shi (Parts 1 and 2), Tianyi Wang (Parts 3 and 4), Jiarui Liu and Jeff Zou (discussion and experimental
design).

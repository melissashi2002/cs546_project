# Exploring Self-Improving Agentic Systems with DAG Memory

CS546 (Advanced NLP) project, UIUC. Agent memory is kept as a DAG of interaction records with edges from
supporting to dependent records, and each query gets a budgeted view of it. With the LLM held fixed, the project
studies four memory operations ([proposal](docs/proposal/proposal.pdf)). Each part has its own folder with its
code, Colab notebook, results and design doc.

| Part | Question | Status | Folder |
|---|---|---|---|
| 1. Node representation | What should a memory node be: whole round, chunk, sentence, or topical span with a role? | Done | [part1_node_representation/](part1_node_representation/README.md) |
| 2. Ancestor retrieval | Can walking prerequisite edges recover evidence that flat retrieval misses? | Done | [part2_ancestor_retrieval/](part2_ancestor_retrieval/README.md) |
| 3. Multi-agent context exchange | What should a coordinator give each worker, and how are results merged back? | Not started | [part3_multi_agent/](part3_multi_agent/) |
| 4. Error consolidation | Does compacting resolved errors into lessons reduce repeated mistakes? | Not started | [part4_error_consolidation/](part4_error_consolidation/) |

## Layout

```
part1_node_representation/   code, scripts, Colab notebooks, results, docs/design.md, README
part2_ancestor_retrieval/    same structure
part3_multi_agent/           empty
part4_error_consolidation/   empty
download_data.py             downloads the shared datasets into data/
data/                        datasets shared by all parts (git-ignored)
docs/proposal/               proposal, proposal feedback, proposal slides (PDF)
archive/                     earlier ConPath code (now in part2_ancestor_retrieval/) and MemoryArena data
```

## Setup (shared by all parts)

```bash
python3 -m venv .venv && .venv/bin/pip install datasets huggingface_hub rank_bm25 sentence-transformers tiktoken numpy openai
.venv/bin/python download_data.py   # MuSiQue (validation) + LongMemEval-S (cleaned) -> data/
```

Each part's README says how to run it; the LLM experiments run on a free Colab T4 with the part's
`notebooks/for_colab.ipynb` (Qwen2.5-7B-Instruct-AWQ served with vLLM).

## TODO

**Part 1: node representation (wrap-up)**
- [ ] Replace `part1_node_representation/results/n1_granularity_mix_llm.{json,log}` with the rerun from Drive (the
      committed files predate the TextTiling depth fix; the design doc already has the correct numbers)
- [ ] Add a cross-dataset summary and a limitations list to the design doc (§6.9)
- [x] N3 at full scale (50 questions; design doc §6.7)
- [ ] Optional: LLM segmentation on LongMemEval-S (`--n-lme 10`; ~10k LLM calls for 40 questions)
- [ ] Optional: N2 constraint pinning (`llm_role+pin`), which only runs together with LLM segmentation on LongMemEval

**Part 2: ancestor retrieval**
- [x] Bring ConPath back from `archive/` (English docs, shared `data/`)
- [x] Add the proposal's traversal baselines: bounded traversal and full ancestry
- [x] Colab run: QA for flat vs. graph retrieval and the LLM-built graph (results in `part2_ancestor_retrieval/docs/design.md` §5)
- [ ] Optional: answer-aware edge construction (the LLM graph finds no more gold edges than title mentions)
- [ ] GNN scoring: future work unless there is time to build training data

**Baselines (proposal)**
- [ ] Sliding window (easy to add to `part1_node_representation/noderep/retrieve.py`)
- [ ] Rolling summary (needs an LLM)
- [ ] G-Memory, Reflexion: full reimplementation; otherwise compare in related work only

**Final deliverables**
- [ ] Final presentation (5 min): fill the `TBD` placeholders on the results slides
- [ ] Final report: explain changes from the proposal (MuSiQue instead of HotpotQA; what was not run)

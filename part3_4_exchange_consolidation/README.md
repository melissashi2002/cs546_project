# Parts 3 and 4: Multi-Agent Context Exchange and Error Consolidation

Part 3 asks what a coordinator should hand each worker and how worker results are merged back into the shared
memory DAG. Part 4 asks whether compacting resolved errors into lesson nodes reduces repeated mistakes. The two
parts share one code base (`prototypes/`), so they live in one folder.

| Part | Experiments | Main files |
| --- | --- | --- |
| 3. Context exchange | Order follow-ups, LongDS memory replay, CoMemBench four-worker workflow | `reuse.py`, `reuse_scores.py`, `reuse_checkpoints.py`, `handoff.py`, `worker_artifacts.py`, `comem_*.py`, `longds.py`, `longds_inputs.py`, `longds_replay.py` |
| 4. Error consolidation | Parcel checkpoints, LongDS repair | `correction.py`, `longds_repair_*.py`, `repair_live_*.py`, `longds_capture.py`, `longds_study.py`, `qwen_sandbox/`, `qwen_docker.py`, `qwen_bubblewrap.py` |
| Shared | Memory DAG, path selection, model clients, runner | `dag.py`, `subgraph.py`, `files.py`, `parallel.py`, `gpt.py`, `qwen_client.py`, `qwen_batch.py`, `serve_qwen.sh`, `run.py`, `test_report.py` |

Data: `data/orders.json`, `order_responses.json` and `rankings_worker_log.json` belong to Part 3;
`data/parcel_*.json` and `rankings_events.json` belong to Part 4.

## Reproduce the reported results

Run the commands below from this folder. Python 3.10+ is sufficient to reproduce the reported results. No API key, GPU, network access, or package installation is needed for the first command.

```bash
python3 run.py
```

## What the command reproduces

| Report result | Input and computation |
| --- | --- |
| §4.3, order follow-ups | Rebuild the memory DAG from the 18-turn fixture, attach the recorded turn-12 worker subgraph, and select memory for turns 14, 16 and 18. Check each serialized handoff against the original run, then parse and exact-score the recorded GPT answer. |
| §4.4, Table 5 and cohort counts | Rebuild full history, shortened history, and shortened history plus a verified lesson. Replay each model's actions in the original parcel simulator. Verify the retrieved record IDs at every trial, count successful dispatches, and sum the scored actions. Each condition uses the same eight checkpoints. |
| §4.4, LongDS diagnostics | Count failed Python calls from recorded exit codes on four university-ranking turns. The verified-repair count comes from the original run's eligibility review. No eligible repair was found, so there is no downstream repair score. |

The four order conditions give **0/3, 1/3, 2/3, 2/3** at both 1,024 and 2,048 estimated tokens. In Table 5 order, GPT gives **8/8, 6/8, 8/8** in **19, 20, 17** actions. Qwen gives **3/8, 2/8, 7/8** in **25, 26, 16** actions. LongDS gives **0/5**, **2/8**, and **17/19** failed Python calls for GPT, Qwen, and Qwen with the higher decision limit.

To run one result or export the detailed per-trial output:

```bash
python3 run.py --task orders
python3 run.py --task parcels --model qwen
python3 run.py --output output/report.json
python3 -m unittest discover -q
```

## Fresh model runs for the controlled tasks

Install the optional client dependencies with `python3 -m pip install -r requirements-live.txt`. For GPT, set `OPENAI_API_KEY` in the environment. For Qwen, use a local vLLM server advertising `Qwen/Qwen3-8B`. The included `bash prototypes/serve_qwen.sh` launches the original GPU configuration if vLLM and the pinned model weights are installed. Use `QWEN_MODEL_PATH` to specify the weights directory and `VLLM_BIN` to specify the executable if needed.

```bash
python3 run.py --live --task orders --model gpt --output output/fresh-orders.json
python3 run.py --live --task parcels --model gpt --output output/fresh-parcels-gpt.json
python3 run.py --live --task parcels --model qwen --base-url http://127.0.0.1:8000/v1 --output output/fresh-parcels-qwen.json
```

These commands make fresh inference requests. GPT uses the recorded snapshot `gpt-5.4-mini-2026-03-17`. Qwen uses its original sampling settings with thinking disabled. Independent jobs can run concurrently with `--concurrency N`. Model outputs can differ from the archived runs. Part 3's reported order result uses GPT only.

## Other experiments described in the report

The following runners retain the experimental code for LongDS and CoMemBench. Their fresh runs are separate from the synthetic results above. Public benchmark downloads are optional. Run the benchmark commands on Linux for the file-lock and sandbox support used by the original runners.

**Part 3, LongDS memory replay.** The included example uses an actual source/target pair from the study. Turn 9 supplies the worker findings for turn 11. The input loader fetches the pinned public questions and labels. The bundled worker log supplies prior published answers and the recorded source observation. Only evaluator code sees the target reference.

```bash
python3 -m prototypes.longds --task education/world_university_rankings/task3 --output prototypes/.cache/rankings3.json
python3 longds_replay.py prototypes/.cache/rankings3.json --output output/rankings-delivery.json
```

The second command checks all eight handoffs with the key-free excerpt worker and produces no answer score. Add `--model gpt` or `--model qwen` to generate findings, answer and grade using the selected model. To use a different observed trajectory, prepare it with `prototypes.longds --rollout` and optionally `--work-log`, then select `--pair SOURCE TARGET`.

**Part 3, four-worker CoMemBench workflow.** Python scopes the evidence available to each worker, validates returned subgraphs and attaches them to the supplied paths. The runner compares the four memory policies on the same frozen returns. The public reference is fetched separately for grading. The grade is a matched upstream reference score, not an official private benchmark score.

```bash
python3 -m prototypes.comem_inputs --fetch
python3 -m prototypes.comem_grade --fetch-reference
python3 -m prototypes.comem_handoff_pilot --prepare
python3 -m prototypes.comem_handoff_pilot --run --model gpt --concurrency 4
python3 -m prototypes.comem_handoff_pilot --run --model qwen --port 8000 --concurrency 4
```

**Part 4, LongDS error consolidation.** Prepare the rankings task JSON with the Part 3 command, then download its verified CSVs. Preparation builds plans without inference. For collection, remove `--prepare-only` and use an interactive terminal for the original prefix-by-prefix repair review. Only a verified repair can lead to a matched continuation. Collection uses a network-disabled Python tool. The default Linux Bubblewrap backend requires working user namespaces, Bubblewrap, and an analysis Python with NumPy and pandas and their dependencies. The alternative backend is Docker (`docker build -t conpath-longds-python:1 prototypes/qwen_sandbox`, then pass `--sandbox docker` consistently).

```bash
python3 -m prototypes.longds_inputs --tasks rankings3
python3 -m prototypes.longds_repair_live run --model gpt --tasks rankings3 --through 4 --directory output/repair-gpt --prepare-only
python3 -m prototypes.longds_repair_live run --model qwen --tasks rankings3 --through 4 --directory output/repair-qwen --prepare-only
python3 -m prototypes.longds_repair_budget --decisions-per-turn 40 --model qwen --tasks rankings3 --through 4 --directory output/repair-qwen-40 --prepare-only
```

After collection, use `python3 -m prototypes.longds_repair_live grade RUN_DIRECTORY` and `python3 -m prototypes.longds_repair_live report RUN_DIRECTORY` to review eligible branches and summarize results.

## Files and provenance

- `prototypes/dag.py` and `subgraph.py` implement the memory graphs and path selection used here. `worker_artifacts.py`, `reuse.py`, and `reuse_scores.py` handle worker returns, the four policies, and follow-up grading. `correction.py` implements parcel transitions, verification, graph shortening, lesson construction, and the held-out trials.
- `data/orders.json` is the original synthetic fixture. The other data files are compact extracts from the runs named in their metadata. For the order task, valid parsed answers and source IDs are reserialized as JSON. Malformed responses are preserved verbatim so the original parser can score them. Parcel extracts contain action sequences and retrieval checksums. Success labels and aggregate scores are computed at runtime.
- `data/rankings_events.json` contains event IDs, exit codes, whether output was printed, and the recorded eligibility decisions. The separate `rankings_worker_log.json` comes from the Part 3 context-exchange run.
- `test_report.py` checks the published cells. The benchmark tests exercise the handoff and repair protocols with stand-in workers. Tests requiring optional datasets, clients, or an enabled sandbox can skip when unavailable.

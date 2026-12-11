"""Prepare the pinned public inputs for the one-workflow CoMemBench pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

from prototypes.files import write_json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".cache/comem-one-v1"
OUTPUT = ROOT / "runs/comem-one-v1"
REPO = "anonymous-submission-333/anonymous-submission"
REV = "d1cef0fb70ada0ddf9b80d23aa30ed86ee56e016"
# First offline retrieval family in release order, selected before inspecting outcomes.
FAMILY = "v15_family_0401_a4af7c9bb0e7"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(name):
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/{name}.jsonl"
    with urllib.request.urlopen(url, timeout=60) as response:
        for line in response:
            yield json.loads(line)


def prepare(directory=DATA):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    family = next(row for row in _rows("workflow_families")
                  if row["domain"] == "offline_information_retrieval")
    if family["family_id"] != FAMILY:
        raise ValueError("Pinned release did not return the registered family")
    refs = {n["local_context_ref"] for n in family["nodes"]}

    def contexts():
        found = []
        for row in _rows("node_contexts"):
            if row["family_id"] == FAMILY and row["context_ref"] in refs:
                found.append(row)
                if len(found) == len(refs):
                    break
        return found

    def corpus():
        return next(row for row in _rows("retrieval_corpora") if row["family_id"] == FAMILY)

    with ThreadPoolExecutor(2) as pool:
        c, d = pool.submit(contexts), pool.submit(corpus)
        rows = [family, c.result(), d.result()]
    checked = validate(*rows)
    for name, row in zip(("family", "contexts", "corpus"), rows):
        write_json(directory / (name + ".json"), row)
    return checked


def validate(family, contexts, corpus):
    if (family["family_id"] != FAMILY or corpus["family_id"] != FAMILY
            or family["domain"] != "offline_information_retrieval"
            or family["source_refs"] != [corpus["source_ref"]]
            or family["execution"]["revision_limit"] != 0):
        raise ValueError("Unexpected family, corpus, source or revision policy")
    nodes = family["nodes"]
    roles = [n["agent_role"] for n in nodes]
    if roles != ["evidence_agent"] * 4 + ["entity_resolution_agent", "answer_agent",
                                          "provenance_auditor", "result_synthesizer", "workflow_verifier"]:
        raise ValueError("Unexpected registered workflow roles")
    scopes = {x["context_ref"]: x for x in contexts}
    if len(contexts) != len(scopes) or set(scopes) != {n["local_context_ref"] for n in nodes}:
        raise ValueError("Context references do not match this workflow")
    local = []
    for n in nodes:
        row = scopes[n["local_context_ref"]]
        if (row["family_id"] != FAMILY or row["node_id"] != n["node_id"]
                or row["local_context"]["source_ref"] != corpus["source_ref"]):
            raise ValueError("Foreign local scope")
        local.append(row["local_context"])
    questions = {x["question"] for x in local}
    if len(questions) != 1 or not local[0]["question"] or local[0]["question"] not in family["global_goal"]:
        raise ValueError("The released nodes and global goal must address the same question")
    docs = {d["docid"]: d["text"] for d in corpus["documents"]}
    if len(docs) != len(corpus["documents"]) or not all(isinstance(t,str) and t for t in docs.values()):
        raise ValueError("Invalid frozen corpus")
    docids = []
    for i, scope in enumerate(local[:4], 1):
        if (scope["partition_id"] != f"P{i:02d}"
                or scope["corpus_capability"] != {"access":"read_fixed_candidate_partition",
                                                   "corpus_ref":corpus["corpus_ref"]}
                or not scope["candidate_docids"]):
            raise ValueError("Unexpected evidence-agent access")
        docids.extend(scope["candidate_docids"])
    if len(set(docids)) != len(docids) or set(docids) != set(docs):
        raise ValueError("Partition allowlists must tile the public family corpus")
    if any(s.get("candidate_docids") or s.get("corpus_capability") for s in local[4:]):
        raise ValueError("Unexpected downstream corpus capability")
    lookup = {n["node_id"]:i+1 for i,n in enumerate(nodes)}
    actual = {(lookup[e["from"]], lookup[e["to"]], e["artifact_semantic"], e["handoff_required"])
              for e in family["task_edges"]}
    expected = {(i,j,"source_evidence",True) for i in range(1,5) for j in (5,7)} | {
        (5,6,"resolved_candidate",True), (5,7,"resolved_candidate",True),
        (6,8,"answer_candidate",True), (7,8,"provenance_receipt",True),
        (8,9,"retrieval_result_bundle",False)}
    if actual != expected or len(actual) != len(family["task_edges"]):
        raise ValueError("Edges differ from the registered clean workflow")
    return {"family":family, "local":local, "docs":docs, "question":local[0]["question"],
            "input_sha256":digest([family, sorted(contexts,key=lambda x:x["context_ref"]), corpus])}


def load(directory=DATA):
    return validate(*(read(directory / (n + ".json")) for n in ("family","contexts","corpus")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="Stream the original public release")
    args = ap.parse_args()
    case = prepare() if args.fetch else load()
    print("Verified", FAMILY, "with", len(case["docs"]), "documents. Input SHA-256", case["input_sha256"])

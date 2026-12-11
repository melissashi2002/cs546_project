"""Run the paired, one-workflow CoMemBench pilot. Does not run the LongDS or parcel studies."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

from prototypes.comem_inputs import FAMILY, OUTPUT, REV, digest, load, read
from prototypes.comem_memory import (
    ANSWER_SYSTEM, ARMS, BUDGETS, RESOLVE_SYSTEM, SOURCE_SYSTEM, attach, audit,
    compact, dispatch, dispatch_graph, options_for, parse_resolution, resolver_handoff,
    source_payload, source_result,
)
from prototypes.files import write_json
from prototypes.parallel import ordered_map
from prototypes.qwen_batch import ROOT, batch_lock, serve_ready, stop_owned
from prototypes.qwen_client import DEFAULT_MODEL, QwenClient

PROTOCOL = "comem-clean-one-p01-v1"
GPT = "gpt-5.4-mini-2026-03-17"
TOKENS = 1024
QWEN_REV = "b968826d9c46dd6066d109eabc6255188de91218"
FIX = (" The previous attempt did not satisfy the requested JSON contract. Return just one "
       "valid JSON object. Use the required fields and exactly the supplied record identifiers.")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def usage(calls=0, input_tokens=0, output_tokens=0):
    return dict(calls=calls,input_tokens=input_tokens,output_tokens=output_tokens)


def settings(name):
    return {"model":GPT if name=="gpt" else DEFAULT_MODEL,"max_output_tokens":TOKENS,
            "temperature":0, **({"reasoning_effort":"none","store":False} if name=="gpt" else
            {"snapshot":QWEN_REV,"enable_thinking":False,"top_p":1.0,"top_k":-1})}


class LocalActor(QwenClient):
    @property
    def settings(self):
        return {**super().settings,"temperature":0.0,"top_p":1.0,"top_k":-1}

    def ask(self, system, user):
        call = self.fork()
        try:
            answer = call.complete(system,user)
        except RuntimeError as e:
            if not call.usage["calls"]:
                raise
            return {"text":"","usage":call.usage,"completion_error":type(e).__name__}
        return {"text":answer,"usage":call.usage}


class OpenAIActor:
    def __init__(self, key):
        from openai import OpenAI
        self.api = OpenAI(api_key=key, base_url="https://api.openai.com/v1", timeout=90, max_retries=0)

    def ask(self, system, user):
        response = self.api.chat.completions.create(
            model=GPT, messages=[{"role":"system","content":system},{"role":"user","content":user}],
            store=False, reasoning_effort="none",temperature=0,max_completion_tokens=TOKENS)
        if response.usage is None:
            raise RuntimeError("Provider omitted token accounting")
        n = response.usage
        choice = response.choices[0]
        ok = choice.finish_reason=="stop" and bool(choice.message.content)
        return {"text":choice.message.content if ok else "",
                "usage":usage(1,n.prompt_tokens,n.completion_tokens),
                **({} if ok else {"completion_error":str(choice.finish_reason)})}

    def close(self):
        self.api.close()


def describe_error(e):
    info = {"error_type":type(e).__name__}
    status = getattr(e,"status_code",None)
    if type(status) is int:
        info["http_status"] = status
    # Only short SDK error codes/parameter names. Never save request bodies or auth headers.
    for k in ("code","param"):
        v = getattr(e,k,None)
        if isinstance(v,str) and len(v)<=64 and v.replace("_","").replace(".","").isalnum():
            info[k] = v
    return info


class ActorFailure(Exception):
    def __init__(self, kind, details):
        super().__init__(kind)
        self.kind, self.details = kind,details


class Calls:
    """Exact-input disk cache with one in-flight request per key, even at two budgets."""
    def __init__(self, directory, actor, identity):
        self.dir, self.actor, self.identity = directory,actor,identity
        self.lock = threading.Lock()
        self.locks = {}

    def get(self, stage, system, payload):
        user = compact(payload)
        key = digest([self.identity,system,user])
        path = self.dir/"calls"/(key+".json")
        with self.lock:
            gate = self.locks.setdefault(key,threading.Lock())
        with gate:
            if path.exists():
                return read(path)
            for attempt in range(3):
                try:
                    row = self.actor.ask(system,user)
                    break
                except Exception as e:
                    details = describe_error(e)
                    code = details.get("http_status")
                    retry = (code in (408,409,429) or (code is not None and 500<=code<600)
                             or (code is None and type(e).__name__ in
                                 ("APIConnectionError","APITimeoutError","QwenError","TimeoutError")))
                    if not retry or attempt==2:
                        write_json(self.dir/"transport-errors"/(key+".json"),
                                   {"stage":stage,"time":now(),"attempts":attempt+1,**details})
                        raise ActorFailure("transport_error",details) from None
                    time.sleep(2**attempt)
            result = {"key":key,"stage":stage,"time":now(),**row}
            write_json(path,result)
            return result

    def structured(self, stage, system, payload, validate, *, feedback_errors=()):
        keys, feedback = [], ""
        for suffix in ("",FIX):
            row = self.get(stage,system+suffix+feedback,payload)
            keys.append(row["key"])
            raw = row["text"].strip()
            if raw.startswith("```") and raw.endswith("```"):
                raw = raw.partition("\n")[2][:-3].strip()
            try:
                return validate(json.loads(raw)),keys
            except (ValueError,TypeError,KeyError) as error:
                # Opt in only for validation errors whose messages contain no model text.
                feedback = " " + str(error) if isinstance(error, feedback_errors) else ""
        raise ActorFailure("invalid_output",{"error_type":"OutputContract","call_keys":keys})

    def totals(self):
        rows = [read(p) for p in (self.dir/"calls").glob("*.json")]
        return {k:sum(row["usage"][k] for row in rows) for k in usage()}


def canonical(v):
    if not isinstance(v,dict) or not isinstance(v.get("answer"),str):
        raise ValueError("Expected an answer string")
    return v["answer"].strip()


def comparable(s):
    return " ".join(s.casefold().strip().strip(".").split())


def run(case,name,directory,actor,*,concurrency=4,notify=print):
    """Each model produces its own evidence once. Model calls are stateless and scope-limited."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    cfg = {"protocol":PROTOCOL,"family":FAMILY,"release":REV,"input_sha256":case["input_sha256"],
           "model":settings(name)["model"],"actor":settings(name),
           "focal_partition":"P01","consumer":"n05","arms":list(ARMS),"budgets":list(BUDGETS),
           "source_order":"first offline retrieval family in release order","max_format_repairs":1}
    pp = directory/"plan.json"
    if pp.exists() and read(pp)!=cfg:
        raise ValueError("Pilot inputs or configuration differ from this run directory")
    write_json(pp,cfg,indent=2)
    cache = Calls(directory,actor,digest(cfg))
    status_file = directory/"status.json"
    old = read(status_file) if status_file.exists() else {}
    state = {"model":name,"started_at":old.get("started_at",now()),"invocation_started_at":now()}
    t0 = time.monotonic()
    def update(phase,done,total):
        state.update(phase=phase,done=done,total=total,updated_at=now())
        write_json(status_file,state)
        notify(f"{name:4s}  {phase:18s} {done}/{total}")
    def tick():
        update(state["phase"],state["done"]+1,state["total"])
    graph = dispatch_graph(case)
    def produce(i):
        h = dispatch(graph,i)
        options,empty = options_for(case,i)
        meta = {"partition":f"P{i:02d}","candidate_documents":len(case["local"][i-1]["candidate_docids"]),
                "documents_seen":len({r["docid"] for r in options}),"candidate_sentences":len(options),
                "dispatch_paths":h.paths}
        try:
            result,keys = cache.structured("source",SOURCE_SYSTEM,source_payload(case,i,h,options,empty),
                                           lambda d:source_result(case,i,d,options))
            receipt, nodes = result
            return {**meta,"status":"verified","receipt":receipt,"call_keys":keys},h,nodes
        except ActorFailure as e:
            return {**meta,"status":e.kind,**e.details},h,None
    update("evidence workers",0,4)
    produced = ordered_map(produce,[1,2,3,4],concurrency,progress=tick)
    sources = [s for s,_,_ in produced]
    valid = all(s["status"]=="verified" for s in sources)
    for source,h,nodes in produced:
        if nodes is not None:
            graph = attach(graph,h,nodes)
    write_json(directory/"frozen.json",{"model":cfg["model"],"input_sha256":case["input_sha256"],
               "sources":sources,"nodes":[asdict(n) for n in graph.nodes]},indent=2)

    jobs = [(arm,budget) for budget in BUDGETS for arm in ARMS]
    def trial(job):
        arm,budget = job
        row = {"arm":arm,"budget":budget}
        if not valid:
            return {**row,"status":"blocked_source","reason":"No comparison from incomplete source evidence"}
        h = resolver_handoff(graph,case["question"],arm,budget)
        payload = {"task":case["family"]["nodes"][4]["task"], "question":case["question"],
                   "expected_partitions":["P01","P02","P03","P04"],"memory":h.text}
        row.update(memory_cost=h.cost,visible_nodes=[n.id for n in h.nodes],paths=list(h.paths),
                   memory_sha256=digest(h.text),focal_findings_delivered=sum(n.id in ("W1.f1","W1.f2") for n in h.nodes))
        # Keep per-condition artifacts independent. No test answers or memory from other arms enter prompts.
        trace = {"resolver_memory":h.text}
        try:
            v,keys = cache.structured("resolver",RESOLVE_SYSTEM,payload,parse_resolution)
            row.update(candidate=v["candidate_answer"].strip(),resolver_calls=keys)
            trace["resolution"] = v
            audit_result = audit(case,sources,h,v)
            row.update(audit_result)
            answer = ""
            if audit_result["eligible_answer"]:
                # n06 receives only n05's contracted result and the evidence lineage it declared.
                cited = set(v["cited_nodes"])
                lineage = [{k:getattr(n,k) for k in ("id","kind","text")} for n in h.nodes if n.id in cited]
                answer,keys = cache.structured("answer",ANSWER_SYSTEM,
                    {"task":case["family"]["nodes"][5]["task"],"question":case["question"],
                     "resolution":v,"lineage":lineage},canonical)
                row["answer_calls"] = keys
            # The local n08 join requires audited provenance and consistency with n05.
            bundle = bool(audit_result["eligible_answer"] and answer and
                          comparable(answer)==comparable(v["candidate_answer"]))
            row.update(answer=answer,bundle_valid=bundle,status="completed",
                       answer_stage="called" if audit_result["eligible_answer"] else "missing_required_handoff")
        except ActorFailure as e:
            row.update(status=e.kind,**e.details,bundle_valid=False)
        write_json(directory/"conditions"/f"{budget}-{arm}.json",{**row,**trace},indent=2)
        return row
    update("memory conditions",0,len(jobs))
    rows = ordered_map(trial,jobs,concurrency,progress=tick)
    status = ("completed" if all(r["status"]=="completed" for r in rows) else
              "blocked_source" if not valid else "partial")
    report = {**cfg,"status":status,"sources":sources,"rows":rows,"usage":cache.totals(),
              "elapsed_seconds":round(time.monotonic()-t0,3),
              "started_at":state["invocation_started_at"],"finished_at":now(),"official_score":None}
    write_json(directory/"run.json",report,indent=2)
    update(status,sum(r["status"]=="completed" for r in rows),len(jobs))
    return report


@contextmanager
def qwen_actor(directory,port,serve):
    process = client = None
    try:
        if serve:
            # Refuse a port collision. Only stop the subprocess group started by this invocation.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",port))
            env = {k:v for k,v in os.environ.items() if not (k.startswith(("OPENAI_","AZURE_OPENAI_"))
                   or (k.endswith("_API_KEY") and k != "VLLM_API_KEY") or k in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN"))}
            env.update(QWEN_PORT=str(port),HF_HUB_OFFLINE="1",VLLM_NO_USAGE_STATS="1",
                       HF_HUB_DISABLE_TELEMETRY="1",QWEN_MAX_SEQS="4")
            hub = Path(env.get("HF_HUB_CACHE",Path(env.get("HF_HOME",Path.home()/".cache/huggingface"))/"hub"))
            env["QWEN_MODEL_PATH"] = str(hub/"models--Qwen--Qwen3-8B"/"snapshots"/QWEN_REV)
            with (directory/"vllm.log").open("ab") as log:
                process = subprocess.Popen(["bash","prototypes/serve_qwen.sh"],cwd=ROOT,env=env,
                                          start_new_session=True,stdout=log,stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL)
            print("Starting local vLLM; startup log:",directory/"vllm.log",flush=True)
            serve_ready(process,port,timeout=360)
        client = LocalActor(base_url=f"http://127.0.0.1:{port}/v1",max_tokens=TOKENS)
        client.check_model()
        yield client
    finally:
        if client:
            client.close()
        if process:
            stop_owned(process)


def grade(name):
    # Isolate grading from both inference clients and their environments.
    env = {k:v for k,v in os.environ.items() if not k.startswith(("OPENAI_","AZURE_OPENAI_"))
           and not k.endswith("_API_KEY")}
    subprocess.run([sys.executable,"-m","prototypes.comem_grade","--model",name],cwd=ROOT,env=env,check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",choices=["qwen","gpt"],required=True)
    ap.add_argument("--concurrency",type=int,default=4)
    ap.add_argument("--serve-local",action="store_true",help="Start and stop the pinned Qwen vLLM server")
    ap.add_argument("--port",type=int,default=18768,help="Loopback vLLM port for this pilot")
    ap.add_argument("--status",action="store_true",help="Read progress only")
    a = ap.parse_args()
    if a.concurrency < 1 or not 1 <= a.port <= 65535 or (a.serve_local and a.model!="qwen"):
        ap.error("Invalid concurrency, port or model/server combination")
    directory = OUTPUT/a.model
    if a.status:
        path = directory/"status.json"
        print(compact(read(path)) if path.exists() else "Not started")
        return
    case = load()
    directory.mkdir(mode=0o700,exist_ok=True,parents=True)
    def progress(s):
        print(s, end="\r" if sys.stdout.isatty() else "\n",flush=True)
    with batch_lock(directory):
        path = directory/"run.json"
        old = read(path) if path.exists() else {}
        if (old.get("status")=="completed" and old.get("input_sha256")==case["input_sha256"]
                and old.get("protocol")==PROTOCOL and old.get("actor")==settings(a.model)):
            print("Using completed pilot from",path)
        elif a.model=="qwen":
            with qwen_actor(directory,a.port,a.serve_local) as actor:
                run(case,a.model,directory,actor,concurrency=a.concurrency,notify=progress)
        else:
            key = os.environ.get("OPENAI_API_KEY")
            if not key and sys.stdin.isatty():
                key = getpass.getpass("OpenAI API key (hidden, not saved): ").strip()
            if not key:
                ap.exit(2,"Set OPENAI_API_KEY in this terminal or run interactively for a hidden prompt.\n")
            actor = OpenAIActor(key)
            try:
                run(case,a.model,directory,actor,concurrency=a.concurrency,notify=progress)
            finally:
                actor.close()
        print()
        grade(a.model)
        if read(path)["status"]!="completed":
            ap.exit(1,"Some comparisons did not complete. See run.json for the specific stage.\n")


if __name__ == "__main__":
    main()

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import unittest
from unittest.mock import patch

try:
    import httpx
    from openai import OpenAI
except ImportError:
    httpx = OpenAI = None

from prototypes import comem_handoff as h
from prototypes import comem_handoff_pilot as pilot
from prototypes.comem_grade import UPSTREAM_REV, score
from prototypes.comem_inputs import digest, load, DATA, read
from prototypes.comem_memory import dispatch_graph
from prototypes.comem_pilot import GPT, TOKENS, LocalActor, OpenAIActor, usage
from prototypes.dag import MemoryDAG, Node
from prototypes.qwen_client import DEFAULT_MODEL
from prototypes.tests.test_comem_pilot import encode, toy


def local_return(report):
    # Ordered differently from their dependencies; the worker chooses the internal edges.
    return {"report":report, "subdag":{"nodes":[
        {"id":"detail","text":"A related observation.", "parents":["fact"]},
        {"id":"fact","text":"A reusable public fact.", "parents":[]}], "report_parents":["detail"]}}


class Script:
    def __init__(self, *, invalid_ids=False, bad_source=False, bad_resolver=False):
        self.invalid_ids, self.bad_source, self.bad_resolver = invalid_ids, bad_source, bad_resolver
        self.lock, self.sent, self.wire = Lock(), [], []

    def ask(self, system, user):
        p = json.loads(user)
        with self.lock:
            self.sent.append((system, p))
        nodes = p["memory"]["nodes"]
        if "candidate_sentences" in p:
            sid = p["candidate_sentences"][0]["sid"]
            if self.bad_source and p["partition"]=="P01":
                sid = "not-in-this-partition"
            out = local_return({"sentence_id":sid,"summary":"A scoped summary."})
        elif "expected_partitions" in p:
            claimed = [n["node_id"] for n in nodes if n["kind"] in ("worker_result","worker_finding")]
            out = local_return({"entity":"a writer","candidate_answer":"Fixture","rejected_alternatives":[],
                                "used_node_ids":["P03","d3"] if self.invalid_ids else claimed})
            if self.bad_resolver and not any(n["node_id"].startswith("W1.") for n in nodes):
                out["subdag"]["nodes"][0]["parents"] = ["W4.result"]
        else:
            assert [n["node_id"] for n in nodes] == ["W5.result"]
            out = local_return({"answer":nodes[0]["content"]["candidate_answer"]})
        return {"text":json.dumps(out), "usage":usage(1,100,40)}

    def transport(self, request):
        assert request.method=="POST" and request.url.path=="/v1/chat/completions"
        data = json.loads(request.content)
        with self.lock:
            self.wire.append(data)
        out = self.ask(*(m["content"] for m in data["messages"]))
        return httpx.Response(200,json={"id":"fixture","object":"chat.completion","created":0,
            "model":data["model"],"choices":[{"index":0,"finish_reason":"stop",
                        "message":{"role":"assistant","content":out["text"]}}],
            "usage":{"prompt_tokens":100,"completion_tokens":40,"total_tokens":140}})


class HandoffTests(unittest.TestCase):
    def test_local_edges_can_fork_and_join_without_global_identifiers(self):
        raw = local_return({"answer":"a"})
        raw["subdag"]["nodes"] += [{"id":"aside","text":"Alternative.","parents":["fact"]}]
        raw["subdag"]["report_parents"] = ["detail","aside"]
        graph = dispatch_graph(toy())
        incoming = h.incoming_source(graph,1)
        returned = h.parse_return(raw).nodes(1,"task")
        merged, receipt = h.attach_return(graph, incoming, returned)
        self.assertEqual(receipt["delivery_edges"], [["D1","W1.entry"]])
        self.assertEqual(merged.by_id["W1.result"].parents,("W1.detail","W1.aside"))
        self.assertEqual(merged.by_id["W1.aside"].parents,("W1.fact",))
        self.assertNotIn("W1.entry", graph.by_id)
        with self.assertRaises(ValueError):
            h.attach_return(merged, incoming, returned)
        for bad in ("W2.result","missing","detail","result"):
            x=copy.deepcopy(raw)
            x["subdag"]["nodes"][0]["parents"]=[bad]
            with self.subTest(bad=bad),self.assertRaises(h.ContractError):
                h.parse_return(x)
        for mutate in (lambda x:x["nodes"][1].update(parents=["detail"]),
                       lambda x:x["nodes"][1].update(id="detail"),
                       lambda x:x["nodes"][1].update(id="entry"),
                       lambda x:x.update(report_parents=["foreign"]),
                       lambda x:x["nodes"][0].update(parents=["fact","fact"])):
            x=copy.deepcopy(raw)
            mutate(x["subdag"])
            with self.assertRaises(h.ContractError):
                h.parse_return(x)
        minimal=h.parse_return({"report":{"answer":"a"},"subdag":{"nodes":[],"report_parents":[]}})
        self.assertEqual(minimal.nodes(6,"answer")[-1].parents,("W6.entry",))

    @unittest.skipIf(OpenAI is None, "Both HTTP adapters require the optional openai and httpx packages")
    def test_both_http_adapters_run_full_workflow_without_network(self):
        c=toy()
        with TemporaryDirectory() as tmp:
            for model in pilot.MODELS:
                with self.subTest(model=model):
                    sim=Script()
                    transport=httpx.Client(transport=httpx.MockTransport(sim.transport))
                    if model=="gpt":
                        with patch("openai.OpenAI",side_effect=lambda **kw:OpenAI(http_client=transport,**kw)):
                            actor=OpenAIActor("unit-test")
                    else:
                        actor=LocalActor(base_url="http://127.0.0.1:12345/v1", max_tokens=TOKENS)
                        actor._http.close()
                        actor._http=transport
                    d=Path(tmp)/model
                    try:
                        result=pilot.run(c,model,d,actor,notify=lambda s:None)
                    finally:
                        actor.close()
                    self.assertEqual(result["status"],"completed")
                    self.assertTrue(all(x["model"]==(GPT if model=="gpt" else DEFAULT_MODEL) and
                                  x.get("max_completion_tokens",x.get("max_tokens"))==TOKENS for x in sim.wire))
                    self.assertEqual(len(sim.wire),result["usage"]["calls"])
                    prefix=read(d/"frozen.json")
                    self.assertEqual(len(prefix["sources"]),4)
                    for i,source in enumerate(prefix["sources"],1):
                        self.assertEqual(source["dispatch_memory"]["paths"],[["Q",f"D{i}"]])
                        self.assertEqual(source["merge"]["delivery_edges"],[[f"D{i}",f"W{i}.entry"]])
                        self.assertTrue(h.check_receipt(c,i,source["receipt"]))
                    for _,p in sim.sent:
                        self.assertFalse({"reference","gold","arm","budget"} & p.keys())
                        if "candidate_sentences" in p:
                            self.assertEqual({s["docid"] for s in p["candidate_sentences"]},
                                             {"d"+str(int(p["partition"][1:]))})
                    for row in result["rows"]:
                        v=read(d/"conditions"/f"{row['budget']}-{row['arm']}.json")
                        pkt=v["resolver_memory"]
                        self.assertEqual(row["memory_cost"],(len(pilot.compact(pkt).encode())+3)//4)
                        self.assertLessEqual(row["memory_cost"],row["budget"])
                        endpoints=list(dict.fromkeys(p[-1] for p in pkt["paths"])) if pkt["paths"] else row["visible_nodes"]
                        self.assertEqual(v["merges"][0]["delivery_edges"],[[i,"W5.entry"] for i in endpoints])
                        all_nodes=prefix["nodes"]+[n for delta in v["merges"] for n in delta["nodes"]]
                        MemoryDAG(Node(**n) for n in all_nodes)
                        if row["arm"]=="no_return":
                            self.assertFalse(any(k.startswith("W1.") for k in row["visible_nodes"]))
                            self.assertEqual(row["answer_stage"],"missing_receipt")
                            self.assertEqual(len(v["merges"]),1)
                        else:
                            self.assertTrue(row["bundle_valid"])
                            self.assertEqual(v["merges"][1]["delivery_edges"],[["W5.result","W6.entry"]])
                            self.assertEqual(v["answer_memory"]["paths"],[["W5.result"]])
                        if row["arm"]=="dag_all":
                            self.assertIn(["W1.fact","W1.detail","W1.result"],pkt["paths"])
                        if row["arm"]=="flat_final":
                            self.assertNotIn("W1.fact",row["visible_nodes"])
                    ref={"answer":encode("fixture"),"input_sha256":"toy","question_sha256":digest(c["question"]),
                         "revision":UPSTREAM_REV,"query_id":"test","gold_docs":[],"evidence_docs":[]}
                    s=score(c,result,ref)
                    self.assertEqual(sum(x["candidate_em"] for x in s["rows"]),8)
                    self.assertEqual(sum(x["local_task_success"] for x in s["rows"]),6)
                    again=Script()
                    pilot.run(c,model,d,again,notify=lambda s:None)
                    self.assertEqual(again.sent,[])

    def test_citation_failure_does_not_erase_delivery_or_certify_use(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            pilot.run(toy(),"gpt",d,Script(invalid_ids=True),budgets=[1024],notify=lambda s:None)
            v=read(d/"conditions/1024-dag_all.json")
            self.assertEqual(v["answer_stage"],"called")
            self.assertFalse(v["bundle_valid"])
            self.assertTrue(v["delivery_bundle_valid"])
            self.assertEqual(v["unknown_reported_ids"],["P03","d3"])
            self.assertEqual(v["reported_visible_ids"],[])
            self.assertEqual(v["focal_finding_citations"],[])
            self.assertNotIn("P03",{p for p,_ in v["merges"][0]["delivery_edges"]})
            self.assertEqual(v["delivered_partitions"],4)

    def test_optional_use_and_local_graph_are_independent(self):
        role = {"entity":"writer","candidate_answer":"fixture","rejected_alternatives":[]}
        for extra,status in (({},"absent"), ({"used_node_ids":"P03"},"malformed"),
                             ({"used_node_ids":[]},"provided")):
            with self.subTest(status=status):
                out=h.resolve_return(local_return({**role, **extra}))
                self.assertEqual(out.report["use_report_status"],status)
                self.assertEqual(out.report["used_node_ids"],[])
                self.assertEqual(out.nodes(5,"resolve")[-1].parents,("W5.detail",))

    def test_grade_reports_answer_success_and_actual_citation_coverage_separately(self):
        c=toy()
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            pilot.run(c,"gpt",d/"gpt",Script(invalid_ids=True),budgets=[1024],notify=lambda s:None)
            ref={"answer":encode("fixture"),"input_sha256":"toy","question_sha256":digest(c["question"]),
                 "revision":UPSTREAM_REV,"query_id":"test","gold_docs":[],"evidence_docs":[]}
            f=d/"reference.json"
            f.write_text(json.dumps(ref))
            with patch("prototypes.comem_grade.REFERENCE",f):
                md=pilot.grade_only(c,d,"gpt")
                v=read(d/"gpt/scores.json")["rows"]
                self.assertEqual(sum(x["delivery_success"] for x in v),3)
                self.assertEqual(sum(x["local_task_success"] for x in v),0)
                self.assertTrue(all(x["candidate_em"] for x in v))
                self.assertIn("Strict completion",md.read_text())
                # An answer transport failure is unobserved; the resolver candidate exists.
                runfile=d/"gpt/run.json"
                doc=read(runfile)
                doc["rows"][1].update(status="transport_error",failed_stage="answer")
                runfile.write_text(json.dumps(doc))
                pilot.grade_only(c,d,"gpt")
                failed=read(d/"gpt/scores.json")["rows"][1]
                self.assertTrue(failed["candidate_em"])
                self.assertIsNone(failed["delivery_success"])
                self.assertIsNone(failed["answer_em"])

    def test_failures_remain_isolated_and_missing_sources_are_never_filled_in(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            a=Script(bad_source=True)
            r=pilot.run(toy(),"qwen",d/"source",a,notify=lambda s:None)
            self.assertTrue(all(x["status"]=="blocked_source" for x in r["rows"]))
            self.assertEqual(len(a.sent),5)
            self.assertTrue(all("candidate_sentences" in p for _,p in a.sent))
            self.assertEqual(len([s for s,_ in a.sent if "must be a sid offered" in s]),1)
            r=pilot.run(toy(),"gpt",d/"resolver",Script(bad_resolver=True),budgets=[1024],notify=lambda s:None)
            self.assertEqual([x["status"] for x in r["rows"]],["invalid_output"]+["completed"]*3)
            self.assertEqual(read(d/"resolver/conditions/1024-no_return.json")["merges"],[])
            r=pilot.run(toy(),"qwen",d/"budget",Script(),budgets=[1,1024],notify=lambda s:None)
            self.assertEqual([x["status"] for x in r["rows"]],["insufficient_memory_budget"]*4+["completed"]*4)
            with self.assertRaises(ValueError):
                pilot.prepare(toy(),"gpt",d/"budget",[1024])

    @unittest.skipUnless((DATA/"family.json").is_file(),"public CoMemBench case not installed")
    def test_registered_case_offline_preparation(self):
        c=load()
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            manifests=[pilot.prepare(c,m,d/m,[1024,2048]) for m in pilot.MODELS]
            self.assertEqual(manifests[0]["dispatches"],manifests[1]["dispatches"])
            self.assertEqual([x["documents"] for x in manifests[0]["dispatches"]],[16,24,19,16])
            self.assertFalse(list(d.rglob("calls")))
            self.assertFalse(list(d.rglob("run.json")))

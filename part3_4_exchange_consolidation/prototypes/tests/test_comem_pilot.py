import base64
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest

from prototypes import comem_grade as grader
from prototypes.comem_inputs import DATA, FAMILY, digest, load, read, validate
from prototypes.comem_memory import check_receipt, options_for, sentences
from prototypes.comem_pilot import run, usage


def toy():
    return {"family":{"nodes":[{"task":"Fixture node "+str(i)} for i in range(9)]},
            "input_sha256":"toy","question":"Where was the example written?",
            "docs":{f"d{i}":f"The example was written in country {i}. Another sufficiently long sentence." for i in range(1,5)},
            "local":[{"partition_id":f"P{i:02d}","candidate_docids":[f"d{i}"]} for i in range(1,5)]}


class Actor:
    def __init__(self,bad=False):
        self.bad = bad
        self.sent = []
        self.lock = threading.Lock()

    def ask(self,system,user):
        data = json.loads(user)
        with self.lock:
            self.sent.append(data)
        if "candidate_sentences" in data:
            sid = data["candidate_sentences"][0]["sid"]
            val = {"sid":"foreign" if self.bad and data["partition"]=="P01" else sid,"findings":["fixture note"]}
        elif "memory" in data:
            ids = [f"W{i}.result" for i in range(1,5) if f"[W{i}.result]" in data["memory"]]
            if "[W1.f1]" in data["memory"]:
                ids.append("W1.f1")
            val = {"entity":"writer","candidate_answer":"Fixture","rejected_alternatives":[],
                   "cited_nodes":ids,"missing_partitions":[] if "W1.result" in ids else ["P01"]}
        else:
            val = {"answer":"Fixture"}
        return {"text":json.dumps(val),"usage":usage(1,10,4)}


def encode(txt):
    key = hashlib.sha256(grader.CANARY.encode()).digest()
    return base64.b64encode(bytes(b ^ key[i%32] for i,b in enumerate(txt.encode()))).decode()


class PilotTests(unittest.TestCase):
    def test_unicode_offsets_and_permissions(self):
        text = "  A naïve author wrote this book.\n\n Élan is another word."
        for a,b,s in sentences(text):
            self.assertEqual(text[a:b],s)
        c = toy()
        op,_ = options_for(c,1)
        self.assertEqual({o["docid"] for o in op},{"d1"})
        row = {**op[0],"partition":"P01"}
        self.assertTrue(check_receipt(c,1,row))
        self.assertFalse(check_receipt(c,1,{**row,"docid":"d2"}))
        self.assertFalse(check_receipt(c,1,{**row,"end":row["end"]-1}))

    def test_complete_paired_run_resume_and_offline_grading(self):
        c = toy()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = Actor()
            r = run(c,"qwen",root,a,notify=lambda s:None)
            self.assertEqual(r["status"],"completed")
            self.assertEqual(len(r["rows"]),8)
            self.assertEqual(r["usage"]["calls"],len(a.sent))
            for i in range(1,5):
                p = next(v for v in a.sent if v.get("partition")==f"P{i:02d}")
                self.assertEqual({s["docid"] for s in p["candidate_sentences"]},{f"d{i}"})
                self.assertIn(f"Path: Q -> D{i}",p["memory"])
            graph = {n["id"]:n for n in read(root/"frozen.json")["nodes"]}
            self.assertIn("D1",graph["W1.entry"]["parents"])
            for row in r["rows"]:
                self.assertLessEqual(row["memory_cost"],row["budget"])
                if row["arm"]=="no_return":
                    self.assertFalse(any(k.startswith("W1.") for k in row["visible_nodes"]))
                    self.assertFalse(row["bundle_valid"])
                if row["arm"]=="dag_all":
                    self.assertTrue(row["paths"])
                    self.assertTrue(row["bundle_valid"])
                    self.assertEqual(row["focal_finding_citations"],["W1.f1"])
            for arm in ("no_return","flat_final","flat_all","dag_all"):
                rows = [x for x in r["rows"] if x["arm"]==arm]
                self.assertEqual(rows[0]["resolver_calls"],rows[1]["resolver_calls"])
            ref = {"input_sha256":"toy","revision":grader.UPSTREAM_REV,"question_sha256":digest(grader.question_key(c["question"])),
                   "answer":encode("fixture"),"query_id":"fixture","gold_docs":[],"evidence_docs":[]}
            scores = grader.score(c,r,ref)
            self.assertEqual(sum(s["local_task_success"] for s in scores["rows"]),6)
            self.assertTrue(all("candidate" not in row and "answer" not in row for row in scores["rows"]))
            again = Actor()
            run(c,"qwen",root,again,notify=lambda s:None)
            self.assertFalse(again.sent)

    def test_failed_source_never_runs_downstream(self):
        c = toy()
        with tempfile.TemporaryDirectory() as tmp:
            a = Actor(bad=True)
            r = run(c,"gpt",Path(tmp),a,notify=lambda s:None)
            self.assertEqual(r["status"],"blocked_source")
            self.assertEqual(len(a.sent),5) # 4 independent calls and only one format retry.
            self.assertTrue(all("candidate_sentences" in p for p in a.sent))
            self.assertTrue(all(x["status"]=="blocked_source" for x in r["rows"]))

    @unittest.skipUnless((DATA/"family.json").exists(),"public data not prepared")
    def test_real_scope_and_edge_validation(self):
        c = load()
        self.assertEqual(c["family"]["family_id"],FAMILY)
        self.assertEqual(sum(len(s["candidate_docids"]) for s in c["local"][:4]),75)
        for i in range(1,5):
            ops,empty = options_for(c,i)
            self.assertFalse(empty)
            self.assertEqual({o["docid"] for o in ops},set(c["local"][i-1]["candidate_docids"]))
            self.assertTrue(all(check_receipt(c,i,{**o,"partition":f"P{i:02d}"}) for o in ops))
        f = copy.deepcopy(c["family"])
        f["task_edges"].pop()
        with self.assertRaises(ValueError):
            validate(f,read(DATA/"contexts.json"),read(DATA/"corpus.json"))


if __name__=="__main__":
    unittest.main()

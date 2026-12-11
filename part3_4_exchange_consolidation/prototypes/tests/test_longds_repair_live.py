from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from prototypes import longds_repair_live as live, repair_live_engine as e, repair_live_scores as scores


class Actor:
    def __init__(self):
        self.inputs = []

    def ask(self, system, user):
        self.inputs.append(user)
        p = json.loads(user)
        # Policy deliberately ignores the intervention. Same behavior is expected in each arm.
        h = p["history"]
        t = 3 if "[T3.R]" in h else (2 if "[T2.R]" in h else 1)
        i = e.CALLS-p["decisions_remaining"]
        actions = (["bad", "fix", "verify"] if t == 1 else ["bad", "fix"] if t == 2 else ["read"])
        act = {"action":"python","code":actions[i]} if i < len(actions) else {"action":"final","answer":f"answer {t}"}
        return {"text": json.dumps(act),"usage":{"calls":1,"input_tokens":3,"output_tokens":2}}


class Tool:
    def __init__(self):
        self.inputs = []

    def execute(self, state, code):
        self.inputs.append((state,code))
        v = {"code":code, "stderr":"KeyError" if code == "bad" else "", "exit":int(code == "bad"),
             "stdout":"" if code == "bad" else "rows verified", "clipped":False}
        return v, state if code != "fix" else "saved-data", {"table":[None,"hash"]} if code == "fix" else {}


class Review:
    def repair(self, h, directory):
        assert not any(x["turn"] > 1 for x in h)
        return {"failed":"T1.A1", "corrected":"T1.A2","checked":"T1.A3",
                "sealed_after":h[-1]["id"],"sealed_turn":1,"lesson":"If header is displaced, locate it.",
                "evidence":"checked input rows", "failure_rule":"bad header",
                "recovery_rule":"rows verified","clean_rule":"rewrite of correct header"}

    def classify(self, h, repair, directory):
        assert h[-1]["kind"] == "request"
        return {"group":"analogous" if h[-1]["turn"] == 2 else "clean","evidence":"public input"}

    def recovery(self, h, repair):
        return e.failure(h[-1])


class RepairLiveTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.prompts=[{"turn":i,"context":f"context {i}","question":f"public {i}"} for i in (1,2,3)]

    def run_case(self):
        actor,tool=Actor(),Tool()
        with redirect_stdout(io.StringIO()):
            s=live.task_run(self.root/"study"/"task",self.prompts,["raw.csv"],actor,tool,Review())
        return actor,tool,s

    def test_nine_forks_match_and_resume_without_repeated_model_calls(self):
        actor,tool,s=self.run_case()
        self.assertEqual(s["verified_source_repairs"],1)
        self.assertEqual(s["observed_source_tool_failures"],2)
        self.assertEqual(set(s["cohorts"]),set(e.COHORTS))
        for c in e.COHORTS:
            self.assertTrue(s["cohorts"][c]["eligible"])
            folder=self.root/"study"/"task"/"forks"/c
            cp=e.read(folder/"checkpoint.json")
            self.assertEqual(cp["state"],"saved-data")
            first = {"recurrence":"T2.A1","recovery":"T2.A2","clean":"T3.A1"}[c]
            packets = [e.read(folder/a/"trace"/first/"input.json") for a in live.ARMS]
            histories = [p["fields"]["history"] for p in packets]
            self.assertIn("[T1.A1]", histories[0])
            self.assertNotIn("[T1.A1]", histories[1])
            self.assertNotIn("verified-lesson", histories[1])
            self.assertIn("verified-lesson", histories[2])
            for p in packets:
                self.assertEqual(p["workspace"], cp["state"])
                self.assertEqual(p["fields"]["decisions_remaining"],cp["remaining_decisions"])
                if c == "recovery":
                    self.assertIn("[T2.A1]",p["fields"]["history"])
                if c != "clean":
                    self.assertNotIn("public 3",p["fields"]["history"])
            for a in live.ARMS:
                result = e.read(folder/a/"result.json")
                self.assertEqual(result["endpoint_answer"],"answer 3")
                self.assertTrue(result["target_turn_finished"])
        resumed,b,s2=self.run_case()
        self.assertEqual(s,s2)
        self.assertFalse(resumed.inputs)
        self.assertFalse(b.inputs)
        self.assertTrue(actor.inputs)
        self.assertTrue(tool.inputs)

    def test_nothing_shortened_without_a_verified_repair(self):
        with patch.object(Review,"repair",return_value=None),redirect_stdout(io.StringIO()):
            s=live.task_run(self.root/"empty",self.prompts,[],Actor(),Tool(),Review())
        for cell in s["cohorts"].values():
            self.assertEqual(cell,{"eligible":False,"reason":"no_verified_source_repair","arms":{}})

    def test_evidence_requires_failure_before_fix_and_keeps_mutating_or_clipped_errors(self):
        self.run_case()
        d=self.root/"study"/"task"
        h=e.read(d/"source-trace.json")
        e.validate_repair(h,"T1.A1","T1.A2","T1.A3")
        with self.assertRaises(ValueError):
            e.validate_repair(h,"T2.A1","T1.A2","T1.A3")
        f=next(x for x in h if x["id"]=="T1.A1")
        for changes,clipped in (({"saved.csv":[None,"hash"]},False),({},True)):
            f["changes"],f["value"]["clipped"]=changes,clipped
            with self.assertRaises(ValueError):
                e.validate_repair(h,"T1.A1","T1.A2","T1.A3")

    def test_blind_grading_and_denominators(self):
        actor,_,s=self.run_case()
        base=self.root/"study"
        e.freeze(base/"plan.json",{"model":"fixture","accuracy_rubric":e.RUBRIC,"memory_tokens":"estimate",
                 "tasks":{"task":{"through":3,"final_task_turn":3,"endpoint_reference_sha256":e.digest("REF_SECRET")}}})
        e.freeze(self.root/".cache"/"task.json",{"turns":[dict(p,answer="REF_SECRET") for p in self.prompts]})
        self.assertTrue(all("REF_SECRET" not in x for x in actor.inputs))
        with patch.object(scores,"HERE",self.root):
            packets=scores.collect_reviews(base)
            self.assertEqual(len(packets),9)
            for blind,p in packets:
                self.assertEqual(p["reference"],"REF_SECRET")
                self.assertFalse({"model","arm","history"} & p.keys())
            with redirect_stdout(io.StringIO()), patch.object(scores,"verdict",side_effect=lambda q:"unnecessary" not in q), \
                    patch("builtins.input",return_value="T2.A2"):
                scores.grade(base)
                out=scores.report(base)
        for c in e.COHORTS:
            row=out["cohorts"][c]
            self.assertEqual(row["completed_triplets"],1)
            self.assertEqual(row["paired_endpoint_accuracy"]["shortened_vs_full"]["ties"],1)
            self.assertEqual(row["by_arm"]["full"]["endpoint_accuracy"],{"yes":1,"no":0,"unknown":0})

    def test_context_limit_and_model_failure_are_missing_not_bad_answers(self):
        prefix=[e.request(self.prompts[0])]
        with patch.object(e,"MAX_INPUT_BYTES",1):
            actor=Actor()
            r=e.branch(self.root/"branch",actor,Tool(),["x"],prefix,self.prompts,1)
            self.assertEqual(r["reason"],"context_byte_limit")
            self.assertFalse(actor.inputs)
        with patch.object(Actor,"ask",side_effect=TimeoutError):
            r=e.branch(self.root/"branch",Actor(),Tool(),["x"],prefix,self.prompts,1)
        self.assertEqual(r["reason"],"inference_TimeoutError")
        self.assertFalse(r["endpoint_reached"])
        cached=e.branch(self.root/"branch",Actor(),Tool(),["x"],prefix,self.prompts,1)
        self.assertEqual(cached,r)


@unittest.skipUnless(__import__("os").environ.get("CONPATH_TEST_BWRAP")=="1",
                     "Opt in on a host with working Bubblewrap and compatible pandas/NumPy")
class RepairSandboxTest(unittest.TestCase):
    def test_state_round_trip(self):
        from prototypes.qwen_bubblewrap import Bubblewrap
        with TemporaryDirectory() as d:
            root = Path(d)
            data = root/"data"
            data.mkdir()
            tool = e.PythonTool(Bubblewrap(None,d), data, root/"snapshots")
            first, state, changes = tool.execute(None, "from pathlib import Path\nPath('state').write_text('v1')")
            second, _, diff = tool.execute(state, "from pathlib import Path\nprint(Path('state').read_text())")
            self.assertEqual((first["exit"],second["exit"],second["stdout"].strip()),(0,0,"v1"))
            self.assertIn("state",changes)
            self.assertFalse(diff)

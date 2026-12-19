"""All inputs live in a private temporary tree. No real API or controller calls."""
import fcntl
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock,patch
import sys
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bridge
import policy
import relay
import probe


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT,prefix=".test-a-")
        self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.job="MOCK-A"
        self.raw=b"isolated bytes, never execute"
        self.sha=relay.digest(self.raw)
        self.manifest=dict(phase="A",mode="shadow",epoch="mock",jobs={self.job:self.sha})
        self.r=relay.Shadow(self.base,self.manifest)
        self.task=self.job+".task.md"
        self.done=self.job+".done.json"
        self.receipt=dict(job_id=self.job,status="DONE",exit_code=0,last_json={"fake":1},
                          metrics={},artifacts=[],reason="")
        self.fields={k:"nonempty" for k in relay.EVIDENCE}

    def emit(self,folder,name,obj):
        blob=obj if type(obj) is bytes else relay.canonical(obj)
        p=self.base/folder/name
        tmp=p.with_name(".prep")
        tmp.write_bytes(blob)
        os.replace(tmp,p)
        return self.r.accept(folder,name)

    def claim(self):
        self.assertEqual(self.emit("inbox",self.task,self.raw),"WOULD_NOTIFY_ETH")
        (self.base/"inbox"/self.task).rename(self.base/"in_progress"/self.task)
        self.assertEqual(self.r.accept("in_progress",self.task),"CLAIM_SEEN")

    def event(self,kind,event,**fields):
        s=self.r.s
        n=s["n"]+int(kind=="q")
        r=dict(epoch="mock",job_id=self.job,task_sha256=self.sha,round=n,
               previous_sha256=s["prev"],event=event)
        if kind=="q":
            r.update(question="synthetic discrepancy")
        if kind=="a":
            r.update(self.fields,response="synthetic explanation")
        if kind=="v":
            r.update(method="PASS",site="PASS",method_evidence="units",site_evidence="limits",
                     proposal_sha256=s.get("proposal",self.sha))
        if kind in ("go","pause"):
            r.update(run_id="mock-run",at_safe_point=True)
        if kind=="review":
            r.update(self.fields,receipt_sha256=s["receipt_sha256"],verdict="PASS",next_id=None)
        r.update(fields)
        return self.emit("consult" if kind in ("q","v","a") else "control",
                         f"{self.job}-{kind}{n}.json",r)

    def start(self):
        self.claim()
        self.assertEqual(self.event("v","AGREE"),"RECORD_ALIGNMENT")
        self.assertEqual(self.event("go","GO"),"START_ONCE")

    def archive(self):
        (self.base/"in_progress"/self.task).rename(self.base/"done"/self.task)
        return self.r.accept("done",self.task)

    def test_receipt_before_archive(self):
        self.start()
        self.assertEqual(self.emit("done",self.done,self.receipt),"RESERVE_REVIEW")
        self.assertEqual(self.r.accept("done",self.done),"DUPLICATE")
        self.assertEqual(self.event("review","PASS"),"WAIT")
        self.assertEqual(self.archive(),"FINISH")
        self.assertEqual(self.r.s["reviews"],1)

    def test_archive_before_verdict(self):
        self.start()
        self.emit("done",self.done,self.receipt)
        self.assertEqual(self.archive(),"WAIT")
        self.assertEqual(self.event("review","PASS"),"FINISH")

    def test_three_questions_and_stop(self):
        self.claim()
        for i in range(1,4):
            self.assertEqual(self.event("q","CHALLENGE"),"RESERVE_CONSULT")
            self.assertEqual(self.r.accept("consult",f"{self.job}-q{i}.json"),"DUPLICATE")
            self.assertEqual(self.event("a","CLARIFY"),"RESERVE_REPLY")
            self.assertEqual(self.event("v","DISAGREE"),"HALT" if i==3 else "WAIT_FOR_QUESTION")
        self.assertEqual(self.r.s["n"],3)
        self.assertEqual(self.event("q","CHALLENGE"),"HALT")

    def test_question_before_and_during(self):
        self.claim()
        for i in (1,2):
            if i==2:self.assertEqual(self.event("pause","PAUSE"),"PAUSED")
            self.assertEqual(self.event("q","NEEDS_CONSULT"),"RESERVE_CONSULT")
            self.assertEqual(self.event("a","CONFIRM"),"RESERVE_REPLY")
            self.assertEqual(self.event("v","AGREE"),"RECORD_ALIGNMENT")
            self.assertEqual(self.event("go","GO"),"START_ONCE" if i==1 else "CONTINUE_SAME_RUN")
        self.assertEqual(self.r.s["run"],"mock-run")
        self.assertEqual(sum("START_ONCE" in i for i in self.r.s["attempts"]),1)

    def test_mismatched_run(self):
        self.start()
        self.event("pause","PAUSE")
        self.event("q","CHALLENGE")
        self.event("a","CLARIFY")
        self.event("v","AGREE")
        self.assertEqual(self.event("go","GO",run_id="different"),"HALT")

    def test_restart_duplicate_and_digest(self):
        self.claim()
        self.event("q","CHALLENGE")
        r=relay.Shadow(self.base,self.manifest)
        self.assertEqual(r.s["n"],1)
        self.assertEqual(r.accept("consult",self.job+"-q1.json"),"DUPLICATE")
        self.assertEqual(r.s["attempts"],self.r.s["attempts"])
        self.assertEqual(self.emit("consult",self.job+"-q1.json",{"tamper":True}),"HALT")

    def test_wrong_hash(self):
        self.assertEqual(self.emit("inbox",self.task,b"different bytes"),"HALT")

    def test_wrong_link(self):
        (self.base/"inbox"/self.task).symlink_to(self.base/"state/shadow.json")
        self.assertEqual(self.r.accept("inbox",self.task),"HALT")

    def test_blocked(self):
        self.claim()
        self.assertEqual(self.emit("done",self.done,dict(self.receipt,status="BLOCKED")),"HALT")
        self.assertEqual(self.r.s['reviews'],0)

    def test_not_aligned(self):
        self.claim()
        self.assertEqual(self.event("go","GO"),"HALT")

    def test_missing_method(self):
        self.claim()
        self.assertEqual(self.event("v","AGREE",method="UNKNOWN"),"HALT")

    def test_bad_answer(self):
        self.claim()
        self.event("q","CHALLENGE")
        self.assertEqual(self.event("a","CONFIRM",previous_sha256="bad"),"HALT")

    def test_scope_change(self):
        self.claim()
        self.event("q","CHALLENGE")
        self.assertEqual(self.event("a","REPLAN"),"REPLY_HOLD_AND_NOTIFY")
        self.assertEqual(self.event("go","GO"),"HALT")

    def test_receipt_during_consult(self):
        self.claim()
        self.event("q","CHALLENGE")
        self.assertEqual(self.emit("done",self.done,self.receipt),"HALT")

    def test_unpaused(self):
        self.start()
        self.assertEqual(self.event("q","CHALLENGE"),"HALT")

    def test_stop_and_single_leader(self):
        fd=relay.leader(self.base)
        try:
            with self.assertRaises(BlockingIOError):relay.leader(self.base)
        finally:os.close(fd)
        (self.base/"control/STOP").touch()
        self.assertEqual(self.emit("inbox",self.task,self.raw),"HALT")

    def test_timeout(self):
        self.claim()
        self.r.s["deadline"]=time.time()-1
        self.assertEqual(self.event("q","NEEDS_CONSULT"),"HALT")

    def test_wrong_target(self):
        for name in ("JOB","ETH","../escape"):
            with self.assertRaises(ValueError):
                relay.Shadow(self.base,dict(self.manifest,jobs={name:self.sha}))

    def test_strict_json(self):
        for blob in (b'{"k":1,"k":1}',b'{"k":NaN}',b'{"k":1e999}',b'[]'):
            with self.assertRaises(ValueError):relay.parse(blob)

    def test_schema(self):
        decision=json.loads((ROOT/"decision.schema.json").read_bytes())
        answer=json.loads((ROOT/"answer.schema.json").read_bytes())
        self.assertEqual(policy.answer_schema(decision),answer)
        for z in (decision,answer):Draft202012Validator.check_schema(z)
        d=dict(self.fields,job_id=self.job,receipt_sha256=self.sha,verdict="PASS",next_id=None)
        self.assertTrue(Draft202012Validator(decision).is_valid(d))
        self.assertFalse(Draft202012Validator(answer).is_valid(d))

    def test_bridge_only_once_and_never_job(self):
        meta={"requested_id":bridge.ETH,"identity":{"rootConversationId":bridge.ETH,
              "workspaceUris":["file:///home/autodrive/LZQW"]},"exit_code":0,
              "end_ns":time.monotonic_ns()}
        msg={"op":"probe","nonce":"a"*24,"metadata_end_ns":meta["end_ns"]}
        with patch.object(bridge,"invoke",return_value=({"exit_code":0},b'ok')) as invoke:
            for bad in (dict(op="TASK"),dict(msg,body="other"),dict(msg,nonce="x"),
                        dict(msg,metadata_end_ns=0)):
                self.assertIn("error",bridge.dispatch(self.base,meta,bad))
            self.assertFalse(invoke.called)
            self.assertEqual(bridge.dispatch(self.base,meta,msg)["outcome"],"SUBMITTED")
            self.assertIn("error",bridge.dispatch(self.base,meta,msg))
            invoke.assert_called_once()
            self.assertIn("[COLLAB_V2_PROBE]",invoke.call_args.args[1])

    def test_bridge_timeout_never_retry(self):
        meta={"requested_id":bridge.ETH,"identity":{"rootConversationId":bridge.ETH,
              "workspaceUris":["file:///home/autodrive/LZQW"]},"exit_code":0,
              "end_ns":time.monotonic_ns()}
        msg={"op":"probe","nonce":"b"*24,"metadata_end_ns":meta["end_ns"]}
        with patch.object(bridge,"invoke",return_value=({"exit_code":None},b'')) as invoke:
            self.assertEqual(bridge.dispatch(self.base,meta,msg)["outcome"],"UNKNOWN")
            self.assertIn("error",bridge.dispatch(self.base,meta,msg))
            invoke.assert_called_once()

    def test_bridge_disconnect_and_invalid_target(self):
        a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        with a,b:
            self.assertTrue(bridge.peer_ok(a))
            b.close()
            self.assertEqual(a.recv(32),b'')
        for change in ({"rootConversationId":"other"},{"workspaceUris":[]},
                       {"nestingDepth":1},{"parentConversationId":"x"},{"isRunning":True}):
            d={"rootConversationId":bridge.ETH,"workspaceUris":["file:///home/autodrive/LZQW"]}
            d.update(change)
            self.assertFalse(bridge.eligible({"requested_id":bridge.ETH,"identity":d,"exit_code":0}))

    def test_probe_never_accepts_prompt_as_reply(self):
        result=dict(baseline=12,nonce="demo",tool_use_seen=False)
        row=dict(source="MODEL",status="DONE",type="PLANNER_RESPONSE",content="PROBE_OK",step_index=13)
        probe.observe(row,result,1)
        self.assertNotIn("ack",result)
        probe.observe(dict(row,source="SYSTEM",type="SYSTEM_MESSAGE",
                           content="[COLLAB_V2_PROBE] demo PROBE_OK"),result,2)
        self.assertNotIn("ack",result)
        probe.observe(dict(row,step_index=14),result,3)
        self.assertEqual(result["ack"]["index"],14)

    def test_real_watch_idle_event_stop(self):
        relay.persist(self.base/"manifest.json",self.manifest)
        ended=[]
        thread=threading.Thread(target=lambda:ended.append(relay.serve(self.base)),daemon=True)
        thread.start()
        def wait_until(test):
            deadline=time.monotonic()+2
            while not test() and time.monotonic()<deadline:time.sleep(.005)
            self.assertTrue(test())
        def running():
            try:fd=relay.leader(self.base)
            except BlockingIOError:return True
            os.close(fd)
            return False
        wait_until(running)
        before=self.r.file.stat().st_mtime_ns
        time.sleep(.04)
        self.assertEqual(before,self.r.file.stat().st_mtime_ns)
        tmp=self.base/"inbox/.prep"
        tmp.write_bytes(self.raw)
        tmp.rename(self.base/"inbox"/self.task)
        wait_until(lambda:json.loads(self.r.file.read_bytes())["phase"]=="SUBMITTED")
        (self.base/"control/STOP").touch()
        thread.join(2)
        self.assertEqual(ended,[0])
        self.assertEqual(json.loads(self.r.file.read_bytes())['armed'],False)

if __name__=="__main__":
    unittest.main()

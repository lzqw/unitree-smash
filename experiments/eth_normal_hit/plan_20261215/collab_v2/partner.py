"""Role-scoped, single-job B1 submissions. Never execute a task or call an agent."""
import argparse,os,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_core import *
from events import Watch


def output(x):
    print(json.dumps(x,ensure_ascii=False,sort_keys=True),flush=True)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["status","propose","ask","agree","begin","pause","halt"])
    for k in ("method","site","question","evidence"):p.add_argument("--"+k)
    p.add_argument("--kind",choices=["CHALLENGE","NEEDS_CONSULT"],default="NEEDS_CONSULT")
    a=p.parse_args()
    with Watch([S,V/"control",C]) as w:
        s=load(S/"status.json")
        if a.action=="status":
            output(s)
            return
        guard()
        checkdirs()
        require(s["mode"]=="ACTIVE" and s["job"]==JOB and s["consent"]==CONSENT,"not active")
        r=packet(s)
        n=s["n"]
        if a.action in ("propose","ask","agree"):
            require(words(a.method) and words(a.site),"two independent evidence statements required")
            r.update(method=a.method,site=a.site)
        if a.action=="halt":
            require(words(a.evidence),"reason required")
            once(C/"STOP",dict(r,evidence=a.evidence))
            return output("STOP")
        if a.action=="propose":
            require(s["phase"]=="PREPARING" and not s["published"],"already proposed")
            require(load(S/"start-started.json")["thread"]==SID,"no handoff")
            r["task_sha256"]=digest(read_safe(P/SOURCE))
            check_card(r["task_sha256"])
            once(C/"proposal.json",r)
            return output({"sealed":r["task_sha256"],"release":"after confirmed controller completion"})
        check_copy(RUNNING,s["sha"])
        if a.action=="pause":
            require(s["phase"]=="RUNNING" and words(a.evidence),"only a safe pause with proof")
            once(C/f"pause{n}.json",dict(r,evidence=a.evidence))
            target="PAUSED"
        elif a.action=="ask":
            require(s["phase"] in ("CHECK","PAUSED","RECHECK","ALIGNED") and words(a.question),"not in review")
            if n>=3:
                once(C/"STOP",dict(r,evidence=a.question))
                return output("HALTED_USER_DECISION")
            r.update(round=n+1,event=a.kind,question=a.question)
            once(qpath("q",n+1),r)
            return output({"await_answer":n+1,"execution":False})
        elif a.action=="agree":
            require(s["phase"] in ("CHECK","RECHECK"),"not in review")
            if n:
                require(digest(read_safe(qpath("a",n)))==s["prev"],"answer mismatch")
            once(qpath("v",n),dict(r,event="AGREE",proposal_sha256=s["proposal"]))
            target="ALIGNED"
        elif a.action=="begin":
            require(s["phase"]=="ALIGNED","both parties must agree")
            once(C/f"go{n}.json",dict(r,event="GO"))
            target="RUNNING"
        end=time.monotonic()+15
        while time.monotonic()<end:
            guard()
            s=load(S/"status.json")
            require(s["mode"]=="ACTIVE" and s["n"]==n,"invalidated")
            if s["phase"]==target:
                guard()
                check_copy(RUNNING,s["sha"])
                return output(dict(result=s["last"],job=JOB,round=n,task_sha256=s["sha"]))
            w.read(max(0,end-time.monotonic()))
        raise SystemExit("UNKNOWN. Do not run or retry. Escalate.")


if __name__=="__main__": main()

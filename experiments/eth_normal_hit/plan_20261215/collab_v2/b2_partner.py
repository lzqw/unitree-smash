"""Role-scoped, serialized B2 submissions. Never execute a task or call an agent."""
import argparse,os,sys,time,json,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
_transfer=os.open(Path(__file__).resolve().parent/'night/transfer.lock',os.O_CREAT|os.O_RDONLY|os.O_NOFOLLOW,0o600)
fcntl.flock(_transfer,fcntl.LOCK_SH)
from b2_core import *
from events import Watch


def output(x):
    if isinstance(x,dict):
        msg=read_safe(V/'NIGHT_20261215.md')
        require(digest(msg)=='d8c18e324c8e532b005ef09185b6387842fa7026c68edfc3ad6158504d8b535c','night policy changed')
        x={**x,'night_notice':msg.decode(),'notice_sha256':digest(msg)}
    print(json.dumps(x,ensure_ascii=False,sort_keys=True),flush=True)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["status","ask","agree","begin","pause","halt"])
    p.add_argument("--job")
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
        require(s==ready() and s["job"]==a.job,"inactive or stale job")
        j=job(a.job)
        r=packet(s)
        n=s["n"]
        if a.action in ("ask","agree"):
            require(words(a.method) and words(a.site),"two independent evidence statements required")
            r.update(method=a.method,site=a.site)
        if a.action=="halt":
            require(words(a.evidence),"reason required")
            once(C/"STOP",dict(r,evidence=a.evidence))
            return output("STOP")
        check_copy(j,j.running,s["sha"])
        if a.action=="pause":
            require(s["phase"]=="RUNNING" and words(a.evidence),"only a safe pause with proof")
            once(qpath(j,"pause",n),dict(r,evidence=a.evidence))
            target="PAUSED"
        elif a.action=="ask":
            require(s["phase"] in ("CHECK","PAUSED","RECHECK","ALIGNED") and words(a.question),"not in review")
            if n>=3:
                return output("QUESTION_LIMIT: preserve evidence, BLOCKED then archive for repair")
            r.update(round=n+1,event=a.kind,question=a.question)
            once(qpath(j,"q",n+1),r)
            return output({"await_answer":n+1,"execution":False})
        elif a.action=="agree":
            require(s["phase"] in ("CHECK","RECHECK"),"not in review")
            if n:
                require(digest(read_safe(qpath(j,"a",n)))==s["prev"],"answer mismatch")
            once(qpath(j,"v",n),dict(r,event="AGREE",proposal_sha256=s["sha"]))
            target="ALIGNED"
        elif a.action=="begin":
            require(s["phase"]=="ALIGNED","both parties must agree")
            once(qpath(j,"go",n),dict(r,event="GO"))
            target="RUNNING"
        end=time.monotonic()+15
        while time.monotonic()<end:
            guard()
            s=load(S/"status.json")
            require(s["mode"]=="ACTIVE" and s["n"]==n and s["job"]==j.id,"invalidated")
            if s["phase"]==target:
                guard()
                check_copy(j,j.running,s["sha"])
                require(ready()==s,"state changed")
                return output(dict(result=s["last"],job=j.id,round=n,task_sha256=s["sha"]))
            w.read(max(0,end-time.monotonic()))
        raise SystemExit("UNKNOWN. Do not run or retry. Escalate.")


if __name__=="__main__": main()

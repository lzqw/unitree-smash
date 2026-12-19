"""B1 constants, storage and input validation. No executable content from events."""
from pathlib import Path
import ctypes
import json
import os
import re
import stat
import time
import bridge
from relay import require, read_safe, digest, canonical, parse, persist, EVIDENCE

V=Path(__file__).resolve().parent
P=V.parent
E=P.parent
S=V/"live/state"
C=V/"live/control"
Q=V/"consult"
ETH=bridge.ETH
SID="01a2792f-5425-7110-a1bf-7fb6386523d2"
JOB=bridge.JOB
CONSENT=bridge.CONSENT
SOURCE="T02_MULTIHIT_GPU.md"
TASK=JOB+".task.md"
DONE=JOB+".done.json"
ARCHIVE=P/"done"/TASK
RECEIPT=P/"done"/DONE
RUNNING=P/"in_progress"/TASK
PENDING=P/"inbox"/TASK
BASELINE=("60c15ba61b2c29cd3b16f64008258ae44dd6646bdd1e1b5e6bf56eeae0df27f7",
          "1f715e706a17216a6b1d9ff3b6be90994a31b337aad05faac0f54bb7d47f6491")
STOP=(V/"control/STOP", C/"STOP", S/"HALTED")
PROTOCOL_SHA="bebd84cd4344f1d9d8147cd4f953f67df300f9bf0e56bc86ed4b79fa2227ff68"


def load(p):
    return parse(read_safe(p))


def checkdirs():
    for d in (V,S,C,Q,P,P/"inbox",P/"in_progress",P/"done",V/"control"):
        info=d.lstat()
        require(stat.S_ISDIR(info.st_mode) and d.resolve()==d and info.st_uid==os.getuid(),
                "invalid directory")
    require(digest(read_safe(P/"INBOX_PROTOCOL.md"))==PROTOCOL_SHA,"protocol changed")
    require(digest(read_safe(V/"CONSENSUS_B.md"))==CONSENT,"consensus changed")
    for name,role in (("eth",ETH),("codex",SID)):
        a=load(S/(name+"_ack.json"))
        require(a["epoch"]=="B1" and a["consent"]==CONSENT and a["id"]==role
                and CONSENT[:16] in a["ack"],"missing acknowledgement")
    for i,sha in enumerate(BASELINE):
        prefix=f"ETH-20261215-T0{i}-v1"
        raw=read_safe(P/"done"/(prefix+".done.json"))
        r=parse(raw)
        require(digest(raw)==sha and r["status"]=="DONE" and r["job_id"]==prefix
                and type(r["exit_code"]) is int and r["exit_code"]==0,"baseline changed")


def guard():
    require(not any(os.path.lexists(p) for p in STOP),"stop requested")


def syncdir(d):
    fd=os.open(d,os.O_DIRECTORY|os.O_RDONLY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)


def publish(p,body,attrs=None,*,stop_check=None):
    """Atomic, same-directory, never overwrite or follow destination links."""
    (stop_check or guard)()
    require(p.parent.resolve()==p.parent,"unsafe parent")
    tmp=p.parent/(".B1-"+os.urandom(12).hex())
    fd=os.open(tmp,os.O_CREAT|os.O_WRONLY|os.O_EXCL|os.O_NOFOLLOW,0o600)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(body)
            f.flush()
            for k,v in (attrs or {}).items():os.setxattr(f.fileno(),"user."+k,v.encode())
            os.fsync(f.fileno())
        (stop_check or guard)()
        lib=ctypes.CDLL(None,use_errno=True)
        if lib.renameat2(-100,os.fsencode(tmp),-100,os.fsencode(p),1)!=0:
            raise OSError(ctypes.get_errno(),"publish conflict")
        syncdir(p.parent)
    finally:tmp.unlink(missing_ok=True)


def once(p,obj):
    publish(p,canonical(obj)+b'\n')


def attributes(sha):
    return dict(job_id=JOB,source=SOURCE,sha256=sha,protocol="INBOX_PROTOCOL.md")


def check_card(sha):
    body=read_safe(P/SOURCE)
    text=body.decode("utf-8")
    require(digest(body)==sha and len(body)<=96000,"mismatched proposal hash")
    require(all(x in text for x in (JOB,ETH,"1310","R7","8","term_events.jsonl","T01",
                                   "动机","假设","风险","验收","INBOX_PROTOCOL.md")),
            "proposal missing required scope or evidence")
    require(len(re.findall(r"^```bash\s*$",text,re.M))==1 and len(re.findall(r"^```",text,re.M))==2,
            "need exactly one Bash block")
    return body


def check_copy(file,sha):
    require(read_safe(file)==check_card(sha),"copy changed")
    for k,v in attributes(sha).items():
        require(os.getxattr(file,"user."+k,follow_symlinks=False)==v.encode(),"xattr mismatch")


def packet(s):
    return dict(job_id=JOB,epoch="B1",consent=CONSENT,task_sha256=s.get('sha'),
                previous_sha256=s.get('prev'),round=s["n"])


def words(s,limit=4096):
    return type(s) is str and 3<=len(s.strip())<=limit and "\0" not in s


def qpath(role,n):
    require(role in ("q","a","v") and type(n) is int and 0<=n<=3,"invalid step")
    return Q/f"{JOB}-{role}{n}.json"

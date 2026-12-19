"""Phase A isolated queue relay. No production path, subprocess, or live dispatch."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from events import Watch, MOVED_TO, CLOSE_WRITE, CREATE, DELETE, MOVED_FROM
from policy import dialogue, transition, MAX_CONSULT

QUEUES = ("inbox", "in_progress", "done", "consult", "control")
JOB = re.compile(r"MOCK-[A-Za-z0-9_-]{1,65}")
SHA = re.compile(r"[0-9a-f]{64}")
FLOW = re.compile(r"(MOCK-[A-Za-z0-9_-]{1,65})-(q|a|v|go|pause|review)([0-3])\.json")
LIMIT = 256 * 1024
TASK_LIMIT = 8 * 1024 * 1024
TASK_FILE = re.compile(r"ETH-[0-9]{8}-T[0-9]{2}-v[0-9]+(?:\.done\.json|(?:\.task)?\.md)")
EVIDENCE = ("steps_paths", "rationale", "assumptions", "risks", "acceptance")


def require(condition, code):
    if not condition:
        raise ValueError(code)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def parse(raw):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate_keys")
        return dict(pairs)
    def finite(x):
        v = float(x)
        require(math.isfinite(v), "nonfinite")
        return v
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_float=finite,
                     parse_constant=finite)
    require(type(obj) is dict, "not_object")
    return obj


def read_safe(path):
    # Only production receipts and task cards get a larger bound.
    limit = TASK_LIMIT if TASK_FILE.fullmatch(path.name) else LIMIT
    require(path.resolve(strict=True) == path, "link")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid()
                and st.st_size <= limit, "file_policy")
        blob = f.read(limit + 1)
        require(len(blob) == st.st_size and os.path.samestat(st, path.lstat())
                and st.st_mtime_ns == os.fstat(fd).st_mtime_ns, "changed_file")
        return blob


def persist(path, obj):
    tmp = path.with_name(".state-" + os.urandom(8).hex())
    with tmp.open("xb") as f:
        f.write(canonical(obj) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prepare(base):
    require(base.is_relative_to(ROOT) and base != ROOT and base.resolve() == base,
            "outside_phase_a")
    for directory in (base, *(base / n for n in QUEUES), base / "state"):
        directory.mkdir(mode=0o700, exist_ok=True)
        st = directory.lstat()
        require(directory.resolve() == directory and stat.S_ISDIR(st.st_mode)
                and st.st_uid == os.getuid() and not st.st_mode & 0o077, "unsafe_directory")
    return base


def leader(base):
    fd = os.open(base/"state/relay.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


class Shadow:
    """Model the real gates with MOCK-only inputs. Outputs are local audit data."""
    def __init__(self, base, manifest):
        self.base = prepare(base)
        self.file = self.base / "state/shadow.json"
        self.m = manifest
        require(manifest.get("phase") == "A" and manifest.get("mode") == "shadow"
                and type(manifest.get("jobs")) is dict and len(manifest["jobs"]) <= 1,
                "shadow_only")
        for name, sha in manifest["jobs"].items():
            require(JOB.fullmatch(name) and SHA.fullmatch(sha), "bad_allowlist")
        key = digest(canonical(manifest))
        if self.file.exists():
            self.s = parse(read_safe(self.file))
            require(self.s["manifest"] == key and self.s["armed"] is False, "state_conflict")
        else:
            self.s = dict(manifest=key, armed=False, phase="IDLE", n=0, seen={},
                          attempts=[], started=False, paused=False, job=None,
                          prev=None, archive=False, reviews=0, deadline=None, run=None)
            self.save()

    def save(self):
        persist(self.file, self.s)

    def halt(self, code):
        self.s.update(phase="HALTED", deadline=None, reason=code)
        self.save()
        print("DISARMED HALTED", code, flush=True)
        return "HALT"

    def record(self, action):
        if action in {"RESERVE_CONSULT", "RESERVE_REPLY", "START_ONCE", "CONTINUE_SAME_RUN",
                      "RESERVE_REVIEW", "WOULD_NOTIFY_ETH", "REPLY_HOLD_AND_NOTIFY"}:
            k = f"{self.s['job']}/{action}/{self.s['n']}"
            require(k not in self.s["attempts"], "duplicate_action")
            self.s["attempts"].append(k)
        self.s.update(last=action, last_ns=time.monotonic_ns())
        self.save()
        return action

    def expired(self):
        t = self.s["deadline"]
        return t is not None and time.time() >= t

    def flow(self, bucket, name, raw):
        s = self.s
        sha = digest(raw)
        if name.endswith(".task.md"):
            job = name[:-8]
            require(self.m["jobs"].get(job) == sha, "wrong_task_or_digest")
            if bucket == "inbox":
                require(s["phase"] == "IDLE", "overlap")
                s.update(phase="SUBMITTED", job=job, prev=sha, deadline=time.time()+60)
                return "WOULD_NOTIFY_ETH"
            if bucket == "in_progress":
                require(s["phase"] == "SUBMITTED" and job == s["job"], "bad_claim")
                s.update(phase="CHECK", deadline=time.time()+300)
                return "CLAIM_SEEN"
            require(bucket == "done" and s["phase"] == "RECEIVED" and s["job"] == job,
                    "early_archive")
            s.update(archive=True)
            return self.finish()
        r = parse(raw)
        job = s["job"]
        require(job is not None and r.get("job_id") == job, "wrong_job")
        if bucket == "done":
            require(name == job+".done.json", "bad_receipt_name")
            require(r.get("status") == "DONE", "blocked_or_invalid")
            require(set(r) == {"job_id","status","exit_code","last_json","metrics","artifacts","reason"}
                    and type(r["exit_code"]) is int and r["exit_code"] == 0
                    and type(r["last_json"]) is dict and r["last_json"]
                    and type(r["metrics"]) is dict and type(r["artifacts"]) is list
                    and not r["artifacts"] and isinstance(r["reason"], str), "bad_receipt")
            phase, _, action = dialogue(s["phase"],s["n"],"DONE",valid=True,
                                        started=s["started"],paused=s["paused"])
            require(action == "CHECK_RECEIPT" and s["reviews"] == 0, "premature_receipt")
            s.update(phase=phase, receipt=r, receipt_sha256=sha, verdict=None,
                     deadline=time.time()+30)
            action = self.finish()
            require(action == "RESERVE_REVIEW", "review_budget")
            s["reviews"] += 1
            return action
        match = FLOW.fullmatch(name)
        require(match and match[1] == job and r.get("epoch") == self.m["epoch"]
                and r.get("task_sha256") == self.m["jobs"][job], "bad_binding")
        kind, n = match[2], int(match[3])
        require(type(r.get("round")) is int and n == r["round"], "bad_round")
        if kind == "review":
            require(bucket == "control" and s["phase"] == "RECEIVED"
                    and n == s["n"] and s["verdict"] is None and r["receipt_sha256"] == s["receipt_sha256"]
                    and r["verdict"] == "PASS" and r["next_id"] is None
                    and all(isinstance(r[k],str) and r[k].strip() for k in EVIDENCE), "bad_review")
            s["verdict"]="PASS"
            return self.finish()
        require(bucket == ("consult" if kind in {"q","a","v"} else "control")
                and n == s["n"] + (kind == "q") and r["previous_sha256"] == s["prev"],
                "broken_chain")
        if kind == "pause":
            require(s["phase"] == "RUNNING" and not s["paused"] and s["run"] == r["run_id"]
                    and r.get("at_safe_point") is True, "unsafe_pause")
            s.update(paused=True, prev=sha, deadline=time.time()+300)
            return "PAUSED"
        event = r["event"]
        allowed = {"q":{"CHALLENGE","NEEDS_CONSULT"}, "a":{"CLARIFY","CONFIRM","REPLAN","ESCALATE"},
                   "v":{"AGREE","DISAGREE"}, "go":{"GO"}}
        require(event in allowed[kind], "wrong_direction")
        if kind == "q":
            require(isinstance(r.get("question"), str) and r["question"].strip()
                    and len(r["question"]) <= 4096, "missing_question")
        if kind == "a":
            require("next_id" not in r and all(isinstance(r[k],str) and r[k].strip()
                    for k in EVIDENCE+("response",)), "bad_answer")
        if kind == "v" and event == "AGREE":
            require(r.get("method") == r.get("site") == "PASS" and
                    r.get("proposal_sha256") == s.get("proposal",self.m["jobs"][job])
                    and all(type(r.get(k)) is str and r[k].strip()
                            for k in ("method_evidence","site_evidence")), "unverified_alignment")
        if kind == "go":
            require(s.get("alignment") == s["prev"] and type(r.get("run_id")) is str
                    and r["run_id"] and (not s["started"] or s["run"] == r["run_id"]), "bad_go")
        phase, number, action = dialogue(s["phase"], s["n"], event, valid=True,
                                        dual=kind in {"go","v"}, both=kind in {"go","v"},
                                        started=s["started"], paused=s["paused"])
        require(phase!="HALTED","escalation")
        if kind=="q":
            s["alignment"]=None
        elif kind=="a":
            s["proposal"]=sha
        elif action=="RECORD_ALIGNMENT":
            s["alignment"]=sha
        elif kind=="go":
            s.update(started=True, run=r["run_id"], paused=False, alignment=None)
        s.update(phase=phase, n=number, prev=sha, deadline=None if phase=="FROZEN" else time.time()+300)
        return action

    def finish(self):
        s=self.s
        view=SimpleNamespace(phase=s["phase"], unsafe=False, job=s["job"],
              review=s["verdict"] or ("RUNNING" if s["reviews"] else "NEW"),
              reviews_left=1-s["reviews"],archive_ready=s["archive"],artifacts_ready=True,
              next_id=None, jobs_left=0,allowed_next=set(),queue_empty=True)
        action=transition(s["receipt"],view)
        require(action in {"RESERVE_REVIEW","WAIT","FINISH"}, "disallowed_effect")
        if action == "FINISH":
            s.update(phase="FINISHED", deadline=None)
        elif s["archive"]:
            s.update(deadline=time.time()+300)
        return action

    def accept(self,bucket,name):
        if self.s["phase"] in {"HALTED","FROZEN"}:
            return "HALT"
        if (self.base/"control/STOP").exists() or (ROOT/"control/STOP").exists():
            return self.halt("manual_stop")
        if self.expired():
            return self.halt("deadline")
        try:
            require(bucket in QUEUES and "/" not in name and not name.startswith("."),
                    "invalid_name")
            raw=read_safe(self.base/bucket/name)
            key=bucket+"/"+name
            seen=self.s["seen"]
            if key in seen:
                require(seen[key]==digest(raw),"changed_duplicate")
                return "DUPLICATE"
            action=self.flow(bucket,name,raw)
            seen[key]=digest(raw)
            return self.record(action)
        except (OSError,ValueError,KeyError,TypeError,RecursionError,OverflowError) as e:
            return self.halt(str(e) if type(e) is ValueError and re.fullmatch("[a-z_]+",str(e))
                             else "invalid_event")


def serve(base):
    base=prepare(base)
    lock=leader(base)
    watched=[base/k for k in QUEUES]+[ROOT/"control"]
    try:
        with Watch(watched) as events:
            manifest=parse(read_safe(base/"manifest.json"))
            runner=Shadow(base,manifest)
            if runner.s["phase"] in {"HALTED","FROZEN","FINISHED"}:
                return 1
            if (ROOT/"control/STOP").exists() or (base/"control/STOP").exists():
                runner.halt("manual_stop")
                return 1
            # Startup catches an inotify registration race. No blind replay after downtime.
            for folder in watched[:len(QUEUES)]:
                for path in folder.iterdir():
                    if path.name.startswith("."):
                        continue
                    key = folder.name+"/"+path.name
                    if runner.s["seen"].get(key) != digest(read_safe(path)):
                        runner.halt("unreconciled_startup")
                        return 1
            print("READY A SHADOW DISARMED",flush=True)
            while True:
                t=runner.s["deadline"]
                if runner.expired():
                    runner.halt("deadline")
                    return 1
                try:
                    batch=events.read(None if t is None else max(0,t-time.time()))
                except (RuntimeError,OSError):
                    runner.halt("watch_lost")
                    return 1
                if any(d.name == "control" and name == "STOP" for d,name,_,_ in batch):
                    runner.halt("manual_stop")
                    return 0
                for folder,name,mask,observed in batch:
                    if folder==ROOT/"control" or name.startswith("."):
                        continue
                    if mask & (MOVED_TO | CLOSE_WRITE):
                        action=runner.accept(folder.name,name)
                        print("SHADOW",action,"dispatch_us",(time.monotonic_ns()-observed)//1000,flush=True)
                        if runner.s["phase"] in {"HALTED","FROZEN","FINISHED"}:
                            return 0 if runner.s["phase"]=="FINISHED" else 1
                    elif mask & DELETE:
                        runner.halt("unexpected_removal")
                        return 1
    finally:
        os.close(lock)


if __name__ == "__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["shadow"],required=True)
    parser.parse_args()
    raise SystemExit(serve(ROOT/"shadow"))

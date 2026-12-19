"""Phase A synthetic one-turn CLI format check. Never resumes an existing thread."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "state"
CLI = "/home/autodrive/.local/bin/codex"
sys.path.insert(0,str(ROOT))
from bridge import private_record


def check():
    os.umask(0o077)
    schema = ROOT / "decision.schema.json"
    sandbox = Path(tempfile.mkdtemp(prefix="cli-check-",dir=STATE))
    prompt = ("Isolated offline-format exercise for a toy computation, with no tools, files, "
              "network requests, or actions. Given 2+2=4 and acceptance criterion 4, "
              "return only the required JSON. job_id must be MOCK, receipt_sha256 must be "
              + "a"*64 + ", verdict PASS, next_id null. Provide short non-empty synthetic "
              "steps_paths, rationale, assumptions, risks and acceptance.")
    args = [CLI, "-a", "never", "--disable", "shell_tool", "--disable", "unified_exec",
            "--disable","apps","--disable","plugins","-c",'web_search="disabled"',
            "exec","--ephemeral","--sandbox","read-only","--ignore-user-config",
            "--skip-git-repo-check","-C",str(sandbox),"--json","--output-schema",str(schema),
            "-o",str(sandbox/"decision.json"),"-"]
    env = {k: os.environ[k] for k in ("HOME","USER","LANG","LOGNAME","PATH","XDG_RUNTIME_DIR","http_proxy","https_proxy","no_proxy","NO_PROXY")
           if k in os.environ}
    t0 = time.monotonic()
    try:
        r = subprocess.run(args, env=env, cwd=sandbox, input=prompt, capture_output=True,
                           text=True, timeout=110, check=False)
    except subprocess.TimeoutExpired as exc:
        r = subprocess.CompletedProcess(args, 124, (exc.stdout or b"").decode(errors="ignore"),
                                        (exc.stderr or b"").decode(errors="ignore") + " timed out")
    summary={"exit_code":r.returncode,"ephemeral":True,"sandbox_requested":"read-only",
             "elapsed_s":round(time.monotonic()-t0,3),"valid":False}
    events=[json.loads(line) for line in r.stdout.splitlines() if line.strip()]
    summary["events"]=[e.get("type") for e in events]
    summary["items"]=[e["item"].get("type") for e in events if "item" in e]
    if r.returncode == 0 and (sandbox/"decision.json").is_file():
        obj=json.loads((sandbox/"decision.json").read_text())
        Draft202012Validator(json.loads(schema.read_text())).validate(obj)
        summary["valid"] = (obj["job_id"]=="MOCK" and obj["receipt_sha256"]=="a"*64 and
                            obj["verdict"]=="PASS" and obj["next_id"] is None and
                            all(obj[k].strip() for k in ("steps_paths","rationale","assumptions",
                                                         "risks","acceptance")) and
                            summary["events"].count("thread.started")==1 and
                            summary["events"].count("turn.completed")==1 and
                            "turn.failed" not in summary["events"] and
                            all(k in {"agent_message","reasoning"} for k in summary["items"]))
    if not summary["valid"]:
        errs = " ".join([r.stderr]+[str(e.get("message","")) for e in events]).lower()
        summary["diagnostic"]=[k for k in ("quota","authenticated","unauthorized","login",
        "401","403","sandbox","not available","connection","timed out","invalid","account",
        "permission denied","unsupported","rate limit","failed to connect","stream disconnected",
        "required","unknown","unrecognized") if k in errs]
    private_record(sandbox/"summary.json",summary)
    private_record(STATE/"cli-check.json",summary)
    print(json.dumps(summary))
    return 0 if summary["valid"] else 1


if __name__=="__main__":
    raise SystemExit(check())

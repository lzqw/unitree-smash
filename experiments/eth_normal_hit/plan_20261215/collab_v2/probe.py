"""One authorized, fixed ETH probe. Only inspect new steps in ETH's generated log."""
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from bridge import ETH, SOCKET, DATA, encode, peer_ok, private_record, eligible, clock
from events import Watch, MODIFY

STATE = ROOT / "state"
TRANSCRIPT = (Path.home() / ".gemini/antigravity/brain" / ETH /
              ".system_generated/logs/transcript_full.jsonl")


def connect():
    st = SOCKET.lstat()
    if (SOCKET.resolve() != SOCKET or not stat.S_ISSOCK(st.st_mode) or
            st.st_uid != os.getuid() or st.st_mode & 0o077 or DATA.stat().st_mode & 0o077):
        raise RuntimeError("unsafe socket")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    s.settimeout(8)
    s.connect(str(SOCKET))
    if not peer_ok(s):
        s.close()
        raise RuntimeError("unexpected sidecar peer")
    return s


def query(op):
    with connect() as s:
        s.sendall(encode({"op": op}))
        return json.loads(s.recv(16384))


def recent(path):
    st = path.lstat()
    if (path.resolve() != path or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1
            or st.st_uid != os.getuid()):
        raise ValueError("invalid log identity")
    with path.open("rb") as f:
        pos = max(0, st.st_size - 65536)
        f.seek(pos)
        lines = f.read(65536).splitlines()
    return [json.loads(x) for x in lines[bool(pos):] if x.strip()]


def observe(row, result, when):
    k = row.get("step_index", -1)
    if k <= result["baseline"]:
        return
    content = row.get("content", "")
    if not isinstance(content, str):
        return
    if (result["nonce"] in content and "[COLLAB_V2_PROBE]" in content
            and row.get("source") != "MODEL"):
        result.setdefault("delivered", {"index": k, "seen_ns": when, "type": row["type"],
                                        "created_at": row.get("created_at")})
    if "delivered" not in result or k <= result["delivered"]["index"]:
        return
    if row.get("tool_calls"):
        result["tool_use_seen"] = True
    if (row.get("source") == "MODEL" and row.get("type") == "PLANNER_RESPONSE"
            and row.get("status") == "DONE" and content.strip() == "PROBE_OK"
            and not row.get("tool_calls")):
        result.setdefault("ack", {"index": k, "seen_ns": when, "created_at": row.get("created_at"),
                                  "content": "PROBE_OK"})


def main():
    os.umask(0o077)
    if sys.argv[1:] != ["--one-probe"]:
        print(json.dumps(query("status"), ensure_ascii=False))
        return
    if (STATE / "probe.intent").exists() or (ROOT / "control/STOP").exists():
        raise SystemExit("disabled or already reserved")
    status = query("status")
    if status["used"] or not status["eligible"] or not eligible(status["meta"]):
        raise SystemExit("not ready")
    if clock() - status["meta"]["end_ns"] > 120 * 10**9:
        status = query("refresh")
    if status["used"] or not status["eligible"] or not eligible(status["meta"]):
        raise SystemExit("metadata check failed")
    with Watch([TRANSCRIPT.parent], MODIFY) as watch, connect() as client:
        rows = recent(TRANSCRIPT)
        last = rows[-1]
        if not (last["type"] == "PLANNER_RESPONSE" and last["source"] == "MODEL"
                and last["status"] == "DONE" and not last.get("tool_calls") and
                any(r["type"] == "SYSTEM_MESSAGE" and all(x in r.get("content","")
                    for x in ("ETH","plan_20261215","INBOX_PROTOCOL","巡检")) for r in rows)):
            raise SystemExit("no evidence of ETH idle interval, not sent")
        nonce = secrets.token_hex(12)
        result = {"nonce": nonce, "baseline": last["step_index"], "phase": "A",
                  "metadata": status["meta"], "tool_use_seen": False}
        private_record(STATE / "probe.intent", result, True)
        packet = encode({"op":"probe", "nonce":nonce, "metadata_end_ns":status["meta"]["end_ns"]})
        result["trigger_ns"] = clock()
        client.sendall(packet)
        deadline = time.monotonic()+90
        watch.selector.register(client, 1)
        while time.monotonic() < deadline:
            ready = watch.selector.select(max(0,deadline-time.monotonic()))
            for k,_ in ready:
                if k.fileobj is client:
                    watch.selector.unregister(client)
                    result["submit"] = json.loads(client.recv(8192))
                    private_record(STATE / "probe.json", result)
                    print("submission",result["submit"],flush=True)
                else:
                    if not any(e[1]==TRANSCRIPT.name for e in watch.read(0)):
                        continue
                    try:
                        new_rows = recent(TRANSCRIPT)
                    except (json.JSONDecodeError, FileNotFoundError):
                        continue
                    for row in new_rows:
                        observe(row, result, clock())
                    private_record(STATE / "probe.json", result)
            if "submit" in result and ("ack" in result or "error" in result["submit"]):
                break
        result["outcome"] = ("ACK" if result.get("ack") and not result["tool_use_seen"]
                             and result.get("submit",{}).get("outcome") == "SUBMITTED" else "UNKNOWN")
        for item in ("delivered","ack"):
            if item in result:
                result[item]["elapsed_ms"] = round((result[item]["seen_ns"]-result["trigger_ns"])/1e6,3)
        private_record(STATE/"probe.json",result)
        print(json.dumps({k:v for k,v in result.items() if k!="metadata"},ensure_ascii=False))
        if result["outcome"] != "ACK":
            raise SystemExit(2)


if __name__ == "__main__":
    main()

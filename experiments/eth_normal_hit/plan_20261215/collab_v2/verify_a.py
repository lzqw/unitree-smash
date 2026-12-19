"""Read-only verification. Does not send a message or invoke Codex."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys

V = Path(__file__).resolve().parent
sys.path.insert(0, str(V))
import bridge
import probe


def check(value, label):
    if not value:
        raise RuntimeError(label)


def load(p):
    return json.loads(p.read_bytes())


def inspect():
    cfg = Path.home()/".gemini/config"
    definition = cfg/"sidecars"/bridge.NAME
    check(load(cfg/"config.json")["sidecars"][bridge.NAME]["enabled"] is True,"disabled")
    for f in ("bridge.py","sidecar.json"):
        check((definition/f).read_bytes()==(V/f).read_bytes(),"installed bytes differ")
    status=probe.query("status")
    check(status["used"] and status["mode"]=="DISARMED" and status["phase"]=="A","bridge")
    p=load(V/"state/probe.json")
    intent=load(bridge.DATA/"probe.intent")
    result=load(bridge.DATA/"probe.result.json")
    nonce=p["nonce"]
    check(intent["nonce"]==result["nonce"]==nonce and p["submit"]==result, "nonce or result")
    check(bridge.eligible(p["metadata"]) and result["outcome"]=="SUBMITTED","metadata or submit")
    events=[load(f) for f in sorted((bridge.DATA.parent/"events").glob("*.json"))]
    sends=[e for e in events if "sendMessage" in e["payload"]]
    metas=[e for e in events if "conversationMetadata" in e["payload"]]
    check(len(sends)==1 and not sends[0]["error"],"probe count")
    send=sends[0]["payload"]["sendMessage"]
    check(send["recipientId"]==bridge.ETH and send["content"]==bridge.PROBE.format(nonce=nonce),
          "wrong destination or content")
    check(metas and all(not m["error"] and m["payload"]["conversationMetadata"]["metadata"]
          ["rootConversationId"]==bridge.ETH and int(m["timestampMs"])<int(sends[0]["timestampMs"])
          for m in metas),"metadata evidence")
    check(p["outcome"]=="ACK" and p["ack"]["content"]=="PROBE_OK" and
          p["delivered"]["index"]+1==p["ack"]["index"] and not p["tool_use_seen"],"receipt")
    service=subprocess.check_output(["/usr/bin/systemctl","--user","show","eth-collab-v2.service",
          "-p","ActiveState","-p","SubState","-p","NRestarts","-p","NoNewPrivileges"],text=True)
    attrs=dict(x.split("=",1) for x in service.splitlines())
    check(attrs["ActiveState"]=="active" and attrs["SubState"]=="running","shadow service")
    shadow=load(V/"shadow/state/shadow.json")
    check(shadow["armed"] is False and shadow["phase"]=="IDLE" and
          not shadow["attempts"] and not load(V/"shadow/manifest.json")["jobs"],"not idle")
    cli=load(V/"state/cli-check.json")
    check(cli["valid"] and cli["ephemeral"] and cli["items"]==["agent_message"],"fresh CLI")
    t=p["trigger_ns"]
    def ms(n):return round((n-t)/1e6,3)
    return dict(phase="A",mode="DISARMED",target=bridge.ETH,metadata_queries=len(metas),
                metadata_gate_ms=p["metadata"]["ms"],identity="root UUID + LZQW workspace",
                send_count=len(sends),trigger_to_command_ms=ms(result["start_ns"]),
                send_command_ms=result["ms"],trigger_to_submit_ms=ms(result["end_ns"]),
                trigger_to_delivery_observed_ms=ms(p["delivered"]["seen_ns"]),
                trigger_to_model_reply_observed_ms=ms(p["ack"]["seen_ns"]),
                steps=[p["delivered"]["index"],p["ack"]["index"]],
                response="PROBE_OK",probe_tool_calls=False,service=attrs,isolated_cli=cli,
                production_enabled=False,production_resume_tested=False,
                sidecar_runtime_sandbox="unsandboxed" if "runs unsandboxed" in
                (bridge.DATA.parent/"logs/sidecar.log").read_text() else "unconfirmed",
                bridge_sha256=hashlib.sha256((V/"bridge.py").read_bytes()).hexdigest())


if __name__=="__main__":
    print(json.dumps(inspect(),indent=2,ensure_ascii=False))

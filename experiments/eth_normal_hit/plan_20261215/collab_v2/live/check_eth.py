"""Pin switch acknowledgement to the actual list -> cancel -> list steps."""
from pathlib import Path
import sys, json, hashlib
V=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V))
import bridge, probe
from relay import persist

def check():
    rows={r['step_index']:r for r in probe.recent(probe.TRANSCRIPT)}
    switch=json.loads((V/"live/state/switch.json").read_bytes())
    i=switch["baseline"]+1
    assert switch["consent"]==bridge.CONSENT and bridge.SWITCH.strip() in rows[i]["content"]
    task=bridge.ETH+"/task-5123"
    calls=[rows[i+j]["tool_calls"][0] for j in (1,3,5)]
    assert [r["name"] for r in calls]==["manage_task"]*3
    assert [r["args"]["Action"] for r in calls]==["list","kill","list"]
    assert calls[1]["args"]["TaskId"]==task
    assert all(x in rows[i+2]["content"] for x in (task,"*/2 * * * *","plan_20261215"))
    assert task in rows[i+4]["content"] and "cancelled" in rows[i+4]["content"]
    assert "No background tasks are currently running" in rows[i+6]["content"]
    print('verified stop',task)
    for n in sorted(rows):
        if n<=i+6:continue
        row=rows[n]
        if row.get("source")!="MODEL" or row.get('type')!="PLANNER_RESPONSE":continue
        text=row.get("content","").strip()
        print(n,text[:300])
        if row.get('status')=='DONE' and 'ETH_ACK B1 '+bridge.CONSENT[:16] in text and '已撤销旧巡检' in text and '认可双方共识' in text:
            record={"id":bridge.ETH,"role":"ETH","consent":bridge.CONSENT,"epoch":"B1","cancelled":task,
                    "ack":text,"switch_step":i,"verified_empty_step":i+6,"ack_step":n}
            persist(V/"live/state/eth_ack.json",record)
            return
    raise SystemExit("waiting for ack")
if __name__=="__main__":check()

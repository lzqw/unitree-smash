"""Reverify the December 17 handover without submitting or waking either partner."""
import datetime
import json
import sys
from pathlib import Path
V=Path(__file__).resolve().parent
sys.path[:0]=[str(V),str(V/'advisor')]
import bridge as b, jobs, probe, install_sidecar

KEY='bd3-principles-20261217'
JOB='q-beefe1185c5ed827d88b84a2'


def need(ok, why):
    if not ok:raise ValueError(why)


def recorded_turn(item):
    # Only read the three pinned review sessions. Project only timing and permissions.
    sid=item['thread']
    need(jobs.UUID.fullmatch(sid),'thread ID')
    date='2026/12/15' if sid==jobs.B else '2026/12/17'
    path,=(Path.home()/'.codex/sessions'/date).glob('rollout-*-'+sid+'.jsonl')
    need(path.resolve()==path and path.is_file(),'unexpected trace')
    out={}
    with path.open('rb') as f:
        for line in f:
            if item['turn'].encode() not in line:continue
            obj=json.loads(line)
            p=obj['payload']
            if p.get('turn_id')!=item['turn']:continue
            if obj['type']=='turn_context':
                need(p['sandbox_policy']['type']=='read-only' and not p['sandbox_policy'].get('network_access')
                     and p['effort']=='ultra' and p['model']==jobs.MODEL,'permissions or model drift')
                out['context']=True
            if obj['type']=='event_msg' and p.get('type') in ('task_started','task_complete'):
                out[p['type']]=datetime.datetime.fromisoformat(obj['timestamp'])
    need(out.get('context') and out['task_started']<out['task_complete'],'incomplete review')
    return out


def verify():
    root,r=jobs.request(JOB)
    job=jobs.result(JOB)['results']['B']
    need(job['state']=='DONE' and job['thread']==jobs.B and r.get('deep') and job['execution_tools']==0,'B review')
    kids=job['children']
    need(len(kids)==len({k['thread'] for k in kids})==2,'unique children')
    need(all(k['parent']==jobs.B and k['status']=='completed' and not k['tools'] for k in kids),'child audit')
    parent=recorded_turn(job)
    child=[recorded_turn(k) for k in kids]
    overlap=(min(t['task_complete'] for t in child)-max(t['task_started'] for t in child)).total_seconds()
    need(overlap>0 and all(parent['task_started']<=t['task_started']<t['task_complete']<=parent['task_complete']
        for t in child),'child timing')
    req=b.read_record(b.CONTACT/(KEY+'.request.json'))
    ack=b.read_record(b.CONTACT/(KEY+'.receipt.json'))
    sha=b.text_sha(req['body'])
    need(ack['state']=='ACK' and ack['sha']==req['sha']==sha and req['target']==ack['target']==b.ETH,
         'wrong ACK')
    need(ack['delivered']['index']<ack['ack']['index'] and ('D_ACK_'+sha[:24]) in ack['ack']['text'],
         'missing D response')
    expected=b.d_prompt(req['body'],sha)
    messages=[]
    for file in (b.DATA.parent/'events').glob('20261217_*.json'):
        e=json.loads(file.read_bytes())
        msg=e.get('payload',{}).get('sendMessage',{})
        if msg.get('content')==expected:
            need(msg.get('recipientId')==b.ETH and not e.get('error'),'recipient mismatch')
            messages.append(file.name)
    need(len(messages)==1,'delivery count')
    for file in ('bridge.py','sidecar.json'):
        need((V/file).read_bytes()==(install_sidecar.DEST/file).read_bytes(),'installed code mismatch')
    st=probe.query('status')
    need(st['target']==b.ETH and not st['automatic_dispatch'] and st['contact']=='C3'
         and st['mode']=='ADVISORY' and (V/'cycle/control/STOP').exists(),'B2 or recipient changed')
    return dict(target=b.ETH,enabled=st['contact_enabled'],messages=len(messages),
                delivered=ack['delivered']['index'],ack=ack['ack']['index'],B=job['thread'],
                children=[x['thread'] for x in kids],readonly_ultra=3,parallel_seconds=overlap)


if __name__=='__main__':print(json.dumps(verify(),ensure_ascii=False))

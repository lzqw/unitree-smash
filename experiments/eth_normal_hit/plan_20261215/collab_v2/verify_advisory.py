"""Recheck the two real BD2 self-test results and notification evidence. Never calls a model."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

V=Path(__file__).resolve().parent
sys.path[:0]=[str(V),str(V/'advisor')]
import jobs, notice_d, probe, bridge, install_sidecar

A=V/'advisor'
SINGLE='q-b257b77793fd256d6bea8838'
PAIR='q-a7d86a307c15627645f54291'


def check(ok,what):
    if not ok:raise ValueError(what)


def completed(qid, pair):
    root,r=jobs.request(qid)
    check(r['pair']==pair and jobs.read(root/'worker.json')['sha']==r['sha'],'job schema')
    reply=jobs.result(qid,r['rev'])
    rows=reply['results']
    for lane in jobs.lanes(r):
        x=rows[lane]
        check(x['state']=='DONE' and x['tools']==0 and x['answer'] and x['model']==jobs.MODEL
              and x['effort']=='max' and x['sandbox']=='read-only','read-only outcome')
        check(r['created_ns']<=x['started_ns']<=x['submitted_ns']<=x['updated_ns'],'time order')
    check(rows['B']['thread']==jobs.B and jobs.UUID.fullmatch(rows['B']['turn']),'B identity')
    out=dict(id=qid,rev=r['rev'],seconds={lane:round((x['updated_ns']-r['created_ns'])/1e9,3)
                      for lane,x in rows.items()},turn=rows['B']['turn'])
    if pair:
        c,b=rows['critic'],rows['B']
        check(c['thread'] not in (jobs.B,jobs.C) and c['answer']!=b['answer'],'isolated critic')
        overlap=min(x['updated_ns'] for x in rows.values())-max(x['submitted_ns'] for x in rows.values())
        check(overlap>0 and jobs.result(qid,'mismatch')['stale'],'concurrency and version check')
        out.update(critic=c['thread'],concurrent_seconds=round(overlap/1e9,3))
    else:
        check(all(k in rows['B']['answer'] for k in ('B_ACK_BD2','submit','--pair','get')),'B ACK')
    return out


def verify():
    checks=dict(single=completed(SINGLE,False),pair=completed(PAIR,True))
    check(checks['single']['turn']!=checks['pair']['turn'],'B duplicate')
    for md in ('ASK_B.md','BD_ADVISORY_PLAN.md'):
        text=(V/md).read_text()
        for link in re.findall(r'\]\(([^)]+)\)',text):
            if '://' not in link:check((V/link).is_file(),'missing local link')
        for block in re.findall(r'```bash\n(.*?)\n```',text,re.S):
            subprocess.run(['/bin/bash','-n'],input=block,text=True,check=True)
    for file in ('bridge.py','sidecar.json'):
        check((V/file).read_bytes()==(install_sidecar.DEST/file).read_bytes(),'sidecar restore')
    status=probe.query('status')
    s=json.loads((V/'cycle/state/status.json').read_bytes())
    check((V/'cycle/control/STOP').is_file() and s['mode']==status['mode']=='ADVISORY'
          and not s['automatic_dispatch'] and not status['automatic_dispatch'] and 'notice' not in status
          and status['meta']['identity']['rootConversationId']==bridge.ETH,'legacy control')
    sent=jobs.read(A/'notice-send.json')
    check(sent['outcome']=='SUBMITTED' and sent['sha']==notice_d.SHA,'D notification')
    records=[]
    for path in (bridge.DATA.parent/'events').glob('20261216_1042*.json'):
        meta=json.loads(path.read_bytes())
        send=meta.get('payload',{}).get('sendMessage',{})
        if hashlib.sha256(send.get('content','').encode()).hexdigest()==notice_d.SHA:
            check(not meta.get('error') and send['recipientId']==bridge.ETH,'ETH target')
            records.append(path.name)
    check(len(records)==1,'expected one message')
    d=notice_d.observe()
    check(d['delivered']['type']=='SYSTEM_MESSAGE','D delivery')
    checks.update(D_delivered=d['delivered']['index'],D_ack=d.get('ack',{}).get('index'),
                  B_ack=True,automatic_dispatch=False,sidecar_event=records[0])
    if 'ack' in d:check(d['ack']['index']>d['delivered']['index'],'D ACK order')
    return checks


if __name__=='__main__':
    os.umask(0o077)
    print(json.dumps(verify(),ensure_ascii=False,indent=2))

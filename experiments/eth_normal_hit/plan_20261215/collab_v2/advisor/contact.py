"""One pinned recipient. No implicit retries. Confirmation uses public ETH responses only."""
from pathlib import Path
import argparse
import json
import os
import stat
import sys
import time
import bridge as b
import probe
from events import Watch,MODIFY


def require(ok,why):
    if not ok:raise ValueError(why)


def operator():
    # Identity guard against accidental cross-window calls, not a boundary between same-uid processes.
    require(os.environ.get('CODEX_THREAD_ID')==b.C_ID,'仅限 C 窗口')


def enable(active):
    operator()
    fd=b.contact_lock()
    try:
        stop=b.CONTACT/'STOP'
        if active:
            b.private_record(b.CONTACT/'enabled.json',dict(source=b.C_ID,target=b.ETH,protocol=b.PROTOCOL))
            if os.path.lexists(stop):
                b.read_record(stop)
                stop.unlink()
        else:
            b.private_record(stop,dict(disabled_ns=time.time_ns()))
    finally:os.close(fd)
    require(b.contact_enabled()==active,'switch state mismatch')


def key_path(key):
    require(b.KEY_RE.fullmatch(key),'invalid message key')
    return b.contact_root()/(key+'.request.json')


def logstat():
    p=probe.TRANSCRIPT
    st=p.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1 and
            p.resolve()==p and p.parents[2].name==b.ETH,'wrong transcript')
    return st


def submit(key,body):
    operator()
    p=key_path(key)
    body=body.strip()
    require(body and '\0' not in body and len(body.encode())<=16384,'正文须为 1 至 16384 字节')
    sha=b.text_sha(body)
    require(b.contact_enabled(),'定向通知已停用')
    if os.path.lexists(p):
        r=b.read_record(p)
        require(r['sha']==sha,'编号已用于不同正文')
        return dict(duplicate=True,key=key)
    hold=b.DATA/('c3-'+sha+'.intent')
    if os.path.lexists(hold):
        return dict(duplicate=True,key=b.read_record(hold)['key'])
    status=probe.query('status')
    require(status.get('contact')=='C3' and status.get('target')==b.ETH and
            status.get('contact_enabled') and not status.get('automatic_dispatch'),'桥接未就绪')
    st=logstat()
    req=dict(key=key,protocol=b.PROTOCOL,target=b.ETH,source=b.C_ID,authorized=True,
             body=body,sha=sha,created_ns=time.time_ns(),ino=st.st_ino,offset=st.st_size,
             baseline=probe.recent(probe.TRANSCRIPT)[-1]['step_index'])
    b.private_record(p,req,True)
    try:
        with probe.connect() as s:
            s.settimeout(14)
            s.sendall(b.encode(dict(op='c3_send',key=key,sha=sha)))
            reply=json.loads(s.recv(4096))
    except (OSError,ValueError):
        reply={'outcome':'UNKNOWN'}
    b.private_record(b.CONTACT/(key+'.submit.json'),reply,True)
    if reply.get('error'):
        raise ValueError('桥接拒绝，检查 get，勿自动重发 '+str(reply['error']))
    return dict(key=key,outcome=reply.get('outcome','UNKNOWN'))


def inspect(key):
    r=b.read_record(key_path(key))
    sha=r['sha']
    require(r['key']==key and r['target']==b.ETH and r['source']==b.C_ID and
            sha==b.text_sha(r['body']),'record mismatch')
    report=b.CONTACT/(key+'.receipt.json')
    old=b.read_record(report) if report.exists() else {}
    if old.get('ack') and old.get('sha')==sha:return old
    hold=b.DATA/('c3-'+sha+'.intent')
    done=b.DATA/('c3-'+sha+'.result')
    info=dict(key=key,target=b.ETH,sha=sha,state='NOT_SUBMITTED')
    if os.path.lexists(hold):
        reservation=b.read_record(hold)
        require(reservation['target']==b.ETH and reservation['sha']==sha,'wrong reservation')
        if reservation['key']!=key:return dict(state='DUPLICATE',key=reservation['key'])
        info['state']='UNKNOWN'
    if done.exists():
        result=b.read_record(done)
        require(result['key']==key and result['target']==b.ETH and result['sha']==sha,'wrong result')
        info.update(state=result['outcome'],api_ms=result['ms'])
    st=logstat()
    if old.get('delivered') and old.get('sha')==sha:
        info.update(delivered=old['delivered'],state='DELIVERED')
    with probe.TRANSCRIPT.open('rb') as f:
        if st.st_ino==r['ino'] and st.st_size>=r['offset']:f.seek(r['offset'])
        for raw in f:
            if sha[:24].encode() not in raw:continue
            try:row=json.loads(raw)
            except ValueError:continue
            n=row.get('step_index',-1)
            if n<=r['baseline'] or row.get('status')!='DONE':continue
            text=row.get('content') or ''
            if (row.get('source')=='SYSTEM' and row.get('type')=='SYSTEM_MESSAGE' and
                    '[C3_TO_ETH '+sha[:24]+']' in text and r['body'] in text):
                info.update(state='DELIVERED',delivered=dict(index=n,at=row['created_at']))
            if (row.get('source')=='MODEL' and row.get('type')=='PLANNER_RESPONSE'
                    and n>info.get('delivered',{}).get('index',10**12)
                    and 'D_ACK_'+sha[:24] in text):
                info.update(state='ACK',ack=dict(index=n,at=row['created_at'],text=text[:8000]))
                break
    if info!=old:b.private_record(report,info)
    return info


def wait(key,seconds):
    if not seconds:return inspect(key)
    end=time.monotonic()+seconds
    with Watch([probe.TRANSCRIPT.parent],MODIFY) as watch:
        info=inspect(key)
        while info['state'] not in ('ACK','NOT_SUBMITTED','DUPLICATE') and time.monotonic()<end:
            if any(name==probe.TRANSCRIPT.name for _,name,*_ in watch.read(max(0,end-time.monotonic()))):
                info=inspect(key)
        return info


def cli():
    parser=argparse.ArgumentParser(prog='tell_d',description='仅向指定 ETH 会话直接发送，不预填输入框')
    sub=parser.add_subparsers(dest='cmd',required=True)
    for name in ('status','enable','disable'):sub.add_parser(name)
    for name in ('send','get'):
        c=sub.add_parser(name)
        c.add_argument('key')
        c.add_argument('--wait',type=int,default=0,metavar='SECONDS')
        if name=='send':c.add_argument('--authorized',required=True,action='store_true')
    a=parser.parse_args()
    try:
        if a.cmd in ('enable','disable','status'):
            if a.cmd!='status':enable(a.cmd=='enable')
            m=probe.query('status')
            result={k:m.get(k) for k in ('contact','target','mode','contact_enabled','automatic_dispatch')}
        else:
            require(0<=a.wait<=43200,'wait out of range')
            key=a.key
            if a.cmd=='send':
                require(not sys.stdin.isatty(),'只接受标准输入')
                data=sys.stdin.buffer.read(16386)
                require(len(data.rstrip(b'\n'))<=16384 and len(data)<16386,'正文过长')
                out=submit(key,data.decode())
                key=out['key']
            result=wait(key,a.wait)
        print(json.dumps(result,ensure_ascii=False))
        return 0 if result.get('state') not in ('UNKNOWN','NOT_SUBMITTED') else 2
    except (OSError,ValueError,KeyError,TypeError) as e:
        print('未确认送达，勿自动重发。',str(e)[:155],file=sys.stderr)
        return 2

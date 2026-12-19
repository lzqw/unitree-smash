"""One-shot correction for the exact archived v3 receipt. No task or grant replay."""
import os,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cycle_relay as c
from b2_core import *

ARCH=V/'night/t02-v3-fix'
HALT_SHA='77b471982d9386a0e64bdb0e9621161d4b4d7f4f5d9e99b2c6bf4729da05a244'
STATUS_SHA='c2d1b9b82147adedeb0094a585946abf005663d5a5391d4490e2eb16364e58c5'
DONE_SHA='5c549ebd5866e10e9860b03fd7b5cbe39f16e143f4eebb3c4a6d6eba0a620f86'


def preflight():
    halted=S/'HALTED'
    require(digest(read_safe(halted))==HALT_SHA and digest(read_safe(STATUS))==STATUS_SHA,'not the verified halt')
    require(not any(os.path.lexists(p) for p in STOP if p!=halted),'independent stop')
    require(not (ARCH/'original-halt.json').exists(),'already recovered')
    s=load(STATUS)
    j=job('ETH-20261215-T02-v3')
    require(s['job']==j.id and s['started'] and not s['paused'] and s['phase']=='HALTED'
            and s['budget']==LIMIT==50 and s['max_fixes']==REPAIRS==5 and s['used']==2
            and s['remaining']==48 and s['night']==NIGHT_SHA and s['policy']==POLICY
            and s['codex']==SID and s['eth']==ETH,'checkpoint mismatch')
    c.queue()
    require(not any(os.path.lexists(p) for p in (S/(j.id+'.closed'),S/'advance-2-3-intent.json',
              j.pending,j.running)),'review or claim exists')
    require(load(S/'head.json')['turn']==s['night_notice_turn']==load(V/'night/codex.json')['turn'],'stale head')
    pub=load(S/(j.id+'.publish'))
    start=load(S/(j.id+'.start'))
    require(pub['sha']==start['task_sha256']==s['sha'] and start['job_id']==pub['id']==j.id and
            start['permission']=='START_ONCE' and start['slot']==pub['slot']==2
            and digest(read_safe(qpath(j,'go',0)))==s['prev'],'grant mismatch')
    raw=read_safe(j.receipt)
    require(digest(raw)==DONE_SHA,'receipt drift')
    r=c.receipt(j,raw)
    require(c.classify(r)=='DONE' and r['metrics']['task_sha256']==s['sha'] and
            r['metrics']['process_stopped'] is True and r['metrics']['inputs_verified_before_and_after'] is True,
            'not an eligible completion')
    check_copy(j,j.archive,s['sha'])
    c.check_artifacts(j,r)
    for name in r['artifacts']:
        p=Path(name)
        with p.open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==r['metrics']['artifact_sha256'][p.name],'artifact drift')
    a=c.probe.query('status')
    require(a['mode']=='SWITCH_ONLY' and a['eligible'] and a['night']==NIGHT_SHA and
            a['consent']==POLICY and a['used']==2 and a['budget']==LIMIT and a['max_fixes']==REPAIRS,'bridge mismatch')
    for k in (1,2):
        msg=load(bridge.DATA/f'B2-slot-{k}.intent')
        old=job(msg['job'])
        record=load(S/(old.id+'.publish'))
        require(msg['slot']==record['slot']==k and msg['sha']==record['sha'] and
                msg==load(bridge.DATA/f'B2-job-{old.id}.intent') and
                load(bridge.DATA/f'B2-task-{k}.result')['outcome']=='SUBMITTED','slot drift')
        check_copy(old,old.archive,msg['sha'])
        if k==1:require(load(S/(old.id+'.closed'))['sha']==digest(read_safe(old.receipt))==s['previous_sha'],'previous receipt')
        else:require(old.id==j.id,'wrong slot')
    return s


def recover():
    # Invoked under the same nonblocking exclusive lock as normal service startup.
    s=preflight()
    persist(ARCH/'original-status.json',s)
    os.rename(S/'HALTED',ARCH/'original-halt.json')
    try:
        checkdirs()
        require(digest(read_safe(ARCH/'original-halt.json'))==HALT_SHA,'stop changed')
    except BaseException:
        if not os.path.lexists(S/'HALTED'):os.rename(ARCH/'original-halt.json',S/'HALTED')
        raise
    s.update(receipt=DONE_SHA,recovered_ns=time.time_ns())
    return s


if __name__=='__main__':
    if sys.argv[1:]==['--check']:print('verified archived receipt',preflight()['job'])
    elif sys.argv[1:]==['--restore-once']:c.main(recover)
    else:raise SystemExit('specify --check or --restore-once')

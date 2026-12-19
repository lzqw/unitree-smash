"""One-shot correction for the exact archived v3 receipt. No task or grant replay."""
import os,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cycle_relay as c
from b2_core import *

ARCH=V/'ops/t06-recovery'
HALT_SHA='d78445040d6b22ff2ba7773713877241fbf560115181b40fa1b7f89e60099b56'
STATUS_SHA='e7c8d22998995425431806abc0c4a16c654aa0016b747dd966326284d9d3287d'
DONE_SHA='7db1111c891ab744d3cbcbd62f76570234bf31b46cfb8122d5a9587233c3777a'


def preflight():
    halted=S/'HALTED'
    require(digest(read_safe(halted))==HALT_SHA and digest(read_safe(STATUS))==STATUS_SHA,'not the verified halt')
    require(not any(os.path.lexists(p) for p in STOP if p!=halted),'independent stop')
    require(not (ARCH/'original-halt.json').exists(),'already recovered')
    s=load(STATUS)
    j=job('ETH-20261215-T06-v3')
    require(s['job']==j.id and s['started'] and not s['paused'] and s['phase']=='HALTED'
            and s['budget']==LIMIT==50 and s['max_fixes']==REPAIRS==5 and s['used']==5
            and s['remaining']==45 and s['night']==NIGHT_SHA and s['policy']==POLICY
            and s['codex']==SID and s['eth']==ETH,'checkpoint mismatch')
    c.queue()
    require(not any(os.path.lexists(p) for p in (S/(j.id+'.closed'),S/'advance-5-6-intent.json',
              j.pending,j.running)),'review or claim exists')
    require(load(S/'head.json')==load(S/(j.id+'.publish'))['signed'],'stale head')
    pub=load(S/(j.id+'.publish'))
    start=load(S/(j.id+'.start'))
    require(pub['sha']==start['task_sha256']==s['sha'] and start['job_id']==pub['id']==j.id and
            start['permission']=='START_ONCE' and start['slot']==pub['slot']==5
            and digest(read_safe(qpath(j,'go',0)))==s['prev'],'grant mismatch')
    raw=read_safe(j.receipt)
    require(digest(raw)==DONE_SHA,'receipt drift')
    r=c.receipt(j,raw)
    require(c.classify(r)=='DONE' and r['metrics']['safety_conflict'] is False and
            r['metrics']['process_stopped'] is True and r['metrics']['inputs_verified_before_and_after'] is True,
            'not an eligible completion')
    check_copy(j,j.archive,s['sha'])
    c.check_artifacts(j,r)
    for name in r['artifacts']:
        p=Path(name)
        with p.open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==r['metrics']['artifact_sha256_all_13'][p.name],'artifact drift')
    a=c.probe.query('status')
    require(a['mode']=='SWITCH_ONLY' and a['eligible'] and a['night']==NIGHT_SHA and
            a['consent']==POLICY and a['used']==5 and a['budget']==LIMIT and a['max_fixes']==REPAIRS,'bridge mismatch')
    for k in range(1,6):
        msg=load(bridge.DATA/f'B2-slot-{k}.intent')
        old=job(msg['job'])
        record=load(S/(old.id+'.publish'))
        require(msg['slot']==record['slot']==k and msg['sha']==record['sha'] and
                msg==load(bridge.DATA/f'B2-job-{old.id}.intent') and
                load(bridge.DATA/f'B2-task-{k}.result')['outcome']=='SUBMITTED','slot drift')
        check_copy(old,old.archive,msg['sha'])
        if k<5:require(load(S/(old.id+'.closed'))['sha']==digest(read_safe(old.receipt)),'previous receipt')
        else:require(old.id==j.id,'wrong slot')
    require(digest(read_safe(job(s['previous_job']).receipt))==s['previous_sha'],'prior receipt drift')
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

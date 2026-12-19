"""User timer for B2. The healthy path uses only local status, metadata and GPU telemetry."""
import sys,os,json,fcntl,stat,time,subprocess,re,hashlib
from pathlib import Path
V=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V))
from b2_core import S,C,Q,P,E,STATUS,STOP,ETH,SID,job,load,read_safe,persist,digest,canonical,require,bridge
from probe import TRANSCRIPT

OPS='01a279a8-d22f-7993-9af9-89be8b4bd53b'
D=V/'ops/state'
UNIT='eth-collab-v2-b2.service'
WORKER='eth-collab-v2-ops.service'
MAIN_LOG=Path.home()/'.codex/sessions/2026/12/15'/('rollout-2026-12-15T18-11-14-'+SID+'.jsonl')
OPS_LOG=Path.home()/'.codex/sessions/2026/12/15'/('rollout-2026-12-15T20-23-58-'+OPS+'.jsonl')
ACTIVE={'PREPARING','SUBMITTED','CHECK','RECHECK','ALIGNED','RUNNING','RECEIVED','REPAIRING',
        'REVIEWING','NEEDS_REVISION','TRIAGE','CONSULTING'}
STILL=25*60
WINDOW=7200
MAX=3
DANGER=re.compile(r'(?i)(safety[_ ](?:halt|escalation|conflict|stop)|frozen|hardware (?:risk|danger|fault)|'
                  r'overheat|unauthorized|forbidden path|冻结|越权|篡改|硬件危险|安全冲突|真机|过热|'
                  r'process still active|execution state unresolved|integrity violation)')
MANUAL={'service stopped','stop requested','B2 stop requested','PLAN_COMPLETE','BUDGET_COMPLETE'}


def command(args):
    return subprocess.run(args,capture_output=True,text=True,timeout=12,check=True).stdout.strip()


def service_state():
    r=subprocess.run(['/usr/bin/systemctl','--user','show',UNIT,'-p','LoadState','-p','ActiveState','-p','SubState','-p','Result'],
                     capture_output=True,text=True,timeout=10)
    d=dict(x.split('=',1) for x in r.stdout.splitlines() if '=' in x)
    if d.get('LoadState')=='not-found':return 'missing'
    if r.returncode:return 'unknown'
    return d.get('ActiveState','unknown')


def gpu():
    try:
        rows=command(['/usr/bin/nvidia-smi','--query-gpu=name,utilization.gpu','--format=csv,noheader,nounits'])
        values=[int(line.rsplit(',',1)[1]) for line in rows.splitlines() if 'RTX 5080' in line]
        return max(values) if values and all(0<=x<=100 for x in values) else None
    except (ValueError,OSError,subprocess.SubprocessError):return None


def stamp(p):
    try:
        st=p.lstat()
        if stat.S_ISLNK(st.st_mode):raise ValueError('linked activity source')
        return [st.st_ino,st.st_mtime_ns,st.st_size]
    except FileNotFoundError:return None


def tree(path):
    # Walk only the current, trusted output root. Never follow directory links.
    forbidden={'EXP.1','EXP2','EXP-paper','champion_physx_v2','shuttle_physics_v2.json'}
    fd=os.open(E,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        for part in path.relative_to(E).parts:
            require(part not in forbidden and part not in ('.','..'),'forbidden output')
            try:new=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
            except FileNotFoundError:return None
            os.close(fd)
            fd=new
        stats=[]
        def collect(current,depth):
            require(depth<=16,'deep output tree')
            st=os.fstat(current)
            stats.append((st.st_ino,st.st_mtime_ns,st.st_size))
            with os.scandir(current) as entries:
                for x in entries:
                    if x.name in forbidden or x.is_symlink():continue
                    require(len(stats)<30000,'output tree too large')
                    if x.is_dir(follow_symlinks=False):
                        child=os.open(x.name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=current)
                        try:collect(child,depth+1)
                        finally:os.close(child)
                    elif x.is_file(follow_symlinks=False):
                        st=x.stat(follow_symlinks=False)
                        stats.append((st.st_ino,st.st_mtime_ns,st.st_size))
        collect(fd,0)
        return digest(canonical(sorted(stats)))
    finally:os.close(fd)


def progress(s,j):
    paths=[STATUS,S/'head.json',MAIN_LOG,TRANSCRIPT,j.pending,j.running,j.receipt,j.archive,
           j.source,P/'inbox',P/'in_progress',P/'done',C,Q,S]
    paths.extend(S/(s['request']+suffix+'.json') for suffix in ('-started','-completed','-error'))
    # Only the relay journal counts. Watchdog logging must never reset this timer.
    log=command(['/usr/bin/journalctl','--user','-u',UNIT,'-n','1','-q','--no-pager','-o','json','--output-fields=__CURSOR'])
    return digest(canonical(([stamp(p) for p in paths],tree(j.root),log)))


def protected(s,marker,receipt):
    reasons=[str((marker or {}).get('reason','')),str(s.get('last',''))]
    if any(reason in MANUAL or DANGER.search(reason) for reason in reasons):return True
    if receipt:
        if receipt.get('status')=='SAFETY_HALT':return True
        for x in (receipt,receipt.get('metrics'),receipt.get('last_json')):
            if not isinstance(x,dict):continue
            if x.get('forbidden_paths_and_weights_untouched') is False:return True
            if str(x.get('failure_class','')).upper() in {'HARDWARE','SAFETY','FROZEN','SECURITY','INTEGRITY','UNSAFE','SAFETY_HALT','UNAUTHORIZED'}:return True
            if any(x.get(k) is True for k in ('safety_conflict','safety_halt','frozen_zone_violation',
                    'forbidden_path_access','unauthorized_access','unauthorized_hardware_access',
                    'unauthorized_real_hardware','real_hardware_violation')):return True
        if receipt.get('status')!='DONE' and DANGER.search(str(receipt.get('reason',''))):return True
    return False


def decide(s,unit,marker,blocked,activity,util,last,now):
    phase=s['phase']
    sample={'at':now,'activity':activity,'gpu':util,'quiet_since':None}
    event=None
    if blocked or phase=='FINISHED' or s.get('remaining',0)<=0 and phase not in ACTIVE:
        return 'suppressed',None,sample
    if phase=='HALTED' or marker:
        event='halted'
    elif s.get('mode')!='ACTIVE' or phase not in ACTIVE:
        return 'inactive',None,sample
    elif unit in ('failed','inactive','missing'):
        event='service_exit'
    elif unit!='active' or activity is None or util is None or not 0<=util<5:
        return 'busy_or_unknown',None,sample
    else:
        continuous=(last.get('activity')==activity and last.get('quiet_since') is not None
                    and 0<=now-last.get('at',0)<=390)
        sample['quiet_since']=last['quiet_since'] if continuous else now
        if now-sample['quiet_since']<STILL:return 'observing',None,sample
        event='stalled'
    key=digest(canonical([event,s['job'],phase,s['updated_ns'],(marker or {}).get('when'),
                          activity if event=='stalled' else None]))
    return event,key,sample


def gate(ledger,key,now):
    if not key:return 'clear'
    if key in ledger.get('handled',[]):return 'already_handled'
    if sum(t>now-WINDOW for t in ledger.get('attempts',[]))>=MAX:return 'rate_limited'
    return 'eligible'


def sample():
    s=load(STATUS)
    require(s['eth']==ETH and s['codex']==SID and s['epoch']=='B2' and
            re.fullmatch(r'boot|[a-z]+-\d{1,2}-\d{1,3}',s['request']),'untrusted status')
    if s.get('mode')=='ADVISORY':
        # Deliberate retirement: no receipt scan, GPU query or wake of either session.
        return dict(at=time.time(),event='advisory',key=None,job=s['job'],
                    phase=s['phase'],unit=service_state(),updated_ns=s['updated_ns'])
    j=job(s['job'])
    stopped=any(os.path.lexists(x) for x in (*STOP,D/'DISABLE') if x!=S/'HALTED')
    marker=load(S/'HALTED') if os.path.lexists(S/'HALTED') else None
    if marker and marker.get('job')!=j.id:stopped=True
    receipt=None
    if j.receipt.exists():
        try:receipt=load(j.receipt)
        except (ValueError,OSError):
            # A broken receipt may require an operator. Never treat it as clearance to run.
            receipt=None
    blocked=stopped or protected(s,marker,receipt)
    unit=service_state()
    a=util=None
    if not blocked and not marker and s['phase'] in ACTIVE and unit=='active':
        util=gpu()
        try:a=progress(s,j)
        except (OSError,ValueError,subprocess.SubprocessError):a=None
    now=time.time()
    last=load(D/'sample.json') if (D/'sample.json').exists() else {}
    event,key,record=decide(s,unit,marker,blocked,a,util,last,now)
    record.update(event=event,key=key,job=j.id,phase=s['phase'],unit=unit,updated_ns=s['updated_ns'])
    return record


def main():
    os.umask(0o077)
    require(D.resolve()==D and D.stat().st_uid==os.getuid() and not D.stat().st_mode&0o077,'watchdog state path')
    fd=os.open(D/'check.lock',os.O_CREAT|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as guard_lock:
        fcntl.flock(guard_lock,fcntl.LOCK_EX)
        return run_locked(guard_lock)


def run_locked(guard_lock):
    rec=sample()
    ledger=load(D/'ledger.json') if (D/'ledger.json').exists() else {'attempts':[],'handled':[]}
    action=gate(ledger,rec['key'],rec['at'])
    rec.update(action=action)
    if sys.argv[1:]==['--status']:
        print(json.dumps(rec,ensure_ascii=False));return
    require(sys.argv[1:] in ([],['--dispatch']),'invalid command')
    persist(D/'sample.json',rec)
    if action!='eligible':return
    if not sys.argv[1:]:
        persist(D/'pending.json',rec)
        command(['/usr/bin/systemctl','--user','start','--no-block',WORKER])
        return
    pending=load(D/'pending.json')
    if pending['key']!=rec['key'] or rec['at']-pending['at']>120:return
    # The remote host may report an ongoing interactive turn as notLoaded.
    # Require the persisted ops lifecycle to be terminal as well.
    pre=subprocess.run(['/usr/bin/node',str(V/'ops/wake.js'),'--check'],timeout=45,capture_output=True,text=True)
    if pre.returncode:
        print('Operations session unavailable or busy, deferring',pre.returncode);return
    fresh=sample()
    if fresh['key']!=rec['key']:return
    ledger['attempts']=[t for t in ledger['attempts'] if t>fresh['at']-WINDOW]+[fresh['at']]
    ledger['handled']=(ledger['handled']+[rec['key']])[-128:]
    persist(D/'ledger.json',ledger)
    persist(D/'incident.json',dict(fresh,target=OPS))
    print('Reserved operations diagnosis',rec['key'],rec['event'],flush=True)
    child=subprocess.Popen(['/usr/bin/node',str(V/'ops/wake.js'),'--dispatch',rec['key']])
    guard_lock.close()
    code=child.wait()
    if code and not (D/(rec['key']+'.intent')).exists():
        # Safe to retry only when no turn/start request was attempted.
        with (D/'check.lock').open('r') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            ledger=load(D/'ledger.json')
            ledger['handled']=[k for k in ledger['handled'] if k!=rec['key']]
            persist(D/'ledger.json',ledger)
    if code:raise SystemExit(code)


if __name__=='__main__':main()

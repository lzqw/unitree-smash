"""One planned handover, preserving every counter and execution permission."""
import fcntl,sys,subprocess,os,time
from pathlib import Path
v=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(v))
import probe,install_sidecar as install
from b2_core import *
from events import Watch
D=v/'night'
unit='eth-collab-v2-b2.service'
def run(*args):
    return subprocess.check_output(args,text=True,cwd=v,timeout=30).strip()
def run_transfer():
    os.umask(0o077)
    fd=os.open(D/'transfer.lock',os.O_RDWR|os.O_NOFOLLOW)
    fcntl.flock(fd,fcntl.LOCK_EX)
    checkdirs()
    s=ready()
    require(not (D/'activated.json').exists() and not (D/'snapshot.json').exists(),'already attempted')
    require(s['phase'] in ('CHECK','ALIGNED','RUNNING','RECHECK') and s['job']=='ETH-20261215-T02-v3'
          and s['used']==2 and s['budget']==20 and s['n']==0,'not safe for transfer')
    j=job(s['job'])
    check_copy(j,j.running,s['sha'])
    require(not j.receipt.exists() and not j.archive.exists() and not j.pending.exists(),'receipt appeared')
    require(not qpath(j,'q',1).exists() and not qpath(j,'pause',0).exists(),'question pending')
    require((S/(j.id+'.start')).exists()==s['started'],'grant mismatch')
    require(load(S/(j.id+'-task0.json'))['outcome']=='SUBMITTED','submission')
    head=load(S/'head.json')
    require(head['thread']==SID and head['turn']==load(S/(j.id+'.publish'))['signed']['turn'],'changed controller')
    st=parse(run('/usr/bin/node',str(v/'main_rpc.js')).encode())
    require(st['id']==SID and st['status']['type'] in ('idle','notLoaded'),'Codex busy')
    command=run('systemctl','--user','show',unit,'-p','ExecStart','--value')
    require(str(v/'cycle_relay.py')+' ;' in command,'unexpected service')
    for n in ('bridge.py','sidecar.json','cycle_relay.py','b2_core.py','tests/test_b2.py'):
        require(read_safe(v/n)==read_safe(D/'before'/Path(n).name),'modified '+n)
    require((D/'tests.log').read_text().strip().endswith('OK'),'staging tests')
    require(s==load(STATUS) and not j.receipt.exists(),'state drift')
    once(D/'snapshot.json',s)
    once(D/'head.json',head)
    print('CHECKPOINT',s['phase'],j.id,flush=True)
    run('systemctl','--user','stop',unit)
    marker=load(S/'HALTED')
    require(marker['reason']=='service stopped' and marker['phase']==s['phase'] and marker['job']==j.id
            and load(STATUS)['last']=='service stopped','unexpected stop')
    os.rename(S/'HALTED',D/'planned-stop.json')
    os.rename(STATUS,D/'planned-stop-state.json')
    persist(STATUS,s)
    guard()
    for n in ('cycle_relay.py','b2_core.py','bridge.py','sidecar.json','tests/test_b2.py'):
        p=v/n
        install.replace(p,read_safe(D/'stage'/p.name),read_safe(p),0o600)
    with Watch([bridge.DATA]) as w:
        install.install(True)
        end=time.monotonic()+45
        while time.monotonic()<end:
            try:
                a=probe.query('status')
                if a.get('night')==digest(read_safe(v/'NIGHT_20261215.md')):break
            except OSError:pass
            w.read(min(1,max(0,end-time.monotonic())))
        else:raise RuntimeError('sidecar reload pending')
        require(a['used']==s['used'] and a['budget']==50 and a['max_fixes']==5 and a['eligible']
                and a['mode']=='SWITCH_ONLY','sidecar state mismatch')
    print('BRIDGE READY',a['used'],a['budget'],a['max_fixes'],flush=True)
    run('systemd-run','--user','--collect','--unit='+unit,'--service-type=exec','--working-directory='+str(v),
        '--property=UMask=0077','--property=Restart=no','--property=NoNewPrivileges=yes',
        '--property=RestrictAddressFamilies=AF_UNIX','/usr/bin/python3','-IB',str(v/'cycle_relay.py'),'--night-resume')
    with Watch([S,D]) as w:
        end=time.monotonic()+55
        while not (D/'codex.json').exists() and not (S/'HALTED').exists() and time.monotonic()<end:
            w.read(max(0,end-time.monotonic()))
    final=load(STATUS)
    print(final,flush=True)
    require(final['mode']=='ACTIVE' and final['budget']==50 and final['max_fixes']==5 and final['used']==2,'migration failed')
    if (D/'codex.json').exists():print(load(D/'codex.json'),flush=True)
if __name__=='__main__':run_transfer()

"""B1 one-shot controller. Never runs code from proposals, messages or receipts."""
import sys, select, selectors, signal, fcntl, subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import probe, jsonschema
from live_core import *
from events import Watch
from policy import dialogue

STATUS=S/'status.json'
LIMITS={'PREPARING':7300,'SUBMITTED':600,'CHECK':3600,'RECHECK':1800,
        'ALIGNED':900,'RUNNING':14400,'PAUSED':1200,'RECEIVED':180}
PROPOSAL=C/'proposal.json'


def notify(reason):
    print(reason,flush=True)
    try:
        subprocess.run(['/usr/bin/notify-send','ETH collab_v2 • B1',reason[:200]],
                       timeout=4,capture_output=True)
    except (OSError,subprocess.TimeoutExpired):
        pass


def external(mode,info):
    guard()
    data=canonical(dict(info,mode=mode,job_id=JOB,epoch='B1'))
    require(len(data)<=65536,'review input too large')
    run=subprocess.run(['/usr/bin/node',str(V/'target.js'),mode],input=data,
                       cwd=V,capture_output=True,timeout=355)
    require(run.returncode==0,'Codex turn failed or uncertain: '+mode)
    guard()
    head=load(S/'head.json')
    require(head['mode']==mode and head['thread']==SID and head['status']=='completed'
            and head['actions']==0,'unexpected reviewer state')
    return load(S/(mode+'-response.json'))


def review(mode,info,echo):
    ans=external(mode,info)
    kind='decision' if mode=='decision' else 'answer'
    jsonschema.Draft202012Validator(load(V/(kind+'.schema.json'))).validate(ans)
    require(ans['job_id']==JOB and all(ans[k]==info[k] for k in echo),'review binding')
    require(all(words(ans[k],8192) for k in EVIDENCE),'review evidence')
    return ans


def match(x,expected,extra):
    require(set(x)==set(expected)|set(extra) and all(type(x[k]) is type(v)
        and x[k]==v for k,v in expected.items()),'wrong event binding')
    for k in ('method','site','question','evidence'):
        if k in extra: require(words(x[k]),'missing '+k)


def onlyjob():
    for d in (P/'inbox',P/'in_progress'):
        require(all(x.name==TASK for x in d.glob('*.task.md')),'unexpected task')


def artifacts(r):
    items=r['artifacts']
    require(type(items) is list and 0<len(items)<=64,'invalid artifacts')
    root=E/'runs/next_l41/T02'
    events=False
    for name in items:
        path=Path(name)
        rel=path.relative_to(root)
        require(len(rel.parts)>=2 and '..' not in rel.parts and str(path)==name
                and 'shuttle_physics_v2.json' not in rel.parts,'artifact outside batch')
        cur=E
        for part in path.relative_to(E).parts:
            cur=cur/part
            st=cur.lstat()
            require(not stat.S_ISLNK(st.st_mode) and st.st_uid==os.getuid(),'artifact link or owner')
        require(stat.S_ISREG(st.st_mode) and st.st_nlink==1,'artifact file type')
        events |= path.name=='term_events.jsonl'
    require(events,'event file missing')


class Relay:
    def __init__(self,sock):
        self.sock=sock
        self.s=dict(mode='ACTIVE',phase='PREPARING',job=JOB,consent=CONSENT,n=0,
                    published=False,started=False,paused=False,budget=1,remaining=1,
                    sha=None,prev=None,proposal=None,epoch='B1',eth=ETH,codex=SID)

    def save(self,phase,last,**changes):
        self.s.update(changes,phase=phase,last=last,updated_ns=time.time_ns())
        self.deadline=time.monotonic()+LIMITS.get(phase,400)
        persist(STATUS,self.s)
        print(phase,last,flush=True)

    def send(self,op,**params):
        guard()
        self.sock.sendall(bridge.encode(dict(op=op,job=JOB,**params)))
        result=parse(self.sock.recv(16384))
        if op=='arm':
            require(result==dict(mode='ACTIVE',job=JOB,consent=CONSENT),'arm rejected')
        else:
            once(S/(op+str(self.s['n'])+'-transport.json'),result)
            require(result.get('outcome')=='SUBMITTED','unknown submission, no retry')

    def arm(self):
        guard()
        checkdirs()
        onlyjob()
        require(not any(os.path.lexists(p) for p in (STATUS,P/SOURCE,PENDING,RUNNING,ARCHIVE,
                RECEIPT,S/'publish.intent',S/'start-intent.json')),'stale or existing job')
        require(not any(Q.iterdir()) and not any(C.iterdir()),'stale control')
        head=load(S/'head.json')
        require(head['mode']=='ack' and head['status']=='completed' and head['thread']==SID
                and head['turn']==load(S/'codex_ack.json')['turn'],'wrong head')
        state=probe.query('status')
        require(state['mode']=='SWITCH_ONLY' and state['eligible'] and state['switched']
                and not state['task_used'] and state['consent']==CONSENT,'bridge preflight')
        self.send('arm',consent=CONSENT)
        self.save('PREPARING','ARMED')

    def prepare(self):
        require(not any(os.path.lexists(p) for p in (PENDING,RUNNING,ARCHIVE,RECEIPT)),
                'unapproved prepublication')
        if not (S/'start-completed.json').exists():return
        # The controller writes head atomically only after the start turn has completed.
        head=load(S/'head.json')
        if head['mode']=='ack':return
        require(head==load(S/'start-completed.json') and head['thread']==SID
                and head['turn']==load(S/'start-started.json')['turn']
                and head['mode']=='start' and head['status']=='completed','invalid handoff')
        require(PROPOSAL.exists(),'controller ended without sealed proposal')
        x=load(PROPOSAL)
        sha=x['task_sha256']
        match(x,dict(packet(self.s),task_sha256=sha),('method','site'))
        body=check_card(sha)
        require(self.s['remaining']==1 and not self.s['published'],'budget exhausted')
        fd=os.open(P/'inbox',os.O_DIRECTORY|os.O_NOFOLLOW|os.O_RDONLY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            onlyjob()
            require(not any(os.path.lexists(p) for p in (PENDING,RUNNING,ARCHIVE,RECEIPT)),
                    'claim conflict')
            once(S/'publish.intent',dict(sha=sha,job=JOB,when=time.time_ns()))
            publish(PENDING,body,attributes(sha))
            check_copy(PENDING,sha)
            self.save('SUBMITTED','PUBLISHED',remaining=0,published=True,sha=sha,prev=sha,
                      proposal=sha,seal=digest(read_safe(PROPOSAL)))
        finally:os.close(fd)
        self.send('task')

    def consult(self,p):
        s=self.s
        raw=read_safe(p)
        q=parse(raw)
        n=s['n']+1
        match(q,dict(packet(s),round=n),('method','site','event','question'))
        phase,r,last=dialogue('RUNNING' if s['phase']=='PAUSED' else s['phase'],s['n'],
                            q['event'],valid=True,started=s['started'],paused=s['paused'])
        require(phase=='CONSULTING' and r==n and n<=3,'invalid consultation')
        info=dict(round=n,task_sha256=s['sha'],proposal_sha256=s['proposal'],
                  question_sha256=digest(raw),epoch='B1')
        echo=list(info)
        info.update(challenge=q,card=check_card(s['sha']).decode()[:12000],codex=load(PROPOSAL))
        if n>1:info['previous_answer']=load(qpath('a',n-1))
        if s['paused']:info['pause']=load(C/f'pause{n-1}.json') if (C/f'pause{n-1}.json').exists() else 'paused'
        self.save(phase,last,n=n,prev=digest(raw))
        ans=review('answer'+str(n),info,echo)
        guard()
        require(words(ans['response'],8192) and read_safe(p)==raw and not RECEIPT.exists(),
                'answer invalid or question changed')
        check_copy(RUNNING,s['sha'])
        once(qpath('a',n),ans)
        phase,_,last=dialogue('CONSULTING',n,ans['resolution'],valid=True,
                              started=s['started'],paused=s['paused'])
        if phase!='RECHECK':
            self.send('reply',round=n)
            raise ValueError('expert requested '+ans['resolution'])
        self.save(phase,last,prev=digest(read_safe(qpath('a',n))))
        self.send('reply',round=n)

    def finish(self):
        s=self.s
        raw=read_safe(RECEIPT)
        r=parse(raw)
        require(set(r)=={'job_id','status','exit_code','last_json','metrics','artifacts','reason'}
                and r['job_id']==JOB,'receipt format')
        require(r['status']!='BLOCKED','ETH BLOCKED — see receipt')
        require(r['status']=='DONE' and type(r['exit_code']) is int and r['exit_code']==0
                and type(r['last_json']) is dict and r['last_json'] and type(r['metrics']) is dict
                and r['metrics'] and type(r['reason']) is str,'invalid result')
        require(s['started'] and not s['paused'] and s['phase'] in ('RUNNING','RECEIVED'),
                'unauthorized receipt')
        if s['phase']=='RUNNING':
            self.save('RECEIVED','WAIT_ARCHIVE',receipt=digest(raw))
        require(s['receipt']==digest(raw),'receipt changed')
        if not ARCHIVE.exists():return
        require(not RUNNING.exists() and not PENDING.exists(),'archive conflict')
        check_copy(ARCHIVE,s['sha'])
        artifacts(r)
        self.save('REVIEW','ONE_READ_ONLY_REVIEW')
        a=review('decision',dict(receipt_sha256=digest(raw),receipt=r,
                 criteria=check_card(s['sha']).decode()[:12000]),['receipt_sha256'])
        guard()
        check_copy(ARCHIVE,s['sha'])
        artifacts(r)
        require(a['verdict']=='PASS' and a['next_id'] is None and read_safe(RECEIPT)==raw,
                'review requires user decision')
        self.save('FINISHED','LIMIT_REACHED',mode='DISARMED')

    def tick(self):
        guard()
        checkdirs()
        onlyjob()
        s=self.s
        if (S/'handoff-failed').exists():raise ValueError('handoff failed or uncertain')
        if s['phase']=='PREPARING':return self.prepare()
        require(digest(read_safe(PROPOSAL))==s['seal'],'proposal seal changed')
        if RECEIPT.exists():return self.finish()
        require(not ARCHIVE.exists() and s['phase']!='RECEIVED','missing receipt')
        if s['phase']=='SUBMITTED':
            if PENDING.exists():return
            check_copy(RUNNING,s['sha'])
            self.save('CHECK','CLAIMED')
        require(not PENDING.exists(),'duplicate task')
        check_copy(RUNNING,s['sha'])
        n=s['n']
        v=qpath('v',n)
        go=C/f'go{n}.json'
        pause=C/f'pause{n}.json'
        if n<3 and qpath('q',n+1).exists():
            require(not go.exists() or s['phase']=='PAUSED','competing request')
            return self.consult(qpath('q',n+1))
        if s['phase'] in ('CHECK','RECHECK') and v.exists():
            if n:require(digest(read_safe(qpath('a',n)))==s['prev'],'stale answer')
            raw=read_safe(v)
            match(parse(raw),dict(packet(s),event='AGREE',proposal_sha256=s['proposal']),('method','site'))
            self.save('ALIGNED','RECORD_ALIGNMENT',prev=digest(raw))
        if s['phase']=='ALIGNED' and go.exists():
            match(load(go),dict(packet(s),event='GO'),())
            require(digest(read_safe(v))==s['prev'],'agreement changed')
            phase,_,last=dialogue('ALIGNED',n,'GO',valid=True,dual=True,both=True,
                                  started=s['started'],paused=s['paused'])
            require(phase=='RUNNING' and not RECEIPT.exists(),'no execution grant')
            intent='execution.intent' if not s['started'] else f'continue{n}.intent'
            once(S/intent,dict(packet(s),permission=last))
            guard()
            self.save(phase,last,started=True,paused=False,prev=digest(read_safe(go)))
        if s['phase']=='RUNNING' and pause.exists():
            raw=read_safe(pause)
            match(parse(raw),packet(s),('evidence',))
            self.save('PAUSED','SAFE_PAUSE',paused=True,prev=digest(raw))


def main():
    os.umask(0o077)
    fd=os.open(S/'relay.lock',os.O_CREAT|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(not STATUS.exists(),'B1 already attempted. Never replay.')
    def stop(*args):raise RuntimeError('service stopped')
    signal.signal(signal.SIGTERM,stop)
    r=Relay(None)
    try:
        dirs=[P/'inbox',P/'in_progress',P/'done',S,C,Q,V/'control']
        with Watch(dirs) as watch, probe.connect() as sock:
            r.sock=sock
            r.arm()
            watch.selector.register(sock,selectors.EVENT_READ)
            while r.s['phase']!='FINISHED':
                remaining=r.deadline-time.monotonic()
                require(remaining>0,'phase timeout')
                events=watch.read(remaining)
                require(not select.select([sock],[],[],0)[0],'bridge lost')
                require(time.monotonic()<r.deadline,'phase timeout')
                if any((d!=S or name in {'head.json','handoff-failed','HALTED'})
                       and not name.startswith(('.B1-','.state-')) for d,name,*_ in events):
                    r.tick()
        notify('T02 验收通过，本轮 1 单额度已用完，已停止。')
    except BaseException as exc:
        reason=str(exc)[:160] if type(exc) in (ValueError,RuntimeError) else type(exc).__name__
        persist(S/'HALTED',dict(reason=reason,phase=r.s['phase'],when=time.time_ns()))
        r.save('HALTED',reason,mode='DISARMED')
        notify('B1 已熔断，请核对现场，禁止重试。'+reason)
        raise SystemExit(1)


if __name__=='__main__':main()

"""B2 offline tests. All queues and calls are replaced before constructing the relay."""
import tempfile,sys,unittest
from pathlib import Path
from unittest.mock import Mock,patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cycle_relay as r,b2_core as core,bridge


class Case(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=ROOT,prefix='.b2-test-')
        self.addCleanup(temp.cleanup)
        e=Path(temp.name)
        p=e/'plan'
        v=p/'collab'
        c=v/'control'
        q=v/'consult'
        s=v/'state'
        for d in [s,c,q,p/'inbox',p/'done',p/'in_progress']:d.mkdir(parents=True)
        paths=dict(E=e,P=p,V=v,S=s,C=c,Q=q,STATUS=s/'status.json',STOP=(c/'STOP',s/'HALTED'))
        for m in [patch.multiple(core,**paths),patch.multiple(r,**paths,checkdirs=Mock()),
                  patch.object(r.b1,'check_copy'),patch.object(r,'call_node',side_effect=AssertionError('daemon forbidden'))]:
            m.start();self.addCleanup(m.stop)
        r.once(s/'head.json',{'turn':'fake'})
        self.sock=Mock()
        self.sock.recv.return_value=r.canonical(dict(outcome='SUBMITTED'))
        self.x=r.Cycle(self.sock)
        self.s=self.x.s
        self.x.invoke=Mock(side_effect=self.fake)
        self.code=3
        self.x.propose(self.make(r.FIRST))

    def make(self,name):
        j=r.job(name)
        body=(j.id+' '+r.ETH+' 动机 假设 风险 验收 INBOX_PROTOCOL.md PROTOCOL_B2.md b2_partner.py T01 R7 8 1310 term_events.jsonl\n```bash\n:\n```\n').encode()
        r.publish(j.source,body)
        return f'B2_READY {name} {r.digest(body)}'

    def fake(self,kind,prompt,phase):
        if kind=='answer':return 'answer\nB2_CLARIFY'
        if kind=='review':return 'B2_COMPLETE'
        if kind=='triage':return 'B2_REPAIR'
        if kind=='repair':return self.make(self.s['expected'])
        self.assertEqual(kind,'advance')
        num=self.code
        self.code+=1
        code='T%02d'%(3+(num-3)%27)
        return self.make('ETH-20261215-'+code+'-v'+str(self.s['versions'].get(code,0)+1))

    def claim(self):
        j=r.job(self.s['job'])
        self.assertEqual(self.s['phase'],'SUBMITTED')
        j.pending.rename(j.running)
        self.x.tick()
        self.assertEqual(self.s['phase'],'CHECK')
        return j

    def start(self,j):
        n=self.s['n']
        r.once(r.qpath(j,'v',n),dict(r.packet(self.s),event='AGREE',proposal_sha256=self.s['sha'],
               method='method proof',site='site proof'))
        self.x.tick()
        self.assertEqual(self.s['phase'],'ALIGNED')
        r.once(r.qpath(j,'go',n),dict(r.packet(self.s),event='GO'))
        self.x.tick()
        self.assertEqual(self.s['phase'],'RUNNING')

    def close(self,j,kind='TEST'):
        ok=kind=='DONE'
        files=[]
        if ok:
            j.root.mkdir(parents=True)
            f=j.root/'term_events.jsonl'
            f.touch()
            files=[str(f)]
        r.once(j.receipt,dict(job_id=j.id,status='DONE' if ok else 'BLOCKED',exit_code=0 if ok else 1,
              metrics=dict(failure_class=kind,process_stopped=True,safe_to_retry=True,safety_conflict=False),
              last_json={'result':1} if ok else None,artifacts=files,reason='' if ok else 'offline failure'))
        self.x.tick()
        self.assertEqual(self.s['phase'],'RECEIVED')
        j.running.rename(j.archive)
        self.x.tick()

    def test_repair_limit(self):
        for expected in (2,3,4,5):
            j=self.claim();self.start(j);self.close(j)
            self.assertEqual(self.s['fix'],expected)
            self.assertEqual(self.s['job'],r.next_version(j))
        j=self.claim();self.start(j)
        with self.assertRaisesRegex(ValueError,'fifth automatic repair failed'):self.close(j)
        self.assertEqual(self.x.invoke.call_count,4)
        self.assertEqual(self.s['used'],5)

    def test_next_and_reset(self):
        j=self.claim();self.start(j);self.close(j,'DONE')
        self.assertEqual(self.s['fix'],0)
        for n,k in enumerate(['CODE','CONFIG','PARAMETER','BUG','TEST'],1):
            j=self.claim();self.close(j,k)
            self.assertEqual(self.s['fix'],n)
            self.assertEqual(self.s['job'],r.next_version(j))
        with self.assertRaisesRegex(ValueError,'fifth automatic repair failed'):self.close(self.claim())

    def test_budget(self):
        for i in range(50):
            j=self.claim();self.start(j);self.close(j,'DONE')
            self.assertEqual(self.s['remaining'],max(0,48-i))
        self.assertEqual(self.s['phase'],'FINISHED')
        self.assertEqual(self.s['mode'],'DISARMED')
        self.assertEqual(self.sock.sendall.call_count,50)
        with self.assertRaisesRegex(ValueError,'budget'):r.expected(self.s,r.job('ETH-20261215-T29-v1'))

    def test_safety(self):
        for f in ('SAFETY','FROZEN','HARDWARE','INTEGRITY'):
            self.assertEqual(r.classify(dict(metrics={'failure_class':f},reason='conflict',status='BLOCKED')),'SAFETY')
        j=self.claim()
        with self.assertRaisesRegex(ValueError,'safety escalation'):self.close(j,'HARDWARE')
        self.assertFalse(self.x.invoke.called)

    def test_legacy_triage(self):
        self.close(self.claim(),'UNSPECIFIED')
        self.assertEqual([a.args[0] for a in self.x.invoke.call_args_list],['triage','repair'])

    def test_stop(self):
        (r.C/'STOP').touch()
        with self.assertRaises(ValueError):r.guard()

    def test_copy_drift(self):
        j=self.claim()
        j.running.write_bytes(b'changed')
        with self.assertRaises(ValueError):self.x.tick()

    def test_duplicate(self):
        j=self.claim()
        with self.assertRaises(ValueError):r.expected(self.s,j)
        with self.assertRaises(ValueError):r.job('ETH-20261215-T02-v1')
        with self.assertRaises(ValueError):r.job('../outside')

    def test_consult_pause(self):
        j=self.claim();self.start(j)
        r.once(r.qpath(j,'pause',0),dict(r.packet(self.s),evidence='safe pause'))
        self.x.tick()
        self.assertEqual(self.s['phase'],'PAUSED')
        r.once(r.qpath(j,'q',1),dict(r.packet(self.s),round=1,event='CHALLENGE',question='why?',method='abc',site='def'))
        self.x.tick()
        self.assertEqual(self.s['phase'],'RECHECK')
        self.start(j)
        self.assertEqual(self.s['last'],'CONTINUE_SAME_RUN')

    def test_bridge(self):
        with patch.object(bridge,'invoke',return_value=({'exit_code':0},b'')):
            for n in range(1,51):
                m=dict(op='task',job=f'ETH-20261215-T{2+(n-1)%29:02d}-v{(n-1)//29+2}',sha='a'*64,slot=n)
                self.assertIn('error',bridge.deliver(r.S,dict(m,prompt='unsolicited')))
                self.assertEqual(bridge.deliver(r.S,m)['outcome'],'SUBMITTED')
                self.assertIn('error',bridge.deliver(r.S,m))
                a=dict(m,round=1,op='reply')
                self.assertEqual(bridge.deliver(r.S,a)['outcome'],'SUBMITTED')
                self.assertIn('error',bridge.deliver(r.S,a))
            self.assertIn('error',bridge.deliver(r.S,dict(m,slot=51,job='ETH-20261215-T24-v1')))


if __name__=='__main__':unittest.main()

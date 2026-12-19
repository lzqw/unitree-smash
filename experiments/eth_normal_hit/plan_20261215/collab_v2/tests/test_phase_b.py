"""No daemon, GPU, real queue or app. Exercise B1 with a private filesystem."""
import tempfile,sys,unittest
from pathlib import Path
from unittest.mock import patch,Mock
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import production as b,live_core as core


class Case(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT,prefix='.b-test-')
        self.addCleanup(tmp.cleanup)
        e=Path(tmp.name)
        p=e/'plan'
        v=p/'collab'
        s=v/'state'
        c=v/'control'
        q=v/'consult'
        for d in (s,c,q,p/'inbox',p/'in_progress',p/'done'):d.mkdir(parents=True)
        for n in ('answer.schema.json','decision.schema.json'):(v/n).write_bytes((ROOT/n).read_bytes())
        paths=dict(E=e,P=p,V=v,S=s,C=c,Q=q,STOP=(c/'STOP',s/'HALTED'),PENDING=p/'inbox'/b.TASK,
                   RUNNING=p/'in_progress'/b.TASK,ARCHIVE=p/'done'/b.TASK,RECEIPT=p/'done'/b.DONE)
        mocks=[patch.multiple(core,**paths),patch.multiple(b,**paths,PROPOSAL=c/'proposal.json',
               STATUS=s/'status.json',checkdirs=Mock(),external=Mock(side_effect=self.fake)),
               patch.object(b.probe,'query',return_value=dict(eligible=True,mode='SWITCH_ONLY',
               switched=True,task_used=False,consent=b.CONSENT))]
        for m in mocks:m.start();self.addCleanup(m.stop)
        b.once(s/'head.json',dict(mode='ack',thread=b.SID,turn='t',status='completed'))
        b.once(s/'codex_ack.json',dict(turn='t'))
        self.sock=Mock()
        self.sock.recv.return_value=b.canonical(dict(mode='ACTIVE',job=b.JOB,consent=b.CONSENT))
        self.r=b.Relay(self.sock)
        self.r.arm()
        self.sock.recv.return_value=b.canonical(dict(outcome='SUBMITTED'))
        self.s=self.r.s
        self.body=(b.JOB+' '+b.ETH+' T01 R7 LIVE 动机 假设 风险 验收 8 1310 term_events.jsonl INBOX_PROTOCOL.md\n```bash\n:\n```\n').encode()
        self.proof=dict(method='method verified',site='site verified')
        b.publish(p/b.SOURCE,self.body)
        b.once(b.PROPOSAL,dict(b.packet(self.s),task_sha256=b.digest(self.body),**self.proof))
        b.once(s/'start-started.json',dict(turn='x'))
        head=dict(turn='x',mode='start',thread=b.SID,status='completed')
        b.once(s/'start-completed.json',head)
        b.persist(s/'head.json',head)
    def fake(self,mode,info):
        o=dict(job_id=b.JOB,**{k:'evidence supplied' for k in b.EVIDENCE})
        if mode=='decision':return dict(o,receipt_sha256=info['receipt_sha256'],verdict='PASS',next_id=None)
        return dict(o,**{k:info[k] for k in ('round','task_sha256','epoch','question_sha256','proposal_sha256')},
                    response='verified',resolution='CLARIFY')
    def claim(self):
        self.r.tick()
        self.r.tick()
        self.assertEqual(self.s['remaining'],0)
        self.assertEqual(self.sock.sendall.call_count,2)
        b.PENDING.rename(b.RUNNING)
        self.r.tick()
        self.assertEqual(self.s['phase'],'CHECK')
    def ask(self):
        k=self.s['n']+1
        b.once(b.qpath('q',k),dict(b.packet(self.s),round=k,event='CHALLENGE',question='evidence?',**self.proof))
        self.r.tick()
        self.assertEqual(self.s['phase'],'RECHECK')
    def agree(self):
        k=self.s['n']
        b.once(b.qpath('v',k),dict(b.packet(self.s),event='AGREE',proposal_sha256=self.s['proposal'],**self.proof))
        self.r.tick()
        self.assertEqual(self.s['phase'],'ALIGNED')
        b.once(b.C/f'go{k}.json',dict(b.packet(self.s),event='GO'))
        self.r.tick()
        self.assertEqual(self.s['phase'],'RUNNING')
    def test_e2e(self):
        self.claim();self.ask();self.agree()
        self.assertEqual(self.s['last'],'START_ONCE')
        b.once(b.C/'pause1.json',dict(b.packet(self.s),evidence='pause proof'))
        self.r.tick();self.ask();self.agree()
        self.assertEqual(self.s['last'],'CONTINUE_SAME_RUN')
        f=b.E/'runs/next_l41/T02/own/term_events.jsonl'
        f.parent.mkdir(parents=True)
        f.write_text('{"example":1}\n')
        b.once(b.RECEIPT,dict(job_id=b.JOB,status='DONE',exit_code=0,last_json={'num':1},
               metrics={'n':1},artifacts=[str(f)],reason=''))
        self.r.tick()
        self.assertEqual(self.s['phase'],'RECEIVED')
        b.RUNNING.rename(b.ARCHIVE)
        self.r.tick()
        self.assertEqual(self.s['phase'],'FINISHED')
        self.assertEqual(self.s['mode'],'DISARMED')
        self.assertEqual(b.external.call_count,3)
    def test_no_early_run(self):
        self.claim()
        b.once(b.C/'go0.json',dict(b.packet(self.s),event='GO'))
        self.r.tick()
        self.assertFalse(self.s['started'])
        with self.assertRaises(FileExistsError):b.once(b.C/'go0.json',{})
    def test_sha(self):
        (b.P/b.SOURCE).write_bytes(self.body+b'changed')
        with self.assertRaises(ValueError):self.r.tick()
        self.assertFalse(b.PENDING.exists())
    def test_drift(self):
        self.claim()
        b.RUNNING.write_bytes(b'changed')
        with self.assertRaises(ValueError):self.r.tick()
    def test_no_retry_unknown(self):
        self.sock.recv.return_value=b.canonical(dict(outcome='UNKNOWN'))
        with self.assertRaises(ValueError):self.r.tick()
        self.assertEqual(self.s['remaining'],0)
        self.assertTrue((b.S/'publish.intent').is_file())
        self.r.tick()
        self.assertEqual(self.sock.sendall.call_count,2)
    def test_denied(self):
        self.claim()
        b.once(b.RECEIPT,dict(job_id=b.JOB,status='BLOCKED',exit_code=None,last_json=None,
               metrics={},artifacts=[],reason='stop'))
        with self.assertRaisesRegex(ValueError,'BLOCKED'):self.r.tick()
        self.assertFalse(b.external.called)
    def test_limit(self):
        self.claim()
        for _ in range(3):self.ask()
        with self.assertRaises(ValueError):self.ask()
        self.assertEqual(b.external.call_count,3)
    def test_stop(self):
        (b.C/'STOP').touch()
        with self.assertRaises(ValueError):self.r.tick()
        self.assertFalse(b.PENDING.exists())
    def test_duplicate(self):
        self.claim()
        b.PENDING.write_bytes(self.body)
        with self.assertRaises(ValueError):self.r.tick()
    def test_previous(self):
        self.claim()
        b.once(b.qpath('q',1),dict(b.packet(self.s),round=1,event='CHALLENGE',previous_sha256='0'*64,
               question='problem',**self.proof))
        with self.assertRaises(ValueError):self.r.tick()
        self.assertFalse(b.external.called)


if __name__=='__main__':unittest.main()

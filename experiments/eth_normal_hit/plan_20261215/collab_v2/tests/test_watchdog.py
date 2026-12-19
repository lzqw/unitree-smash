import sys,tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
V=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(V/'ops'),str(V)]
import watchdog as w
import relay,b2_core as b

class Policy(unittest.TestCase):
    def setUp(self):
        self.s=dict(phase='RUNNING',job='ETH-20261215-T06-v3',mode='ACTIVE',updated_ns=123,remaining=45)
    def event(self,n,prev=None,gpu=0,a='log1',unit='active',marker=None):
        return w.decide(self.s,unit,marker,False,a,gpu,prev or {},n)
    def test_threshold(self):
        last=None
        for n in range(0,1500,300):
            k,key,last=self.event(n,last,gpu=4)
            self.assertIsNone(key)
        self.assertEqual(self.event(1500,last,gpu=4)[0],'stalled')
        self.assertIsNone(self.event(1499,last)[1])
    def test_resets(self):
        prev={'at':1200,'activity':'log1','quiet_since':0}
        for changes in [dict(gpu=5),dict(gpu=None),dict(a='changed'),dict(a=None),dict(unit='unknown')]:
            self.assertIsNone(self.event(1501,prev,**changes)[1])
        self.assertIsNone(self.event(2000,prev)[1])
    def test_abnormal_exit(self):
        for name in ('failed','inactive','missing'):
            self.assertEqual(self.event(0,unit=name,gpu=100)[0],'service_exit')
    def test_halted(self):
        self.s.update(phase='HALTED',mode='DISARMED')
        self.assertEqual(self.event(0,marker={'reason':'file_policy'})[0],'halted')
        self.assertFalse(w.protected(self.s,{'reason':'file_policy'},None))
    def test_suppress(self):
        self.s.update(phase='FINISHED')
        self.assertIsNone(self.event(0,unit='missing')[1])
        for reason in ['service stopped','hardware fault','Codex reported safety conflict','冻结区篡改']:
            self.assertTrue(w.protected(self.s,{'reason':reason},None))
        for m in ({'safety_conflict':True},{'failure_class':'HARDWARE'},
                  {'forbidden_paths_and_weights_untouched':False},{'failure_class':'FROZEN'}):
            self.assertTrue(w.protected(self.s,None,{'metrics':m}))
        self.assertTrue(w.protected(self.s,None,{'status':'SAFETY_HALT'}))
        self.assertFalse(w.protected(self.s,None,{'status':'DONE','reason':'fall and BMS','metrics':{'safe_to_retry':False}}))
        self.assertIsNone(w.decide(self.s,'failed',{},True,None,None,{},100)[1])
    def test_limit(self):
        ledger=dict(attempts=[10,800,950],handled=['a','b','c'])
        self.assertEqual(w.gate(ledger,'c',8000),'already_handled')
        self.assertEqual(w.gate(ledger,'d',7209),'rate_limited')
        self.assertEqual(w.gate(ledger,'d',7210),'eligible')
        self.assertEqual(w.gate(ledger,None,30),'clear')
    def test_healthy_no_wake(self):
        with tempfile.TemporaryDirectory(dir=V/'ops') as tmp,patch.object(w,'D',Path(tmp)),patch.object(w,'sample',return_value=dict(key=None,at=10)),patch.object(w,'command') as ctl,patch.object(w.subprocess,'Popen') as child,patch.object(sys,'argv',['watchdog']):
            w.main()
            ctl.assert_not_called();child.assert_not_called()
    def test_exit_schedules_only_ops(self):
        with tempfile.TemporaryDirectory(dir=V/'ops') as tmp,patch.object(w,'D',Path(tmp)),patch.object(w,'sample',return_value=dict(key='a'*64,at=10)),patch.object(w,'command') as ctl,patch.object(sys,'argv',['watchdog']):
            w.main()
            ctl.assert_called_once_with(['/usr/bin/systemctl','--user','start','--no-block','eth-collab-v2-ops.service'])

    def test_dispatch_once_then_throttle(self):
        from unittest.mock import Mock
        rec=dict(key='a'*64,event='halted',at=100,job=self.s['job'],phase='HALTED')
        with tempfile.TemporaryDirectory(dir=V/'ops') as tmp,patch.object(w,'D',Path(tmp)),patch.object(w,'sample',return_value=rec),patch.object(w.subprocess,'run',return_value=Mock(returncode=0)),patch.object(w.subprocess,'Popen') as child,patch.object(sys,'argv',['watchdog','--dispatch']):
            child.return_value.wait.return_value=0
            for i in range(4):
                rec['key']=str(i)*64
                b.persist(w.D/'pending.json',rec)
                w.main()
                w.main()
            self.assertEqual(child.call_count,3)
            self.assertEqual(len(b.load(w.D/'ledger.json')['handled']),3)
            self.assertEqual(b.load(w.D/'incident.json')['target'],'01a279a8-d22f-7993-9af9-89be8b4bd53b')
    def test_busy_defers_without_charge(self):
        from unittest.mock import Mock
        rec=dict(key='b'*64,event='service_exit',at=100)
        with tempfile.TemporaryDirectory(dir=V/'ops') as tmp,patch.object(w,'D',Path(tmp)),patch.object(w,'sample',return_value=rec),patch.object(w.subprocess,'run',return_value=Mock(returncode=75)),patch.object(w.subprocess,'Popen') as child,patch.object(sys,'argv',['watchdog','--dispatch']):
            b.persist(w.D/'pending.json',rec)
            w.main()
            child.assert_not_called()
            self.assertFalse((w.D/'ledger.json').exists())

class Files(unittest.TestCase):
    def test_bounds(self):
        with tempfile.TemporaryDirectory(dir=V/'ops') as tmp:
            for ext in ('.md','.task.md','.done.json'):
                p=Path(tmp)/('ETH-20261215-T06-v3'+ext)
                with p.open('wb') as f:f.truncate(8388608)
                self.assertEqual(len(relay.read_safe(p)),8388608)
                with p.open('ab') as f:f.write(b'x')
                with self.assertRaises(ValueError):relay.read_safe(p)
            p=Path(tmp)/'control.json'
            with p.open('wb') as f:f.truncate(262145)
            with self.assertRaises(ValueError):relay.read_safe(p)
    def test_links_and_escape(self):
        with tempfile.TemporaryDirectory(dir=V/'ops') as tmp:
            p=Path(tmp)/'ETH-20261215-T06-v3.done.json'
            p.write_text('{}')
            q=Path(tmp)/'ETH-20261215-T06-v2.done.json'
            q.symlink_to(p)
            with self.assertRaises(ValueError):relay.read_safe(q)
            q.unlink()
            os.link(p,q)
            with self.assertRaises(ValueError):relay.read_safe(q)
            q.unlink()
            with self.assertRaises(ValueError):relay.read_safe(p.parent/'..'/p.parent.name/p.name)
            with self.assertRaises(ValueError):b.job('../ETH-20261215-T06-v3')
    def test_large_card(self):
        with tempfile.TemporaryDirectory(dir=V/'ops') as tmp, patch.object(b,'P',Path(tmp)):
            j=b.job('ETH-20261215-T06-v3')
            data=(j.id+' '+b.ETH+' INBOX_PROTOCOL.md PROTOCOL_B2.md 动机 假设 风险 验收 b2_partner.py\n```bash\n:\n```\n'+'a'*381928).encode()
            j.source.write_bytes(data)
            self.assertEqual(b.card(j,b.digest(data)),data)

if __name__=='__main__':unittest.main()

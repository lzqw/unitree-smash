"""Pure local tests. Never submit a question to a model or run a service."""
import sys,json,unittest,tempfile,time,threading,subprocess
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
V=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V/'advisor'))
import jobs as j


class Advice(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=V/'advisor')
        self.addCleanup(tmp.cleanup)
        a=Path(tmp.name)
        (a/'jobs').mkdir(mode=0o700)
        for m in (patch.multiple(j,A=a,ROOT=a/'jobs'),patch.object(j,'start_service'),
                  patch.object(j,'main_lane'),patch.object(j,'critic_lane')):
            m.start()
            self.addCleanup(m.stop)
        self.r=j.packet('问题','v2',True)

    def test_concurrent_submit(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            ids=list(pool.map(j.submit,[self.r]*12))
        self.assertEqual(len(set(ids)),1)
        j.start_service.assert_called_once()
        self.assertEqual(j.result(ids[0])['results']['B']['state'],'QUEUED')

    def test_pair_overlap_busy_and_single_writer(self):
        q=j.submit(self.r)
        gate=threading.Barrier(2,timeout=1)
        def b(r,progress):
            gate.wait()
            return 'BUSY',{}
        def critic(r,progress):
            gate.wait()
            return 'DONE',dict(answer='blind')
        j.main_lane.side_effect=b
        j.critic_lane.side_effect=critic
        j.work(q)
        with self.assertRaises(FileExistsError):j.work(q)
        self.assertEqual(j.result(q)['results']['critic']['answer'],'blind')
        self.assertEqual(j.result(q)['results']['B']['state'],'BUSY')
        self.assertTrue(j.result(q,'other')['stale'])
        self.assertFalse(j.result(q,'v2')['stale'])
        with patch.object(j.time,'time_ns',return_value=time.time_ns()+3700*10**9):
            self.assertTrue(j.result(q)['stale'])
        j.main_lane.assert_called_once()
        j.critic_lane.assert_called_once()

    def test_unknown_no_resend(self):
        q=j.submit(j.packet('x','1',False))
        j.main_lane.side_effect=TimeoutError
        j.work(q)
        self.assertEqual(j.result(q)['results']['B']['state'],'UNKNOWN')
        self.assertEqual(j.submit(j.packet('x','1',False)),q)
        j.start_service.assert_called_once()
        j.critic_lane.assert_not_called()

    def test_bad_inputs_and_links(self):
        for q in ('', '  ', '\0', 'a'*65537):
            with self.assertRaises(ValueError):j.packet(q,'',False)
        with self.assertRaises(ValueError):j.result('../')
        q=j.submit(self.r)
        (j.ROOT/q/'B.json').symlink_to('request.json')
        with self.assertRaises(OSError):j.result(q)
        r=j.read(j.ROOT/q/'request.json')
        j.store(j.ROOT/q/'request.json',dict(r,question='tamper'))
        with self.assertRaises(ValueError):j.request(q)

    def test_no_config_or_tools(self):
        cmd=j.critic_args()
        for item in ('multi_agent','apps','shell_tool','hooks','--ephemeral','--ignore-user-config','read-only'):
            self.assertIn(item,cmd)
        self.assertNotIn('resume',cmd)
        self.assertNotIn(j.B,cmd)
        self.assertEqual(j.environment()['CUDA_VISIBLE_DEVICES'],'')
        self.assertNotIn('CODEX_THREAD_ID',j.environment())

    def test_critic_identity_and_fail_closed(self):
        sid='11223344-1234-5678-9101-112233445566'
        events=[dict(type='thread.started',thread_id=sid),dict(type='turn.started'),
                dict(type='item.completed',item=dict(type='agent_message',text='ok')),
                dict(type='turn.completed')]
        def parse(e):return j.parse_critic(map(json.dumps,e),lambda *a,**k:None)
        self.assertEqual(parse(events)['answer'],'ok')
        for e in ([dict(events[0],thread_id=j.B),*events[1:]],events[:-1],
                  [*events[:2],dict(type='item.started',item=dict(type='command_execution')),*events[2:]]):
            with self.assertRaises(ValueError):parse(e)

    def test_late_worker_does_not_consult(self):
        q=j.submit(self.r)
        with patch.object(j.time,'time_ns',return_value=time.time_ns()+121*10**9):
            j.work(q)
        self.assertEqual(j.result(q)['results']['B']['state'],'EXPIRED')
        j.critic_lane.assert_not_called()
        j.main_lane.assert_not_called()

    def test_partial_answer_before_other_lane(self):
        q=j.submit(self.r)
        root,r=j.request(q)
        j.report(root,r,'B','DONE',answer='plan')
        j.report(root,r,'critic','SUBMITTED',thread='fresh')
        partial=j.result(q)['results']
        self.assertEqual(partial['B']['answer'],'plan')
        self.assertEqual(partial['critic']['state'],'SUBMITTED')
        with patch.object(j.time,'time_ns',return_value=time.time_ns()+1120*10**9):
            self.assertEqual(j.result(q)['results']['critic']['state'],'UNKNOWN')
        self.assertNotEqual(j.packet('问题','v2',False)['id'],q)
        self.assertNotEqual(j.packet('问题','v3',True)['id'],q)

    def test_no_duplicate_on_service_timeout(self):
        j.start_service.side_effect=subprocess.TimeoutExpired('service',1)
        q=j.submit(self.r)
        self.assertEqual(j.result(q)['results']['B']['state'],'UNKNOWN')
        self.assertEqual(q,j.submit(self.r))
        j.start_service.assert_called_once()

if __name__=='__main__':unittest.main()

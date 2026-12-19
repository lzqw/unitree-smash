"""Offline C3 tests. All paths, identity lookups and agentapi are isolated."""
from unittest.mock import patch
import sys, tempfile, unittest, time, os, json
from pathlib import Path
V=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(V),str(V/'advisor')]
import bridge as b, contact as c, jobs as j

class Delivery(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory(dir=V/'advisor')
        self.addCleanup(d.cleanup)
        root=Path(d.name)
        data=root/'data'
        contact=root/'advisor/delivery'
        for p in (root/'advisor',contact,data):p.mkdir(mode=0o700)
        self.ident=dict(exit_code=0,requested_id=b.ETH,identity=dict(rootConversationId=b.ETH,
            workspaceUris=['file:///home/autodrive/LZQW']))
        for pm in (patch.multiple(b,DATA=data,V=str(root),CONTACT=contact),
                   patch.object(b,'metadata',return_value=self.ident),
                   patch.object(b,'_agentapi',return_value=({'exit_code':0,'ms':1},b'')),
                   patch.dict(os.environ,CODEX_THREAD_ID=b.C_ID)):
            pm.start();self.addCleanup(pm.stop)
        c.enable(True)
        self.body='agreement'
        self.sha=b.text_sha(self.body)
        self.msg=dict(op='c3_send',key='key1',sha=self.sha)
        self.req=dict(key='key1',target=b.ETH,source=b.C_ID,authorized=True,body=self.body,sha=self.sha,
                      created_ns=time.time_ns(),protocol='C3',baseline=0,ino=1,offset=0)
        b.private_record(c.key_path('key1'),self.req,True)

    def test_reservation(self):
        self.assertEqual(b.advisory_response(self.msg,{})['outcome'],'SUBMITTED')
        self.assertEqual(b.advisory_response(self.msg,{})['error'],'already_reserved')
        b._agentapi.assert_called_once_with('send-message',b.d_prompt(self.body,self.sha))
        self.assertTrue(c.submit('key1',self.body)['duplicate'])
        self.assertTrue(c.submit('key2',self.body)['duplicate'])
        with self.assertRaises(ValueError):c.submit('key1','changed')

    def test_refuse_unbound(self):
        for m in (dict(self.msg,target='any'),dict(self.msg,key='../../a'),
                  dict(self.msg,sha='0'*64),dict(self.msg,body='replace')):
            self.assertIn('error',b.advisory_response(m,{}))
        self.ident['identity']['rootConversationId']='wrong'
        self.assertIn('error',b.advisory_response(self.msg,{}))
        b._agentapi.assert_not_called()

    def test_stop(self):
        c.enable(False)
        self.assertFalse(b.contact_enabled())
        self.assertIn('error',b.send_authorized(self.msg))
        with patch.dict(os.environ,CODEX_THREAD_ID='wrong'):
            with self.assertRaises(ValueError):c.enable(True)
        b._agentapi.assert_not_called()

    def test_unknown(self):
        b._agentapi.return_value=({'exit_code':None,'ms':5000},b'')
        self.assertEqual(b.send_authorized(self.msg)['outcome'],'UNKNOWN')
        self.assertIn('error',b.send_authorized(self.msg))
        self.assertEqual(b._agentapi.call_count,1)

    def test_expiry(self):
        b.private_record(c.key_path('key1'),dict(self.req,created_ns=1))
        self.assertEqual(b.send_authorized(self.msg)['error'],'expired')
        b._agentapi.assert_not_called()

    def test_receipt_order(self):
        b.send_authorized(self.msg)
        path=b.CONTACT/'isolated-log'
        row=dict(status='DONE',created_at='at',step_index=1,type='PLANNER_RESPONSE',
                 source='MODEL',content='D_ACK_'+self.sha[:24])
        def append(r):
            with path.open('a') as f:f.write(json.dumps(r)+'\n')
        append(row)
        with patch.object(c.probe,'TRANSCRIPT',path),patch.object(c,'logstat',side_effect=path.stat):
            self.assertEqual(c.inspect('key1')['state'],'SUBMITTED')
            append(dict(row,step_index=2,source='SYSTEM',type='SYSTEM_MESSAGE',content=b.d_prompt(self.body,self.sha)))
            self.assertEqual(c.inspect('key1')['state'],'DELIVERED')
            append(dict(row,step_index=3))
            self.assertEqual(c.inspect('key1')['state'],'ACK')

    def test_modes(self):
        modes=[j.packet('q','v1',False),j.packet('q','v1',True),j.packet('q','v1',False,True)]
        self.assertEqual(len(set(x['id'] for x in modes)),3)
        with self.assertRaises(ValueError):j.packet('q','v1',True,True)
        self.assertEqual(j.lanes(modes[-1]),('B',))

if __name__=='__main__':unittest.main()

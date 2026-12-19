"""No model calls, queue changes, Sidecar writes or service starts."""
import fcntl, os, subprocess, sys, unittest
from pathlib import Path
from unittest.mock import Mock, patch
V=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(V/'ops'),str(V)]
import bridge,cycle_relay as relay,watchdog

class Advisory(unittest.TestCase):
    def test_status_only(self):
        with patch.object(bridge,'invoke') as api:
            state=bridge.advisory_response({'op':'status'}, {})
            self.assertEqual(state['mode'],'ADVISORY')
            self.assertFalse(state['automatic_dispatch'])
            for op in ('arm','task','reply','switch','probe'):
                self.assertEqual(bridge.advisory_response({'op':op},{}),{'error':'dispatch_retired'})
            api.assert_not_called()
    def test_no_messages(self):
        with patch.object(bridge.subprocess,'run') as proc:
            with self.assertRaises(ValueError):bridge.invoke('send-message','test')
            proc.assert_not_called()
    def test_no_recovery(self):
        restore=Mock()
        with patch.object(relay,'STATUS') as status,patch.object(relay,'load',return_value={'mode':'ADVISORY'}),patch.object(relay.os,'umask'):
            status.exists.return_value=True
            with self.assertRaisesRegex(SystemExit,'retired'):relay.main(restore)
            restore.assert_not_called()
    def test_no_watchdog_wake(self):
        s=dict(eth=watchdog.ETH,codex=watchdog.SID,epoch='B2',request='advance-5-6',
               mode='ADVISORY',phase='STANDBY',job='ETH-20261215-T06-v3',updated_ns=1)
        with patch.object(watchdog,'load',return_value=s),patch.object(watchdog,'job') as job:
            for state in ('missing','inactive','failed'):
                with patch.object(watchdog,'service_state',return_value=state):
                    rec=watchdog.sample()
                    self.assertEqual(rec['event'],'advisory')
                    self.assertIsNone(rec['key'])
            job.assert_not_called()
    def test_lock(self):
        fd=os.open(V/'advisor',os.O_DIRECTORY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            r=subprocess.run([V/'ask_codex_expert.sh',''],capture_output=True,timeout=5)
            self.assertEqual(r.returncode,75)
        finally:os.close(fd)
    def test_arguments(self):
        for args in (['',''],[''],[]):
            r=subprocess.run([V/'ask_codex_expert.sh',*args],input=b'',capture_output=True,timeout=5)
            self.assertEqual(r.returncode,64)

if __name__=='__main__':unittest.main()

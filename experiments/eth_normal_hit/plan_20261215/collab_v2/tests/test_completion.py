"""Regression: a successful diagnostic run isn't a candidate for retry."""
import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cycle_relay as c

class Completed(unittest.TestCase):
    def setUp(self):
        self.j=c.job('ETH-20261215-T02-v3')
        self.r=dict(job_id=self.j.id,status='DONE',exit_code=0,last_json={'n':1},artifacts=[],
           metrics=dict(safe_to_retry=False,process_stopped=True,safety_conflict=False,
                        performance_targets_met=False,electrical_8p5a_gate_passed=False),
           reason='safety / BMS / fall / current 24.45 > 8.5 A / no hardware risk / no hash mismatch')

    def check(self,r):return c.classify(c.receipt(self.j,c.canonical(r)))
    def test_success(self):
        self.assertEqual(self.check(self.r),'DONE')
        for word in ('SAFETY','HARDWARE','UNSAFE'):
            self.assertEqual(self.check(dict(self.r,metrics={'failure_class':word})),'DONE')
    def test_safety_halt(self):
        self.assertEqual(self.check(dict(self.r,status='SAFETY_HALT',exit_code=None,last_json=None,reason='')),'SAFETY')
    def test_explicit_flags(self):
        for k,v in [('forbidden_paths_and_weights_untouched',False),('safety_conflict',True),
                    ('unauthorized_hardware_access',True),('frozen_zone_violation',True)]:
            for loc in ('last_json','metrics'):
                self.assertEqual(self.check(dict(self.r,**{loc:{k:v}})),'SAFETY')
    def test_invalid_done(self):
        for code in (False,1,None):
            with self.assertRaises(ValueError):self.check(dict(self.r,exit_code=code))
    def test_retry_denied(self):
        r=dict(self.r,status='BLOCKED',exit_code=1,last_json=None,reason='test failed')
        r['metrics']['failure_class']='TEST'
        self.assertNotEqual(self.check(r),'REPAIR')
        r['metrics']['safe_to_retry']=True
        self.assertEqual(self.check(r),'REPAIR')

if __name__=='__main__':unittest.main()

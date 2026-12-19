"""Read-only B2 status. Optional inotify wait for evidence of the first delivery."""
import sys,argparse,subprocess,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import probe
from events import MODIFY
from b2_core import *


def snapshot():
    checkdirs()
    s=load(STATUS)
    a=probe.query('status')
    require(a['phase']=='B2' and a['eligible'] and a['consent']==s['policy']==POLICY
            and a['budget']==s['budget']==LIMIT and a['max_fixes']==s['max_fixes']==REPAIRS
            and s['used']+s['remaining']==LIMIT and s['codex']==SID and s['eth']==ETH,'binding')
    unit=subprocess.run(['/usr/bin/systemctl','--user','is-active','eth-collab-v2-b2.service'],
                        timeout=4,capture_output=True,text=True).stdout.strip()
    info=dict(mode=s['mode'],bridge=a['mode'],service=unit,phase=s['phase'],job=s['job'],
              slot=s['used'],used_on_sidecar=a['used'],remaining=s['remaining'],budget=LIMIT,
              repair=s['fix'],max_repairs=REPAIRS,original_eth_ack=load(S/'eth_ack.json')['ack'],
              initial_turn=load(S/'boot-started.json')['turn'],initial_repair_complete=(S/'boot-completed.json').exists())
    if 'night' in s:
        require(s['night']==a['night']==NIGHT_SHA,'night policy')
        info['night_policy']=s['night']
        if (V/'night/codex.json').exists():
            c=load(V/'night/codex.json')
            require(c['notice']==NIGHT_SHA and c['id']==SID and c['turn']==s['night_notice_turn'],'night controller')
            info['night_codex_ack']=c['reply']
        if (V/'night/eth.json').exists():
            e=load(V/'night/eth.json')
            require(e['notice']==NIGHT_SHA and e['id']==ETH,'night recipient')
            info['night_eth_observed_step']=e['step']
    j=job(FIRST)
    if (S/(FIRST+'.publish')).exists():
        seal=load(S/(FIRST+'.publish'))
        require(seal['signed']['turn']==info['initial_turn'] or seal['signed']['key'].startswith('format-'),'unexpected turn')
        card(j,seal['sha'])
        info['first_sha']=seal['sha']
        if (S/(FIRST+'-task0.json')).exists():info['submission']=load(S/(FIRST+'-task0.json'))['outcome']
        for r in probe.recent(probe.TRANSCRIPT):
            content=r.get('content','')
            if (r['step_index']>load(S/'eth_ack.json')['step'] and r.get('source')!='MODEL'
                and isinstance(content,str) and '[COLLAB_V2_TASK B2]' in content
                and FIRST in content and seal['sha'] in content):
                info['observed_step']=r['step_index']
        for path,name in ((j.pending,'pending'),(j.running,'claimed'),(j.archive,'archived')):
            if path.exists():
                check_copy(j,path,seal['sha'])
                info['first_queue']=name
                break
    return info


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait-first',type=int,default=0)
    args=parser.parse_args()
    end=time.monotonic()+args.wait_first
    with Watch([S,probe.TRANSCRIPT.parent,P/'in_progress'],extra=MODIFY) as w:
        while True:
            out=snapshot()
            if (out['mode']!='ACTIVE' or 'observed_step' in out or
                out.get('first_queue') in ('claimed','archived') or time.monotonic()>=end):break
            w.read(max(0,end-time.monotonic()))
    print(json.dumps(out,ensure_ascii=False,indent=2))
    if out['mode']=='ACTIVE':
        require(out['service']=='active' and out['bridge']=='ACTIVE','inactive relay')
    else:require(out['phase']=='FINISHED','halted')


if __name__=='__main__':main()

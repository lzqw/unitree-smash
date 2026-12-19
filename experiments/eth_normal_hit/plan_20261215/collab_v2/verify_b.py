"""Read-only status for the one B1 rollout. No resume, send or queue operations."""
import sys, subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import probe
from live_core import *


def check():
    checkdirs()
    state=load(S/'status.json')
    b=probe.query('status')
    eth=load(S/'eth_ack.json')
    codex=load(S/'codex_ack.json')
    require(eth['cancelled']==ETH+'/task-5123' and eth['verified_empty_step']<eth['ack_step']
            and 'ETH_ACK B1 '+CONSENT[:16] in eth['ack'],'ETH confirmation')
    require('CODEX_ACK B1 '+CONSENT[:16] in codex['ack']
            and codex['turn']==load(S/'ack-completed.json')['turn'],'Codex confirmation')
    require(b['eligible'] and b['consent']==CONSENT and b['switched']
            and state['eth']==ETH and state['codex']==SID and state['budget']==1
            and state['job']==JOB and state['consent']==CONSENT,'identity or budget')
    active=subprocess.run(['systemctl','--user','is-active','eth-collab-v2-b1.service'],
                          capture_output=True,timeout=5,text=True).stdout.strip()
    start=load(S/'start-started.json')
    intent=load(S/'start-intent.json')
    require(start['thread']==SID and intent['thread']==SID and intent['previous']==codex['turn']
            and intent['prompt_sha256']==digest(read_safe(V/'live/kickoff.txt')),'handoff mismatch')
    print(json.dumps(dict(eth_ack=eth['ack'],codex_ack=codex['ack'],start_turn=start['turn'],
                     agentapi=b['mode'],agentapi_task_used=b['task_used'],service=active,
                     sealed=(C/'proposal.json').exists(),state=state),ensure_ascii=False,indent=2))
    if state['mode']=='ACTIVE':
        guard()
        require(active=='active' and b['mode']=='ACTIVE','not fully active')
    else:require(state['phase']=='FINISHED' and b['mode']!='ACTIVE','check halted state')


if __name__=='__main__':check()

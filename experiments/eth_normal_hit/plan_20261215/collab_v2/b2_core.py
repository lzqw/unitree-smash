"""B2 immutable assignments. Saves the B1 stop and queue evidence untouched."""
import live_core as b1
from relay import TASK_LIMIT
from live_core import V,P,E,ETH,SID,Q,words,load,require,digest,read_safe,persist,canonical,parse
from pathlib import Path
import bridge,os,re,stat,time
from types import SimpleNamespace
from events import Watch

S=V/'cycle/state'
C=V/'cycle/control'
STATUS=S/'status.json'
STOP=(V/'control/STOP',C/'STOP',S/'HALTED',V/'live/control/STOP')
POLICY=bridge.POLICY_SHA
FIRST='ETH-20261215-T02-v2'
LIMIT=50
REPAIRS=5
B1_SHA='556a19b9c630ecd1f4456726d6f64fc8b44e893d3684e22e502d60992de4e7a4'
BOOT_SHA='a2207f8c37c821723e58537d3b799d53cf1394cd6c210b17184bd4641f904cf2'
NIGHT_SHA='d8c18e324c8e532b005ef09185b6387842fa7026c68edfc3ad6158504d8b535c'
PINS={V/'NIGHT_20261215.md':NIGHT_SHA,V/'POLICY_B2.md':POLICY,V/'PROTOCOL_B2.md':'a394a5c1be804141cbd51716dfdc2fb32ad5d248991fa707b7280cfdaa1ca1dd',
      P/'03_ETH_TASKS.md':'2592d94f440737709e0cf1ebb046187ef4bf9ef7eb084be2c4297a2c4ff8e285',
      P/'01_MASTER_PLAN.md':'de7ac167402712d6b7df1f99a614cc15fa52642d1d937a97664bd5c58b74b14d',
      b1.RECEIPT:B1_SHA,V/'cycle/repair.txt':BOOT_SHA}


def guard():
    require(not any(os.path.lexists(p) for p in STOP),'B2 stop requested')


def checkdirs():
    guard()
    b1.checkdirs()
    for d in (V/'cycle',S,C):
        st=d.lstat()
        require(stat.S_ISDIR(st.st_mode) and d.resolve()==d and st.st_uid==os.getuid()
                and not st.st_mode&0o077,'B2 directory ownership')
    for p,sha in PINS.items():require(digest(read_safe(p))==sha,'policy or baseline changed')
    ack=load(S/'eth_ack.json')
    boot=load(S/'boot-started.json')
    require(ack['id']==ETH and ack['policy']==POLICY and ack['ack']=='ETH_ACK B2 '+POLICY[:16]+' 20/3','ETH policy')
    require(boot['thread']==SID and boot['policy']==POLICY and boot['prompt_sha']==BOOT_SHA
            and boot['previous']==load(b1.S/'head.json')['turn'],'Codex policy')


def publish(p,body,attrs=None):
    # Use the same renameat2 publisher with the current epoch's stop set.
    b1.publish(p,body,attrs,stop_check=guard)


def once(p,obj):
    publish(p,canonical(obj)+b'\n')


def job(j):
    require(type(j) is str and bridge.JOB_RE.fullmatch(j) and j!=b1.JOB,'invalid job')
    code=j.split('-')[2]
    task=j+'.task.md'
    return SimpleNamespace(id=j,code=code,version=int(j.rsplit('v',1)[1]),source=P/(j+'.md'),
        pending=P/'inbox'/task,running=P/'in_progress'/task,archive=P/'done'/task,
        receipt=P/'done'/(j+'.done.json'),root=E/'runs/next_l41'/code/j)


def card(j,sha):
    body=read_safe(j.source)
    t=body.decode()
    require(digest(body)==sha and len(body)<=TASK_LIMIT,'task digest')
    required=[j.id,ETH,'INBOX_PROTOCOL.md','PROTOCOL_B2.md','动机','假设','风险','验收','b2_partner.py']
    if j.code=='T02':required+=['T01','R7','1310','8','term_events.jsonl']
    require(all(x in t for x in required),'missing proposal evidence')
    require(len(re.findall(r'^```bash\s*$',t,re.M))==1 and len(re.findall(r'^```',t,re.M))==2,'one block required')
    return body


def attrs(j,sha):
    return dict(job_id=j.id,source=j.source.name,sha256=sha,protocol='INBOX_PROTOCOL.md')


def check_copy(j,p,sha):
    require(read_safe(p)==card(j,sha),'task changed')
    for k,v in attrs(j,sha).items():
        require(os.getxattr(p,'user.'+k,follow_symlinks=False)==v.encode(),'task attributes')


def packet(s):
    return dict(epoch='B2',job_id=s['job'],consent=POLICY,slot=s['used'],round=s['n'],
                task_sha256=s['sha'],previous_sha256=s['prev'])


def qpath(j,role,n):
    require(role in ('q','a','v','go','pause') and type(n)==int and 0<=n<=3,'step')
    return (C if role in ('go','pause') else Q)/f'{j.id}-{role}{n}.json'


def ready():
    import probe
    s=load(STATUS)
    a=probe.query('status')
    require(s['mode']==a['mode']=='ACTIVE' and a['phase']=='B2' and a['eligible'] and
            s['policy']==a['consent']==POLICY and s['used']==a['used'] and
            a['budget']==s['budget']==LIMIT and s['max_fixes']==a['max_fixes']==REPAIRS and
            a['night']==s['night']==NIGHT_SHA,'bridge not active')
    guard()
    return s

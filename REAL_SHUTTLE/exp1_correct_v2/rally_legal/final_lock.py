"""Lock a validation checkpoint for each method before any held-out evaluation."""
from pathlib import Path
import sys,hashlib,json,math,csv,os
import numpy as np
import torch
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from scratch_jump.policy import make_net
stage=base/'rally_legal/run'
root=base/'rally_legal/final'
cfg=json.loads((root/'config.json').read_text())
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def digest(d):
    h=hashlib.sha256()
    for key,val in sorted(d.items()):
        assert torch.isfinite(val).all()
        h.update(key.encode());h.update(val.numpy().tobytes())
    return h.hexdigest()
def load(name):return torch.load(root/name,map_location='cpu',weights_only=True)
for name,checksum in cfg['sources'].items():assert sha(base/name)==checksum,name
assert cfg['protocol']=='rally-v2' and cfg['initialization']=='random'
assert cfg['handoff_sha256']==sha(root/'handoffs.npz')
torch.manual_seed(cfg['seed'])
initial=digest(make_net(18).state_dict())
ids=json.loads((root/'case_ids.json').read_text())
assert not set(ids['train'])&set(ids['validation'])
test=json.loads((base.parents[1]/'EXP-paper/EXP1_correct_v2/data/M_ours_sim/episodes.json').read_text())['episodes']
testids={e['case_id'] for e in test}
assert len(testids)==128
assert all(not testids.intersection(v) and len(set(v))==128 for v in ids.values())
with np.load(root/'reference.npz') as file:
    clips=file['clips']
    assert np.isfinite(clips).all() and clips.shape[0]==73 and clips.shape[2]==55
audit=dict(config=cfg,initial_actor=initial,reference_sha256=sha(root/'reference.npz'),
           disjoint_case_ids=True,reference_clips=clips.shape[1],methods={})
tasks=[];rows=[]
for m in ('ppo','amp'):
    assert digest(load(m+'_initial.pt'))==initial
    hist=[json.loads(l) for l in (root/(m+'.jsonl')).read_text().splitlines()]
    original=[json.loads(l) for l in (stage/(m+'.jsonl')).read_text().splitlines()]
    assert hist[:len(original)]==original and cfg['stages']==[260,160]
    source=sha(stage/(m+'_resume.pt'))
    resume=load(m+'_resume.pt')
    assert resume['method']==m and resume['stage_one_resume_sha256']==source
    assert resume['iteration']==420 and digest(resume['pi'])==digest(load(m+'_iter420.pt')['actor'])
    updates=[r for r in hist if not r['validation']]
    validations=[r for r in hist if r['validation']]
    assert [r['i'] for r in updates]==list(range(cfg['iterations']))
    assert [r['i'] for r in validations]==list(range(0,cfg['iterations']+1,20))
    assert all(r['fine'] for r in validations)
    assert all(math.isfinite(r['kl']) and (('disc' in r)==(m=='amp')) for r in updates)
    assert sum(r['hit'] for r in updates)>0
    tasks.append([r['task_hash'] for r in hist])
    for r in validations:
        assert r['score']==round(10*r['complete']+4*r['target']+r['attack']+r['net']+.30*r['forward']+.15*r['center']+.20*r['stable']-.15*r['body'],8)
        rows.append(dict(method=m,**r))
    best=max(validations[1:],key=lambda r:(r['score'],r['i']))
    src=root/f"{m}_iter{best['i']:03}.pt"
    if best['i']<=260:
        old=torch.load(stage/src.name,map_location='cpu',weights_only=True)
        assert old['config']==json.loads((stage/'config.json').read_text())
        old['config']=cfg
        if not src.exists():torch.save(old,src)
        assert digest(old['actor'])==digest(load(src.name)['actor'])
    ck=load(src.name)
    assert ck['config']==cfg and ck['method']==m and ck['iteration']==best['i']
    assert all(best[k]==v for k,v in ck['validation'].items())
    actor=digest(ck['actor'])
    assert actor!=initial
    make_net(18).load_state_dict(ck['actor'])
    dest=root/f'{m}_selected.pt'
    dest.write_bytes(src.read_bytes())
    audit['methods'][m]=dict(stage_one_resume_sha256=source,updates=len(updates),training_episodes=len(updates)*cfg['lanes_per_method'],
       policy_steps=len(updates)*cfg['lanes_per_method']*cfg['actions'],style_weight=.24 if m=='amp' else 0.,
       selected=best['i'],score=best['score'],actor_digest=actor,sha256=sha(dest),log_sha256=sha(root/(m+'.jsonl')))
    print(m,audit['methods'][m])
assert audit['methods']['ppo']['actor_digest']!=audit['methods']['amp']['actor_digest']
audit['initial_observation_hash_matches']=sum(x==y for x,y in zip(*tasks))
audit['initial_observation_hash_total']=len(tasks[0])
assert tasks[0]==tasks[1]
audit['discriminator']=digest(load('discriminator.pt')['net'])
with (root/'validation.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
(root/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('Initial observation matches',audit['initial_observation_hash_matches'],'/',len(tasks[0]))

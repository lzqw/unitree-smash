"""Preserve stage one. Carry forward only this run's own model and optimizer per method."""
from pathlib import Path
import torch, json, shutil, hashlib
folder=Path(__file__).resolve().parent
root=folder/'run'
out=folder/'final'
out.mkdir(exist_ok=True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return torch.load(path,map_location='cpu',weights_only=True)
orig=json.loads((root/'config.json').read_text())
assert orig['iterations']==260 and orig['protocol']=='rally-v2'
cfg={**orig,'iterations':420,'stages':[260,160],'stage_two':'outgoing inclination, elevation at net, racket tilt, simulated placement'}
cfg['sources']=dict(orig['sources'])
for name in ['prepare_finish.py','finish.py','final_lock.py']:
    cfg['sources']['rally_legal/'+name]=sha(folder/name)
for name,digest in cfg['sources'].items():assert sha(folder.parent/name)==digest,name
for name in ('reference.npz','case_ids.json','handoffs.npz'):
    shutil.copyfile(root/name,out/name)
if (out/'config.json').exists():assert cfg==json.loads((out/'config.json').read_text())
(out/'config.json').write_text(json.dumps(cfg,indent=2))
for m in ('ppo','amp'):
    if (out/(m+'_resume.pt')).exists():continue
    ck=load(root/(m+'_resume.pt'))
    assert ck['config']==orig and ck['iteration']==260 and ck['method']==m
    actor=load(root/(m+'_iter260.pt'))['actor']
    assert all(torch.equal(t,actor[k]) for k,t in ck['pi'].items())
    assert ('D' in ck)==(m=='amp')
    ck['config']=cfg
    ck['stage_one_resume_sha256']=sha(root/(m+'_resume.pt'))
    for name in (m+'_initial.pt',m+'.jsonl'):
        shutil.copyfile(root/name,out/name)
    tmp=out/(m+'_resume.tmp')
    torch.save(ck,tmp)
    tmp.replace(out/(m+'_resume.pt'))
    print(m,'stage one SHA-256',ck['stage_one_resume_sha256'])

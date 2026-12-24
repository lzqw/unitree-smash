"""Check both runs before FIXED128. Writes an auditable report, including tensor checksums."""
from pathlib import Path
import argparse, csv, json, hashlib
import torch
from policy import make_net

p=argparse.ArgumentParser()
p.add_argument('run',type=Path)
p.add_argument('--progress',action='store_true')
args=p.parse_args()
run=args.run.resolve()
config=json.loads((run/'config.json').read_text())
history=[json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
n=config['iterations']
train=[x for x in history if not x['validation']]
val=[x for x in history if x['validation']]
assert [x['i'] for x in train]==list(range(len(train)))
assert args.progress or len(train)==n
assert args.progress or val[-1]['i']==n
assert all(len(x['kl'])==2 and 0<=x['style']<=1 and len(x['disc'])==3 for x in train)
assert all(torch.isfinite(torch.tensor(row[m])).all() for row in history for m in ('ppo','amp'))
def load(name):
    return torch.load(run/(name+'.pt'),weights_only=True,map_location='cpu')
def digest(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        assert torch.isfinite(value).all()
        h.update(key.encode())
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()
torch.manual_seed(config['seed'])
initial=digest(make_net(18).state_dict())
summary=dict(config=config,actor_initial_sha256=initial,updates_done=len(train),train_episodes_per_method=len(train)*config['lanes_per_method'],
             train_ticks_per_method=len(train)*config['lanes_per_method']*72,actors={},elapsed_s=history[-1]['elapsed'])
for method in ('ppo','amp'):
    assert digest(load(method+'_initial'))==initial
    ck=load(method+'_last')
    assert ck['method']==method and ck['config']==config
    assert args.progress or ck['iteration']==n
    make_net(18).load_state_dict(ck['actor'])
    sha=digest(ck['actor'])
    assert sha!=initial
    summary['actors'][method]=dict(tensor_sha256=sha,iteration=ck['iteration'],style_reward=0 if method=='ppo' else config['style_weight'])
assert summary['actors']['ppo']['tensor_sha256']!=summary['actors']['amp']['tensor_sha256']
prior=load('discriminator')
assert args.progress or prior['updates']==n
summary['discriminator_sha256']=digest(prior['net'])
clips=load('procedural')['clips']
assert torch.isfinite(clips).all() and clips.shape[0]==73 and clips.shape[2]==55
summary['reference_clips']=clips.shape[1]
summary['reference_transitions']=clips.shape[1]*72
summary['files']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [*run.glob('*.pt'),run/'config.json',run/'history.jsonl',*(Path(__file__).parent/x for x in ('native.py','train.py','policy.py'))]}
print('Verified independent final actors and identical random starts' if not args.progress else 'Verified current actors and identical random starts')
print('Updates',len(train),'procedural clips',clips.shape[1],'last validation',val[-1])
if not args.progress:
    (run/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (run/'validation.csv').open('w') as out:
        rows=csv.writer(out)
        rows.writerow(['method','iteration','task_return','root_z_m','min_foot_z_m','racket_target_distance_m','racket_vx_mps',
                       'racket_z_m','feet_above_45mm_fraction','airborne_near_and_forward_fraction','upright_fraction'])
        for r in val:
            for method in ('ppo','amp'):
                rows.writerow([method,r['i'],*r[method]])

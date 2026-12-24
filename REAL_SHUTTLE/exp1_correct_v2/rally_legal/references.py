"""Generate motion transitions from analytic joint commands, without reading policy files."""
from court import BASE
from scratch_jump.native import create,advance,procedural
from isaaclab.app import AppLauncher
from scratch_jump.policy import features
import torch,os,traceback
from pathlib import Path
app=AppLauncher(headless=True).app
@torch.inference_mode()
def generate():
    n=2048
    env=create(n,.002,38229)
    d=env.robot.data
    default=d.default_joint_pos[0,env.joint_ids].clone()
    limits=d.joint_pos_limits[0,env.joint_ids].clone()
    rng=torch.Generator(device='cuda').manual_seed(901243)
    clips=[]
    for _ in range(4):
        env.reset()
        for _ in range(10):advance(env,default.expand(n,-1),10)
        r=2*torch.rand(n,13,device='cuda',generator=rng)-1
        ok=torch.ones(n,dtype=torch.bool,device='cuda')
        seq=[]
        for j in range(73):
            f,root,tool,tv,normal=features(env,default)
            seq.append(f)
            ok &= (root[:,2]>.105)&(f[:,2]<-.7)
            if j==40:
                feet=d.body_link_pos_w[:,env.foot_ids,2].amin(1)
                ok &= (feet>.075)&(tool[:,2]>1.58)&(tv[:,0]>0)&(root[:,2]>.41)
            if j<72:advance(env,(default+procedural(j*.02-.80,r)).clamp(limits[:,0],limits[:,1]),10)
        ok &= (root[:,2]>.19)&(f[:,2]<-.92)
        clips.append(torch.stack(seq)[:,ok].cpu())
    motions=torch.cat(clips,1)
    print('AMP analytic clips',motions.shape)
    assert motions.shape[1]>=16 and torch.isfinite(motions).all()
    import numpy as np
    np.savez_compressed('run/reference.npz',clips=motions.numpy())
try:
    generate()
except Exception:
    traceback.print_exc()
    os._exit(1)
os._exit(0)

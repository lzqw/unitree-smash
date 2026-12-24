"""Paired VAL128 time-step ablation with frozen actors, without benchmark cases."""
from court import Court,build,torch,BASE
from scratch_jump.policy import make_net,features,observation,target,joint_map
from isaaclab.app import AppLauncher
import numpy as np
import os,sys,json,traceback
from pathlib import Path
from time import time
app=AppLauncher(headless=True).app
n=256
root=Path('run')
class Test(Court):
    def step_pre(self,q,steps):
        self.command(q)
        dt=.02/steps
        for _ in range(steps):
            v=self.sh.data.root_lin_vel_w
            force=(-.0052/4.1)*v.norm(dim=1,keepdim=True)*v
            self.sh.set_external_force_and_torque(force[:,None],self.env._shuttle_zero_torque,is_global=True)
            self.sh.write_data_to_sim()
            self.advance(dt)
            self.sh.update(dt)
        self.r.update(.02)
@torch.inference_mode()
def main():
    env=build(n,42741)
    c=Test(env)
    with np.load(root/'handoffs.npz') as data:c.starts=[torch.tensor(data[k],device='cuda') for k in ['train','validation']]
    matrix=joint_map('cuda')
    centers=torch.linspace(-.81,.65,30,device='cuda')
    agents=[]
    for name in sys.argv[1:]:
        net=make_net(18).to('cuda')
        net.load_state_dict(torch.load(root/(name+'.pt'),map_location='cpu',weights_only=True)['actor'])
        agents.append(net.eval())
    for count in [10]:
        t0=time()
        c.reset(torch.Generator(device='cuda').manual_seed(138220),True,1.)
        prev=torch.zeros(n,18,device='cuda')
        for j in range(68):
            f,body,tool,tv,normal=features(env,c.default)
            if j in [38,39,40]:
                for m,s in [(sys.argv[1],slice(0,n//2)),(sys.argv[2],slice(n//2,n))]:
                    stats=torch.cat([tool-c.goal,c.sh.data.root_pos_w-c.goal,tv,normal,body[:,2:]],dim=1)[s]
                    print('j',count,j,m,'tool_offset ball_offset vel normal h',stats.mean(0).cpu().numpy().round(4).tolist())
            t=j*.02-c.rem
            x=observation(f,body,c.goal,t,prev,centers)
            u=torch.cat([net(obs) for net,obs in zip(agents,x.chunk(2))])
            q=target(u,matrix,c.default,c.limits)
            if j<34:c.step_pre(q,count)
            else:c.step(q,j,True)
            prev=u.clamp(-1.6,1.6)
        for m,s in [(sys.argv[1],slice(0,n//2)),(sys.argv[2],slice(n//2,n))]:
            print('Flight',m,'outgoing mean',c.vout[s].mean(0).tolist(),'landing mean',c.landing[s].mean(0).tolist(),'max-front mean',c.max_front[s].mean().item())
            print('Fidelity',count,m,'hit/net/target',[a[s].sum().item() for a in [c.hit,c.cross,c.target]],'time',round(time()-t0,1),flush=True)
try:main()
except Exception:
    traceback.print_exc()
    os._exit(1)
os._exit(0)

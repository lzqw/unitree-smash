"""Validation only. Inspect robot dynamics across time steps without FIXED128 or project weights."""
from native import create,advance
from isaaclab.app import AppLauncher
import sys,torch,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scratch_jump.controller import Controller
from policy import features
app=AppLauncher(headless=True).app
from clean_highjump_controller import configure_env_actuators,update_leg_pd_and_calf_effort
dev='cuda:0'
n=512
dt=float(os.getenv('DT','.00025'))
env=create(n,dt,9812)
d=env.robot.data
default=d.default_joint_pos[0,env.joint_ids]
limits=d.joint_pos_limits[0,env.joint_ids]
state=configure_env_actuators(env,hip_thigh_nm=23.5,calf_nm=40.5,leg_kp=65.,leg_kd=1.8,piper_real_caps=True)
ck=torch.load('training/ppo_last.pt',map_location='cpu',weights_only=True)
print('iteration',ck['iteration'],'physics',dt)
ctl=Controller(env,default,limits,ck)
env.reset()
ctl.reset()
r=torch.rand(n,5,device=dev)*2-1
anchor=r[:,:2]*.035
ctl.goal[:,:2]=anchor+torch.tensor([.314,0],device=dev)
ctl.goal[:,1]+=r[:,2]*.12
ctl.goal[:,2]=1.80+r[:,3]*.08
def vec(v):return torch.full((n,),float(v),device=dev)
start=vec(1.)
impact=start+.783+r[:,4]*.005
mask=torch.arange(n,device=dev)//128
for j in range(192):
    t=vec(j*.01)
    tau=impact-t
    yaw=2*torch.atan2(d.root_link_quat_w[:,3],d.root_link_quat_w[:,0])
    if j==100:
        f,root,*_=features(env,default)
        for group in range(4):
            pick=mask==group
            print('launch',group,torch.cat([root,f[:,3:6]*2.5],1)[pick].mean(0).tolist())
    if j>=165:
        f,root,tool,tv,normal=features(env,default)
        ball=ctl.goal+torch.tensor([-1.45,0.,-5.45],device=dev)*(-tau[:,None])
        err=tool-ball
        if j==165:
            best=torch.full_like(tau,10.)
            nearest=torch.zeros_like(err)
            nrm=torch.zeros_like(err)
            closest_t=vec(0)
        idx=err.norm(dim=1)<best
        best[idx]=err[idx].norm(dim=1)
        nearest[idx]=err[idx]
        nrm[idx]=normal[idx]
        closest_t[idx]=-tau[idx]
        if j in (177,178,179):
            print('at',j,'err',err[:128].mean(0).tolist(),'vel',tv[:128].mean(0).tolist(),'normal',normal[:128].mean(0).tolist())
    if j<100:
        q,_=ctl.step(t,tau,anchor,yaw,t>=.04,t<0,start)
        q[mask==1]=default
        q[mask==2]=default
        q[mask==3]=default
        if j==0: update_leg_pd_and_calf_effort(env,state,torch.where(mask==3,vec(43),vec(65)),torch.where(mask==3,vec(.58),vec(1.8)),vec(40.5),force=True)
        if j==80: update_leg_pd_and_calf_effort(env,state,torch.where(mask>=2,vec(43),vec(65)),torch.where(mask>=2,vec(.58),vec(1.8)),vec(40.5),force=True)
    else:
        if j==100: update_leg_pd_and_calf_effort(env,state,vec(43),vec(.58),vec(40.5),force=True)
        q,_=ctl.step(t,tau,anchor,yaw,t<0,t>=0,start)
    advance(env,q,round(.01/dt))
for group in range(4):
    pick=mask==group
    print('group',group,'distance',best[pick].mean().item(),'near',(best[pick]<.095).float().mean().item(),'delta',nearest[pick].mean(0).tolist(),'normal',nrm[pick].mean(0).tolist(),'time',closest_t[pick].mean().item())
os._exit(0)

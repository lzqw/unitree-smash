from native import create,advance
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import torch,os
from gait import walk
dev='cuda:0'
m=50
n=48*m
env=create(n,.002,15191)
from clean_highjump_controller import configure_env_actuators
configure_env_actuators(env,hip_thigh_nm=23.5,calf_nm=40.5,leg_kp=65.,leg_kd=1.8,piper_real_caps=True)
d=env.robot.data
default=d.default_joint_pos[0,env.joint_ids]
print('default',default)
g=torch.Generator(device=dev).manual_seed(2202)
ang=torch.linspace(0,6.283185,9,device=dev)[:8].repeat(6)
dist=torch.tensor([.03,.12,.23,.39,.51,.7],device=dev).repeat_interleave(8)
delta=torch.stack([dist*ang.cos(),dist*ang.sin()],1).repeat(m,1)
for k in range(5):
    env.reset()
    goal=delta+d.root_link_pos_w[:,:2]-env.scene.env_origins[:,:2]
    pars=torch.rand((m,9),device=dev,generator=g)
    pars=pars*torch.tensor([1.8,.24,.22,5.,.48,1.,.26,.24,1.9],device=dev)+torch.tensor([2.0,.08,.11,2.,.0,.25,-.04,-.12,-.35],device=dev)
    pars[0]=torch.tensor([3.25,.23,.21,4.,.22,.6,.12,.0,.45])
    a,b,c,e,f,h,l,o,r=pars.repeat_interleave(48,dim=0).T
    for j in range(101):
        t=torch.full((n,),j*.01,device=dev)
        yaw=2*torch.atan2(d.root_link_quat_w[:,3],d.root_link_quat_w[:,0])
        q,_=walk(env,default,t,1.78-t,goal,yaw,True,a,b[:,None],c[:,None],e[:,None],f[:,None],h,l[:,None],o[:,None],r[:,None])
        advance(env,q,5)
    pos=d.root_link_pos_w[:,:2]-env.scene.env_origins[:,:2]
    err=(pos-goal).norm(dim=1).reshape(m,6,8)
    yaw=yaw.abs().reshape(m,6,8)
    v=d.root_com_lin_vel_w[:,:2].norm(dim=1).reshape(m,6,8)
    score=(err.clamp_max(.65)+.13*yaw.clamp_max(2)+.1*v-.1*(err<.145)).mean((1,2))
    for r in [0,*score.topk(3,largest=False).indices.tolist()]:
        print('test',round(score[r].item(),3),pars[r].tolist(),'err',err[r].mean(1).tolist(),'hit',(err[r]<.16).sum(1).tolist(),'yaw/v',yaw[r].mean().item(),v[r].mean().item())
        if r==score.argmin(): print(pos[:48:2])
os._exit(0)

from native import create, advance, procedural
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import os,time,torch
n=3072
env=create(n,.002,1177)
d=env.robot.data
default=d.default_joint_pos[0,env.joint_ids]
limits=d.joint_pos_limits[0,env.joint_ids]
for i in range(2):
    env.reset()
    r=torch.rand(n,13,device='cuda')*2-1
    st=time.time()
    z=[]; feet=[]; tools=[]; vel=[]; up=[]
    for j in range(83):
        t=j*.02-1
        q=default+procedural(t,r)
        advance(env,q.clamp(limits[:,0],limits[:,1]),10)
        z.append(d.root_pos_w[:,2].clone())
        up.append(-d.projected_gravity_b[:,2].clone())
        feet.append(d.body_link_pos_w[:,env.foot_ids,2].amin(1))
        tools.append(d.body_link_pos_w[:,env.racket_body_id].clone())
        vel.append(d.body_link_lin_vel_w[:,env.racket_body_id].clone())
    z,feet,tools,vel,up=[torch.stack(x,dim=1) for x in [z,feet,tools,vel,up]]
    k=49
    score=(-(tools[:,k]-torch.tensor([.314,0,1.8],device='cuda')).norm(dim=-1)+feet[:,k].clamp(0,.12)+.5*up.amin(1)+.05*vel[:,k,0].clamp(-3,4)+z[:,-1].clamp_max(.27))
    print('time',time.time()-st,'peak',z.max().item(),'air',(feet[:,k]>.05).sum().item(),'tall',(tools[:,k,2]>1.7).sum().item(),'landed',((z[:,-1]>.21)&(up[:,-1]>.9)&(feet[:,k]>.05)).sum().item())
    ids=score.topk(5).indices
    print('top',r[ids],tools[ids,k],vel[ids,k],z[ids,::8],feet[ids,k],up[ids,-1])
os._exit(0)

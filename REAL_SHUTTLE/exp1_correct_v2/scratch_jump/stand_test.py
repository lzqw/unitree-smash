from native import create,advance
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True).app
import torch,os
from gait import walk
dev='cuda:0'
n=7
env=create(n,.002,15191)
d=env.robot.data
default=d.default_joint_pos[0,env.joint_ids]
env.reset()
goal=torch.tensor([[0,0],[.45,0],[-.45,0],[0,.45],[0,-.45],[.04,0],[0,0]],device=dev)
for j in range(102):
    t=torch.full((n,),j*.01,device=dev)
    yaw=2*torch.atan2(d.root_link_quat_w[:,3],d.root_link_quat_w[:,0])
    q,_=walk(env,default,t,1.78-t,goal,yaw,True)
    q[0]=default
    if j%10==0: print('pose',j,torch.cat([d.root_link_pos_w,d.projected_gravity_b],1).cpu().numpy().round(3))
    advance(env,q,5)
os._exit(0)

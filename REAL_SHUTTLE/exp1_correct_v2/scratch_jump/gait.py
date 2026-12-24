"""Analytic, shared diagonal trot. No learned parameters."""
import torch, math

def walk(env, default, t, remaining, anchor, yaw, active,
         freq=3.75, lift=.218, reach=.29, gain=5.17, brake=.346, turn=1.23, lean=.158, bend=.086, lead=1.293):
    d=env.robot.data
    delta=anchor-(d.root_link_pos_w-env.scene.env_origins)[:,:2]
    vel=d.root_com_lin_vel_w[:,:2]
    c,s=yaw.cos(),yaw.sin()
    def local(x):
        return torch.stack([x[:,0]*c+x[:,1]*s, x[:,1]*c-x[:,0]*s],1)
    err=local(delta)
    v=local(vel)
    cmd=err*gain-v*brake
    cmd=cmd/cmd.norm(dim=1,keepdim=True).clamp_min(1)
    mag=(err.norm(dim=1)*17-.95).clamp(0,1)
    fade=((t-.04)/.10).clamp(0,1)*((remaining-.844)/.16).clamp(0,1)*active
    phase=(2*math.pi*freq*(t-.04))[:,None]
    side=torch.tensor([1.,-1.,1.,-1.],device=v.device)
    front=torch.tensor([1.,1.,-1.,-1.],device=v.device)
    diag=side*front
    swing=phase.sin()*diag
    up=swing.clamp_min(0)*lift*mag[:,None]
    stride=-(phase+lead).cos()*diag*reach
    rot=-(yaw*turn+d.root_com_ang_vel_w[:,2]*.06).clamp(-.55,.55)[:,None]
    a=default.expand(len(delta),-1).clone()
    a[:,:4]+=fade[:,None]*(cmd[:,1:]+rot*front)*stride
    a[:,4:8]+=fade[:,None]*(lean+up-(cmd[:,:1]-rot*side)*stride)
    a[:,8:12]-=fade[:,None]*(bend+2*up)
    return a, (mag*fade>.05)

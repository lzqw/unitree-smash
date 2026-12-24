"""A single feedback policy per method. No learned feature extractor, teacher or residual action."""
import torch
from torch import nn

def features(env, default):
    d=env.robot.data
    q=d.joint_pos[:,env.joint_ids]-default
    v=d.joint_vel[:,env.joint_ids]
    root=d.root_link_pos_w-env.scene.env_origins
    tool=d.body_link_pos_w[:,env.racket_body_id]-env.scene.env_origins
    tv=d.body_link_lin_vel_w[:,env.racket_body_id]
    w,x,y,z=d.body_link_quat_w[:,env.racket_body_id].unbind(1)
    normal=torch.stack([1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)],1)
    f=torch.cat([d.projected_gravity_b,d.root_com_lin_vel_w*.4,d.root_com_ang_vel_w*.15,
                 q,v*.075,root[:,2:3]*2,tool-root,tv*.2,normal],1).clamp(-5,5)
    return f,root,tool,tv,normal

def observation(f,root,goal,t,prev,centers):
    phase=torch.exp(-((t[:,None]-centers)/.057).square())
    delta=goal-root
    delta=torch.stack([(delta[:,0]-.314)*3,delta[:,1]*4,(delta[:,2]-1.48)*3],1)
    return torch.cat([f,prev*.4,delta.clamp(-3,3),t[:,None],phase*2.5],1)

def joint_map(device):
    # Common motor modes for homologous joints plus independent differential modes.
    mat=torch.zeros((18,18),device=device)
    basis=torch.tensor([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]],device=device)
    for j,scales in enumerate([[.16,.12,.13,.10],[.62,.42,.14,.12],[1.1,.34,.18,.15]]):
        mat[4*j:4*j+4,4*j:4*j+4]=basis*torch.tensor(scales,device=device)[:,None]
    mat[12:,12:]=torch.diag(torch.tensor([.35,.76,.72,.38,.74,.45],device=device))
    return mat

def make_net(out):
    net=nn.Sequential(nn.Linear(107,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,out))
    nn.init.orthogonal_(net[-1].weight,gain=.02 if out==18 else 1.)
    nn.init.zeros_(net[-1].bias)
    return net

def target(action, matrix, default, limits):
    return (default+action.clamp(-1.6,1.6)@matrix).clamp(limits[:,0],limits[:,1])

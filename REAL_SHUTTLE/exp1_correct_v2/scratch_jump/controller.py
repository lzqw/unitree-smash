"""Evaluation adapter. Only the selected scratch actor is active during jump and return."""
import torch
from .policy import features, joint_map, make_net, observation, target
from .gait import walk

class Controller:
    def __init__(self, env, default, limits, trained):
        self.env=env
        self.default=default
        self.limits=limits
        self.net=make_net(18).to(default.device)
        self.net.load_state_dict(trained['actor'],strict=True)
        self.net.eval()
        self.matrix=joint_map(default.device)
        self.centers=torch.linspace(-.81,.65,30,device=default.device)
        self.q=default.expand(env.num_envs,-1).clone()
        self.prev=torch.zeros_like(self.q)
        self.goal=torch.zeros_like(self.q[:,:3])
        self.foot_peak=torch.zeros_like(self.q[:,0])
        self.flight=torch.zeros_like(self.foot_peak,dtype=torch.bool)
        self.root_peak=torch.zeros_like(self.foot_peak)
        self.aim_error=torch.zeros_like(self.foot_peak)

    def reset(self):
        self.prev.zero_()
        self.q[:]=self.default
        self.goal.zero_()
        self.foot_peak.zero_()
        self.flight.zero_()
        self.root_peak.zero_()
        self.aim_error.fill_(float('inf'))

    def step(self,t,remaining,anchor,yaw,move,jump,start):
        q,moving=walk(self.env,self.default,t,remaining,anchor,yaw,move)
        if jump.any():
            ticks=((t-start)*100).round().long()
            update=jump&(ticks%2==0)&(ticks<144)
            f,root,tool,_,_=features(self.env,self.default)
            if update.any():
                x=observation(f,root,self.goal,-remaining,self.prev,self.centers)
                mu=self.net(x)
                self.prev[update]=mu[update].clamp(-1.6,1.6)
                self.q[update]=target(mu,self.matrix,self.default,self.limits)[update]
            settle=((ticks-143)/20.).clamp(0,1)[:,None]
            q=torch.where(jump[:,None],torch.lerp(self.q,self.default,settle),q)
            if hasattr(self.env,"flight_qualified"):
                self.flight |= self.env.flight_qualified & jump
            feet=self.env.robot.data.body_link_pos_w[:,self.env.foot_ids,2].amin(1)
            self.foot_peak[jump]=torch.maximum(self.foot_peak,feet)[jump]
            self.root_peak[jump]=torch.maximum(self.root_peak,root[:,2])[jump]
            airborne=jump&(feet>.045)&(remaining.abs()<.1)
            self.aim_error[airborne]=torch.minimum(self.aim_error,(tool-self.goal).norm(dim=1))[airborne]
        return q,moving

    def diagnostic(self,i):
        err=self.aim_error[i].item()
        return dict(qualified_flight_during_jump=bool(self.flight[i].item()),
                    peak_min_foot_z_m=round(self.foot_peak[i].item(),5),
                    peak_root_z_m=round(self.root_peak[i].item(),5),
                    min_airborne_goal_distance_m=round(err,5) if err<float('inf') else None)

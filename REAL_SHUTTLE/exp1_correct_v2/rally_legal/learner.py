"""PPO-Clip + GAE and optional least squares adversarial motion prior."""
from scratch_jump.policy import make_net
import torch,math
from torch import nn
dev='cuda:0'
class MotionPrior:
    def __init__(self,ref):
        self.mean=ref.mean(0)
        self.std=ref.std(0).clamp_min(.08)
        self.ref=self.norm(ref)
        self.net=nn.Sequential(nn.Linear(110,128),nn.LeakyReLU(.2),nn.Linear(128,64),
                               nn.LeakyReLU(.2),nn.Linear(64,1)).to(dev)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=2e-4)
        self.replay=None
    def norm(self,x): return ((x-self.mean)/self.std).clamp(-5,5)
    def update(self,pairs):
        def sample(x,count=1024):
            return x[torch.randint(len(x),(count,),device=dev)]
        neg=self.norm(pairs.flatten(0,1))
        for _ in range(20):
            pos=sample(self.ref).requires_grad_()
            fake=sample(neg) if self.replay is None else torch.cat([sample(neg,512),sample(self.replay,512)])
            y=self.net(pos); z=self.net(fake)
            grad=torch.autograd.grad(y.sum(),pos,create_graph=True)[0]
            loss=.5*((y-1).square().mean()+(z+1).square().mean())+5.*grad.square().sum(1).mean()
            self.opt.zero_grad(set_to_none=True); loss.backward();self.opt.step()
        with torch.no_grad():
            now=sample(neg,8192)
            self.replay=now if self.replay is None else torch.cat([now,self.replay[:57344]])
            scores=self.net(neg).view(pairs.shape[:2])
            return (1-.25*(scores-1).square()).clamp(0,1),[loss.item(),y.mean().item(),z.mean().item()]

class Learner:
    def __init__(self,name,seed):
        self.name=name
        self.rng=torch.Generator(device=dev).manual_seed(seed+932)
        torch.manual_seed(seed)
        self.pi=make_net(18).to(dev)
        self.value=make_net(1).to(dev)
        self.opt=torch.optim.Adam(self.pi.parameters(),lr=3e-4,eps=1e-5)
        self.critic=torch.optim.Adam(self.value.parameters(),lr=1e-3)
        self.best=-float('inf')
    def update(self,x,u,mu,rew,sigma,frac):
        with torch.no_grad():
            v=self.value(x).squeeze(-1)
            adv=torch.zeros_like(v)
            a=nv=0.
            for j in reversed(range(len(x))):
                a=rew[j]+.995*nv-v[j]+.995*.965*a
                adv[j]=a
                nv=v[j]
            ret=(adv+v).flatten()
            advantage=((adv-adv.mean())/adv.std().clamp_min(1e-6)).flatten()
            x,u,mu=[t.flatten(0,1) for t in (x,u,mu)]
            lp_old=-.5*((u-mu)/sigma).square().sum(-1)
        self.opt.param_groups[0]['lr']=2.8e-4*(sigma/.22)*(1-.40*frac)
        stop=False
        for epoch in range(5):
            for ids in torch.randperm(len(x),device=dev,generator=self.rng).split(4096):
                b=x[ids]
                loss=(self.value(b).squeeze(-1)-ret[ids]).square().mean()
                self.critic.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(self.value.parameters(),1.);self.critic.step()
                if stop: continue
                pred=self.pi(b)
                lograt=-.5*((u[ids]-pred)/sigma).square().sum(-1)-lp_old[ids]
                rat=lograt.clamp(-10,10).exp()
                a=advantage[ids]
                obj=-torch.min(rat*a,rat.clamp(.8,1.2)*a).mean()+.001*pred.square().mean()
                self.opt.zero_grad(set_to_none=True);obj.backward()
                nn.utils.clip_grad_norm_(self.pi.parameters(),.5);self.opt.step()
            with torch.no_grad():
                kl=.5*((self.pi(x)-mu)/sigma).square().sum(-1).mean().item()
                if not math.isfinite(kl): raise RuntimeError('invalid PPO update')
                stop=kl>.025
        return kl


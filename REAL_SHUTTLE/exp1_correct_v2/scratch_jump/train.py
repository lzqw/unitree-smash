"""Matched on-policy PPO and AMP. Use only the calibrated physical asset and nominal ground reset."""
from native import create, advance, procedural
from isaaclab.app import AppLauncher
import argparse,os,json,math,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,required=True)
p.add_argument('--iters',type=int,default=450)
p.add_argument('--seed',type=int,default=78131)
p.add_argument('--lanes',type=int,default=1024)
p.add_argument('--dt',type=float,default=.002)
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
out=args.output.resolve()
out.mkdir(parents=True,exist_ok=True)
if (out/'history.jsonl').exists(): raise RuntimeError('Choose a fresh training directory')
app=AppLauncher(args).app
import torch
from torch import nn
from policy import make_net, features, observation, joint_map, target
torch.manual_seed(args.seed)
torch.set_float32_matmul_precision('high')
dev='cuda:0'
n=args.lanes
N=n*2
env=create(N,args.dt,args.seed)
d=env.robot.data
default=d.default_joint_pos[0,env.joint_ids].clone()
limits=d.joint_pos_limits[0,env.joint_ids].clone()
matrix=joint_map(dev)
centers=torch.linspace(-.81,.65,30,device=dev)
steps=round(.02/args.dt)
def move(q): advance(env,q,steps)
def save(obj,name):
    tmp=out/(name+'.tmp')
    torch.save(obj,tmp)
    tmp.replace(out/name)
def reset():
    env.reset()
    for _ in range(10): move(default.expand(N,-1))
def metric(root,tool,tv,normal,goal):
    dist=(tool-goal).norm(dim=1)
    feet=d.body_link_pos_w[:,env.foot_ids,2].amin(1)
    speed=tv[:,0]
    return dist,feet,speed

# Generate demonstration pairs by simulating an analytic family of timed splines.
# Only AMP has access to these transitions. No external checkpoint or test trajectory.
@torch.no_grad()
def demos():
    reset()
    r=torch.rand(N,13,device=dev)*2-1
    frames=[]; ok=torch.ones(N,dtype=torch.bool,device=dev)
    for j in range(73):
        t=j*.02-.80
        f,root,tool,tv,normal=features(env,default)
        frames.append(f)
        ok &= (root[:,2]>.105)&(f[:,2]<-.70)
        if j==40:
            goal=torch.tensor([.314,0.,1.8],device=dev)
            dist,feet,speed=metric(root,tool,tv,normal,goal)
            good=(feet>.075)&(tool[:,2]>1.58)&(speed>0)&(root[:,2]>.41)
            rank=-dist+.05*speed.clamp(0,3)+.2*normal[:,0].abs()
        q=default+procedural(t,r)
        move(q.clamp(limits[:,0],limits[:,1]))
    valid=good&ok&(root[:,2]>.19)&(f[:,2]<-.92)
    idx=torch.where(valid)[0]
    idx=idx[rank[idx].argsort(descending=True)[:128]]
    print('procedural references',len(idx),'peak foot clearances',feet[idx].mean().item(),flush=True)
    if len(idx)<8: raise RuntimeError('Not enough valid reference jumps')
    clips=torch.stack(frames)[:,idx]
    save(dict(clips=clips,parameters=r[idx],fps=50),'procedural.pt')
    return torch.cat([clips[:-1],clips[1:]],-1).flatten(0,1)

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
    def __init__(self,name):
        self.name=name
        torch.manual_seed(args.seed)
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
                a=rew[j]+.99*nv-v[j]+.99*.96*a
                adv[j]=a
                nv=v[j]
            ret=(adv+v).flatten()
            advantage=((adv-adv.mean())/adv.std().clamp_min(1e-6)).flatten()
            x,u,mu=[t.flatten(0,1) for t in (x,u,mu)]
            lp_old=-.5*((u-mu)/sigma).square().sum(-1)
        self.opt.param_groups[0]['lr']=2.5e-4*(sigma/.25)*(1-.65*frac)
        stop=False
        for epoch in range(5):
            for ids in torch.randperm(len(x),device=dev).split(4096):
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

@torch.no_grad()
def rollout(i,det):
    reset()
    frac=min(1.,i/(args.iters*.75))
    # Independent task-space high clears, no benchmark serves in training.
    rng=torch.Generator(device=dev).manual_seed(972901 if det else args.seed+100+i)
    rand=torch.rand((n,4),device=dev,generator=rng)*2-1
    width=1. if det else .20+.80*frac
    goal=torch.stack([.314+.09*width*rand[:,0],.14*width*rand[:,1],1.80+.10*width*rand[:,2]],1).repeat(2,1)
    start=(.79+.01*rand[:,3]).repeat(2)
    prev=torch.zeros((N,18),device=dev)
    alive=torch.ones(N,device=dev,dtype=torch.bool)
    sigma=.23-.165*frac
    frames=[]; obs=[]; act=[]; means=[]; rewards=[]
    f,root,tool,tv,normal=features(env,default)
    frames.append(f[n:])
    for j in range(72):
        t=j*.02-start
        x=observation(f,root,goal,t,prev,centers)
        mu=torch.cat([agent.pi(xx) for agent,xx in zip(agents,x.chunk(2))])
        u=mu if det else mu+sigma*torch.randn((n,18),device=dev,generator=rng).repeat(2,1)
        move(target(u,matrix,default,limits))
        f,root,tool,tv,normal=features(env,default)
        frames.append(f[n:])
        t=t+.02
        h=root[:,2]; up=-f[:,2]
        dist,feet,vx=metric(root,tool,tv,normal,goal)
        ok=(h>.095)&(up>.45)
        fail=alive&~ok
        alive &= ok
        def bell(center,spread): return torch.exp(-((t-center)/spread).square())
        # Task terms use only robot state, impact goal and clock, never demonstration poses.
        crouch=bell(-.41,.105); drive=bell(-.265,.072); air=bell(0.,.15)
        strike=bell(0.,.044)
        recover=((t-.19)/.19).clamp(0,1)
        rise=(d.root_com_lin_vel_w[:,2]/2.2).clamp(-1.3,1.3)
        height=((h-.28)/.35).clamp(-.5,1.25)
        near=torch.exp(-(dist/(.26-.135*frac)).square())
        aim=(normal[:,0]-.24*normal[:,2]).abs().clamp_max(1.)
        speed=(vx/4.).clamp(-.7,1.2)
        clear=(feet>.045).float()
        pose=torch.exp(-8*f[:,:2].square().sum(1))
        settle=torch.exp(-2*f[:,3:6].square().sum(1)-.8*f[:,6:9].square().sum(1)-10*(h-.29).square())
        rew=(.06*pose + .21*crouch*torch.exp(-((h-.178)/.07).square())
            +.68*drive*rise+.86*air*height+.24*air*clear*pose
            +air*(.33*torch.exp(-(dist/.35).square())+.14*aim)
            +strike*(1.8*near+.7*speed+.6*aim+2.2*near*clear*(1+speed)*aim)
            +.40*recover*settle*pose-.018*(u-prev).square().mean(1)-.012*u.square().mean(1))
        rewards.append(rew*alive-4.*fail.float())
        obs.append(x);act.append(u);means.append(mu)
        prev=u.clamp(-1.6,1.6)
        if j==38:
            impact=torch.stack([h,feet,dist,vx,tool[:,2],clear,(clear.bool()&(dist<.14)&(vx>1)).float()],1)
    rew=torch.stack(rewards)
    stats=[]
    for a,b,c in zip(impact.chunk(2),alive.chunk(2),rew.sum(0).chunk(2)):
        stats.append([round(z,5) for z in [c.mean().item(),*a.mean(0).tolist(),b.float().mean().item()]])
    return torch.stack(obs),torch.stack(act),torch.stack(means),rew,torch.stack(frames),sigma,stats

agents=[Learner('ppo'),Learner('amp')]
config=dict(seed=args.seed,lanes_per_method=n,iterations=args.iters,physics_dt=args.dt,
            control_dt=.02,initialization='random',policy='one MLP, 18 joint target modes',demo='procedural PhysX splines',
            train_task='timed airborne racket interception, forward swing and landing',style_weight=.24)
(out/'config.json').write_text(json.dumps(config,indent=2))
for agent in agents:
    save(agent.pi.state_dict(),agent.name+'_initial.pt')
prior=MotionPrior(demos())
print('metrics: task return, root z, min foot z, target error, racket vx, racket z, airborne fraction, airborne near forward fraction, upright survival')
start=time.time()
for i in range(args.iters+1):
    for det in ([True,False] if i%15==0 or i==args.iters else [False]):
        if not det and i==args.iters: break
        x,u,mu,r,frames,sigma,stats=rollout(i,det)
        entry=dict(i=i,validation=det,ppo=stats[0],amp=stats[1],elapsed=round(time.time()-start,1))
        if det:
            for agent,summary in zip(agents,stats):
                if summary[0]>agent.best and i>0:
                    agent.best=summary[0]
                    save(dict(actor=agent.pi.state_dict(),method=agent.name,iteration=i,config=config,validation=summary),agent.name+'_best.pt')
        else:
            style,dl=prior.update(torch.cat([frames[:-1],frames[1:]],2))
            r[:,n:]+=.24*style
            entry.update(style=style.mean().item(),disc=dl)
            entry['kl']=[a.update(xx,uu,mm,rr,sigma,i/args.iters) for a,xx,uu,mm,rr in zip(agents,x.chunk(2,1),u.chunk(2,1),mu.chunk(2,1),r.chunk(2,1))]
            if (i+1)%15==0 or i+1==args.iters:
                save(dict(net=prior.net.state_dict(),mean=prior.mean,std=prior.std,updates=i+1),'discriminator.pt')
                for a in agents:
                    save(dict(actor=a.pi.state_dict(),method=a.name,iteration=i+1,config=config),a.name+'_last.pt')
        with (out/'history.jsonl').open('a') as fp: fp.write(json.dumps(entry,allow_nan=False)+'\n')
        if det or i%5==0: print(entry,flush=True)
print('TRAINING COMPLETE',flush=True)
os._exit(0)

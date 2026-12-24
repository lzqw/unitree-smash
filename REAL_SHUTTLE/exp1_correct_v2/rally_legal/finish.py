"""Second stage of single-actor PPO or AMP, sharing a physics task, schedule, and seeds."""
from court import Court,build,torch,BASE,ROOT
from scratch_jump.policy import observation,features,joint_map,target
from learner import Learner,MotionPrior
from isaaclab.app import AppLauncher
import argparse,os,sys,traceback,time,math,json,hashlib
import numpy as np
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--method',choices=['ppo','amp'],required=True)
p.add_argument('--out',type=Path,default=Path('run'))
p.add_argument('--seed',type=int,default=42741)
p.add_argument('--lanes',type=int,default=1024)
p.add_argument('--updates',type=int,default=260)
p.add_argument('--resume',action='store_true')
AppLauncher.add_app_launcher_args(p)
args=p.parse_args()
method=args.method
out=args.out.resolve()
out.mkdir(parents=True,exist_ok=True)
log=out/(method+'.jsonl')
resume=out/(method+'_resume.pt')
if log.exists() and not args.resume:raise RuntimeError('Use an empty output or resume this run')
def guard(event,data):
    if event=='open' and isinstance(data[0],str) and data[0].lower().endswith(('.pt','.pth','.ckpt','.onnx','.safetensors')):
        f=Path(data[0]).resolve()
        if (ROOT in f.parents or 'supermimic_e1_v2_recovery_scale' in f.parts) and f != resume and f != BASE/'rally_legal/run'/(method+'_resume.pt'):
            raise RuntimeError('Unexpected model file '+str(f))
sys.addaudithook(guard)
app=AppLauncher(args).app
dev='cuda:0'
n=args.lanes
torch.set_float32_matmul_precision('high')
def save(data,file):
    tmp=file.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(file)
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()

@torch.inference_mode()
def rollout(i,val):
    progress=1. if val else (i-260)/160
    gen=torch.Generator(device=dev).manual_seed(138220 if val else args.seed+9000+i)
    c.reset(gen,val,1.)
    sigma=.123-.095*min(1.,progress/.90)
    f,root,tool,tv,normal=features(env,c.default)
    prev=torch.zeros(n,18,device=dev)
    alive=torch.ones(n,dtype=torch.bool,device=dev)
    observations=[];actions=[];means=[];rewards=[];frames=[f]
    stable=c.z.clone();longest=c.z.clone()
    # Aim a forward/downward return by meeting the descending shuttle with a tilted face.
    face=c.z.new_tensor([1.,0.,0.])
    desired=c.goal-.0256*face
    after=c.z.clone()
    fine=val or progress>=.80
    for j in range(108):
        t=j*.02-c.rem
        if j<72:
            x=observation(f,root,c.goal,t,prev,centers)
            mu=agent.pi(x)
            u=mu if val else mu+sigma*torch.randn(mu.shape,device=dev,generator=gen)
            q=target(u,matrix,c.default,c.limits)
            observations.append(x);actions.append(u);means.append(mu)
        else:
            q=torch.lerp(last,c.default,min(1.,(j-71.5)/10.))
        c.step(q,j,fine)
        f,root,tool,tv,normal=features(env,c.default)
        t=t+.02
        h=root[:,2]
        feet=c.d.body_link_pos_w[:,env.foot_ids,2].amin(1)
        up=-f[:,2]
        safe=(h>.12)&(up>.57)&~c.ground
        fail=alive&~safe
        alive &= safe
        pose=torch.exp(-9*f[:,:2].square().sum(1))
        vel=c.d.root_com_lin_vel_w
        ang=c.d.root_com_ang_vel_w
        settle=torch.exp(-2*vel.square().sum(1)-.22*ang.square().sum(1)-25*(h-.29).square())*pose
        landed=(feet<.04)&(t>.185)
        steady=landed&alive&(up>.966)&(vel[:,:2].norm(dim=1)<.3)&(ang.norm(dim=1)<1.)&(c.d.joint_vel.abs().amax(1)<1.)
        stable=torch.where(steady,stable+.02,0.)
        longest=torch.maximum(longest,stable)
        if j>=72:
            after+=.04*settle*alive-4.*fail
            continue
        frames.append(f)
        def bell(center,w):return torch.exp(-((t-center)/w).square())
        strike=bell(0.,.037)
        air=bell(0.,.14)
        takeoff=bell(-.255,.078)
        clear=(feet>.055).float()
        height=torch.exp(-((h-.54)/.17).square())
        dist=(tool-desired).norm(dim=1)
        near=torch.exp(-(dist/(.215-.118*min(progress*1.55,1.))).square())
        # Orienting an unoriented racket plane uses the squared cosine.
        align=(normal*face).sum(1).square().clamp_max(1.)
        pitch=torch.exp(-8*(1-align))
        # Give a gradient even when the racket is far from vertical and all shots dive.
        angle_cost=(normal[:,2]+.015).abs()+.3*normal[:,1].abs()
        swing=(tv[:,0]/4.4).clamp(-.75,1.3)
        tilt=torch.exp(-4*f[:,:2].square().sum(1))
        recovery=((t-.17)/.18).clamp(0,1)
        task=(.06*pose+.20*bell(-.41,.1)*torch.exp(-((h-.18)/.075).square())
              +.67*takeoff*(vel[:,2]/2.05).clamp(-1.,1.23)
              +air*(.52*height+.27*clear*pose+.36*torch.exp(-(dist/.33).square())+.21*align)
              +strike*(1.45*near+.60*swing+.65*align+.6*pitch+2.2*near*clear*(1+swing)*(.30+.70*pitch))
              +.50*recovery*settle+.13*recovery*tilt
              -.02*(u-prev).square().mean(1)-.013*u.square().mean(1))
        # Keep the body and clamp on our side even during follow-through.
        # Shape the jump toward the shared anchor to avoid a forward dive.
        hold=torch.exp(-((root[:,0]-.78)/.225).square()-.45*vel[:,0].square())
        margin=((c.front-1.37)/.18).clamp(0.,2.)
        task+=.19*hold-.43*margin*(~c.landed)
        task-=air*(1.2-.7*progress)*angle_cost
        rewards.append(task*alive-5.*fail)
        prev=u.clamp(-1.6,1.6)
        if j==38:
            impact=torch.stack([dist,h,clear,tv[:,0],normal[:,0]*normal[:,2],pitch],1)
        if j==71:last=q
    r=torch.stack(rewards)
    # Native, force-confirmed racket hits and actual simulated trajectory outcomes.
    v=c.vout
    vx,vy,vz=v.unbind(1)
    airborne=c.air&c.hit
    own=c.max_front<=1.50
    string=airborne&c.string&(c.at_hit<=1.50)
    forward=string&(vx>0)
    speed=v.norm(dim=1)
    attack=forward&(speed>=5.)&(vz<=-1.)
    net=forward&c.cross&own
    target_hit=net&c.target
    recovered=alive&(longest>=.799)
    complete=attack&target_hit&recovered
    direction=torch.exp(-((vz+2.35)/2.4).square()-(vy/2.6).square())
    placement=torch.exp(-((c.landing[:,0]-3.)/1.6).square()-(c.landing[:,1]/1.4).square())
    # Credit delayed outcomes to the swing, and the post-policy recovery to the landing.
    bonus=(1.4*airborne+1.6*string+string*(vx/2.).clamp(-.6,4.)
           +forward*(1.+1.5*direction+.7*(speed/6.).clamp_max(1.5))
           +2.*attack+3.*net+2.*net*c.landed*placement+4.*target_hit+4.*target_hit*attack+6.*complete)
    # Shape flight before a first successful crossing. This ballistic height estimate
    # is a training reward only. Bonuses for net/target still require PhysX events.
    dt_to_net=(1.525-c.goal[:,0])/vx.clamp_min(1.)
    predicted=c.goal[:,2]+vz*dt_to_net-4.905*dt_to_net.square()
    clearance=((predicted-1.53)/.8).clamp(-1.4,.16)
    angle=torch.atan2(vz,vx.clamp_min(.05))
    quality=3.0-2.3*(angle+.26).abs()-1.2*((speed-9.)/9.).abs()-.25*vy.abs()
    bonus+=forward*(2.5*clearance+quality+2.5*direction)
    r[38]+=bonus-4.*(~own)-4.*(c.max_front-1.43).clamp(0,.5)
    r[-1]+=after+2.5*alive+3.*recovered+2.*longest.clamp_max(.8)+4.*complete
    stats={k:round(x.float().mean().item(),6) for k,x in dict(
        reward=r.sum(0),hit=c.hit,air_hit=airborne,center=string,forward=forward,attack=attack,net=net,
        own=own,front=c.max_front,prehit_invasion=c.at_hit>1.50,target=target_hit,stable=recovered,complete=complete,body=c.ground,alive=alive,
        landed_ball=c.landed,dist=impact[:,0],root_z=impact[:,1],airborne=impact[:,2],vx=impact[:,3],
        inclination=impact[:,4],face=impact[:,5],impact_reward=bonus).items()}
    stats['fine']=fine
    stats['task_hash']=hashlib.sha256(torch.cat([c.goal,c.rem[:,None],observations[0]],1).cpu().numpy().tobytes()).hexdigest()
    return torch.stack(observations),torch.stack(actions),torch.stack(means),r,torch.stack(frames),sigma,stats

def main():
    global env,c,agent,centers,matrix
    env=build(n,args.seed)
    c=Court(env)
    path=out/'handoffs.npz'
    with torch.inference_mode():
        if not path.exists():
            c.approach()
            np.savez(path,train=c.starts[0].cpu().numpy(),validation=c.starts[1].cpu().numpy())
        else:
            with np.load(path) as data:c.starts=[torch.tensor(data[k],device=dev) for k in ['train','validation']]
    matrix=joint_map(dev)
    centers=torch.linspace(-.81,.65,30,device=dev)
    agent=Learner(method,args.seed)
    params=json.loads((out/'config.json').read_text())
    assert args.updates==params['iterations']==420 and n==params['lanes_per_method']
    assert args.seed==params['seed'] and args.resume and sha(path)==params['handoff_sha256']
    for name,digest in params['sources'].items():assert sha(BASE/name)==digest,name
    prior=None
    if method=='amp':
        clips=torch.tensor(np.load(out/'reference.npz')['clips'],device=dev)
        prior=MotionPrior(torch.cat([clips[:-1],clips[1:]],2).flatten(0,1))
    start=0
    if args.resume:
        ck=torch.load(resume,weights_only=True,map_location=dev)
        assert ck['config']==params and ck['method']==method
        start=ck['iteration']
        source=ck['stage_one_resume_sha256']
        assert start>=260 and source==sha(BASE/'rally_legal/run'/(method+'_resume.pt'))
        for name in ('pi','value','opt','critic'):getattr(agent,name).load_state_dict(ck[name])
        agent.rng.set_state(ck['rng'].cpu())
        torch.cuda.set_rng_state(ck['cuda'].cpu())
        if prior:
            prior.net.load_state_dict(ck['D']);prior.opt.load_state_dict(ck['Dopt']);prior.replay=ck['replay']
        log.write_text(''.join(l+'\n' for l in log.read_text().splitlines() if json.loads(l)['i']<start or (json.loads(l)['i']==260 and json.loads(l)['validation'])))
    else:
        save(agent.pi.state_dict(),out/(method+'_initial.pt'))
    t0=time.time()-json.loads(log.read_text().splitlines()[-1])['elapsed']
    for i in range(start,args.updates+1):
        for val in ([True,False] if (i%20==0 and i>260) or i==args.updates else [False]):
            if i==args.updates and not val:break
            x,u,mu,rewards,frames,sigma,stats=rollout(i,val)
            row=dict(i=i,validation=val,**stats)
            if val:
                row['score']=round(10*stats['complete']+4*stats['target']+stats['attack']+stats['net']+
                    .30*stats['forward']+.15*stats['center']+.20*stats['stable']-.15*stats['body'],8)
                save(dict(actor=agent.pi.state_dict(),config=params,method=method,iteration=i,validation=row),
                     out/f'{method}_iter{i:03}.pt')
            else:
                r=rewards.clone()
                if prior:
                    style,disc=prior.update(torch.cat([frames[:-1],frames[1:]],2))
                    r+=.24*style
                    row.update(style=style.mean().item(),disc=disc)
                row['kl']=agent.update(x.clone(),u.clone(),mu.clone(),r,sigma,(i-260)/160)
                if (i+1)%10==0 or i+1==args.updates:
                    ck=dict(config=params,method=method,iteration=i+1,stage_one_resume_sha256=source,rng=agent.rng.get_state(),cuda=torch.cuda.get_rng_state())
                    ck.update({name:getattr(agent,name).state_dict() for name in ('pi','value','opt','critic')})
                    if prior:ck.update(D=prior.net.state_dict(),Dopt=prior.opt.state_dict(),replay=prior.replay)
                    save(ck,resume)
            row['elapsed']=round(time.time()-t0,2)
            with log.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            if val or i%5==0:print(method,row,flush=True)
    if prior:save(dict(net=prior.net.state_dict(),mean=prior.mean,std=prior.std),out/'discriminator.pt')
    print(method,'TRAINING COMPLETE',flush=True)
try:main()
except BaseException:
    traceback.print_exc()
    os._exit(1)
os._exit(0)

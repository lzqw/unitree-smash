"""Ball-inclusive PhysX training. Sampling of rewards is separate from official adjudication."""
from pathlib import Path
import sys, json, os
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from scratch_jump.native import ROOT

def build(n,seed):
    import torch
    from quadsmash.tasks.stand.full_racket_env_v4 import full_racket_cfg
    from quadsmash.tasks.stand.ball_env import BallEnv
    from clean_highjump_controller import apply_robot_usd_override,resolve_robot_usd_override,configure_env_actuators
    cfg=full_racket_cfg(n,.002)
    cfg.scene.env_spacing=0.
    cfg.ground_size_m=(64.,64.,.1)
    cfg.seed=seed
    cfg.drag_k_per_m=1./4.1
    apply_robot_usd_override(cfg,resolve_robot_usd_override('measured_calibrated'))
    env=BallEnv(cfg)
    env.reset()
    env.pd=configure_env_actuators(env,hip_thigh_nm=23.5,calf_nm=40.5,leg_kp=43.,leg_kd=.58,piper_real_caps=True)
    return env

import numpy as np
def serves(validation):
    from real_shuttle_trajectories import convert_cases_to_real_highclear_batch
    if validation:
        spec=ROOT/'experiments/E1_v2_approach_scale/P27_push85/val256_strict.spec.json'
    else:
        spec=ROOT/'unitree_smash/reports/G07_full_racket_v4/protocol_frozen01/training_cases.json'
    cases=json.loads(spec.read_text())['cases']
    if validation:
        cases=sum([[v for v in cases if v['panel']==p][:64] for p in ['A','B']],[])
    assert len(cases)==128
    rem=.783
    bank=convert_cases_to_real_highclear_batch(cases,handoff_slice_rem_s=rem,intercept_x_override=1.10)
    data=[v['launch']['position_m']+v['launch']['velocity_mps']+v['prediction_only']['intercept_position_m'] for v in bank]
    return [v['case_id'] for v in bank],np.array(data)

import torch
class Court:
    def __init__(self,env):
        self.env=env
        self.n=env.num_envs
        self.dev=env.device
        self.r=env.robot
        self.d=self.r.data
        self.default=self.d.default_joint_pos[0,env.joint_ids].clone()
        self.limits=self.d.joint_pos_limits[0,env.joint_ids].clone()
        self.sim=env.sim.get_physics_context()._physx_sim_interface
        self.time=0.
        self.anchor=torch.tensor([.7863749327659607,.009827593341469765],device=self.dev)
        self.ids=[];self.bank=[]
        for val in (False,True):
            ids,bank=serves(val)
            self.ids.append(ids)
            self.bank.append(torch.tensor(bank,device=self.dev,dtype=torch.float))
        assert set(self.ids[0]).isdisjoint(self.ids[1])
        self.sh=env.shuttle
        self.cv=env.shuttle_contact.contact_physx_view
        self.z=torch.zeros(self.n,device=self.dev)
        self.axis=self.z.new_tensor([1.,0.,0.])
        self.arm=torch.tensor(env.joint_ids,device=self.dev)
        self.default_root=self.d.default_root_state.clone()
        self.default_root[:,:2]+=self.anchor
        self.origins=env.scene.env_origins
        assert self.origins.abs().max().item()==0
        # Identical measured robot and fixture collision proxies to FullRacketEnvV4.
        from quadsmash.tasks.stand.visual_geometry import collision_proxy_corners
        from isaacsim.core.utils.stage import get_current_stage
        from quadsmash.physics.court_v4 import load_court
        assert load_court()['net_plane_x_m']==1.5
        ids,points,_=collision_proxy_corners(get_current_stage(),self.r)
        self.safety_ids=torch.as_tensor(ids,device=self.dev)
        self.corners=torch.as_tensor(points,dtype=torch.float32,device=self.dev)[None]

    def front_limit(self):
        from quadsmash.physics.native import quat_rotate
        rot=self.d.body_link_quat_w[:,self.safety_ids,None,:]
        pos=self.d.body_link_pos_w[:,self.safety_ids,None,:]
        return (quat_rotate(rot,self.corners)[...,0]+pos[...,0]).amax((1,2))

    def place(self,root,q,v):
        self.env.scene.reset()
        self.r.write_root_state_to_sim(root)
        self.r.write_joint_state_to_sim(q,v)
        self.r.set_joint_position_target(q)
        self.r.write_data_to_sim()
        self.env.sim.forward()
        self.r.update(.002)

    def command(self,q):
        self.r.set_joint_position_target(q,joint_ids=self.env.joint_ids)
        self.r.write_data_to_sim()

    def advance(self,dt):
        self.sim.simulate(dt,self.time)
        self.sim.fetch_results()
        self.time+=dt

    def joints_only(self,q,count):
        self.command(q)
        for _ in range(count):self.advance(.002)
        self.r.update(.002*count)

    def approach(self):
        """Cache physical handoffs from a shared analytic approach on independently sampled starts."""
        from clean_highjump_controller import update_leg_pd_and_calf_effort
        from scratch_jump.gait import walk
        g=torch.Generator(device=self.dev).manual_seed(651832)
        def rand():return torch.rand(self.n,device=self.dev,generator=g)
        def pd(k,d):
            update_leg_pd_and_calf_effort(self.env,self.env.pd,self.z+k,self.z+d,self.z+40.5,force=True)
        pd(65.,1.8)
        self.starts=[]
        for val in [False,True]:
            pool=[]
            for _ in range(2 if val else 4):
                root=self.default_root.clone()
                angle=rand()*6.283185
                radius=torch.where(rand()<.42,.054*rand(),.055+.57*rand())
                delta=torch.stack([angle.cos(),angle.sin()],1)*radius[:,None]
                delta[:,0].clamp_max_(.368)
                root[:,:2]+=delta
                self.place(root,self.d.default_joint_pos,self.d.default_joint_vel)
                duration=(rand()*20).long()+91
                t0=duration*.01
                start=.778+.010*rand()
                anchor=self.anchor.expand(self.n,-1)
                for j in range(112):
                    t=self.z+j*.01
                    yaw=2*torch.atan2(self.d.root_link_quat_w[:,3],self.d.root_link_quat_w[:,0])
                    if j>=91:
                        ok=(duration==j)&((self.d.root_link_pos_w[:,:2]-anchor).norm(dim=1)<=.16)&(self.d.projected_gravity_b[:,2]<-.93)
                        pool.append(torch.cat([self.d.root_state_w,self.d.joint_pos,self.d.joint_vel,start[:,None],radius[:,None]],1)[ok].clone())
                    q,_=walk(self.env,self.default,t,t0+start-t,anchor,yaw,t>=.04)
                    self.joints_only(q,5)
            self.starts.append(torch.cat(pool))
            print('handoffs',val,self.starts[-1].shape,flush=True)
        pd(43.,.58)

    def reset(self,rng,validation,progress):
        def pick(x):return x[torch.randint(len(x),(self.n,),generator=rng,device=self.dev)]
        pool=self.starts[int(validation)]
        if not validation and progress<.45:pool=pool[pool[:,-1]<.058+progress*.98]
        start=pick(pool)
        self.place(start[:,:13],start[:,13:31],start[:,31:49])
        self.rem=start[:,-2]
        row=pick(self.bank[int(validation)]).clone()
        if not validation:
            # Narrow the distribution by shifting the entire flight laterally/vertically early on.
            width=.23+.77*min(1.,progress/.5)
            shift=(self.z.new_tensor([0.,1.8])-row[:,7:])*(1.-width)
            row[:,1:3]+=shift
            row[:,7:]+=shift
        self.goal=row[:,6:].clone()
        state=self.sh.data.default_root_state.clone()
        vel=row[:,3:6]
        dt=(.783-self.rem)[:,None]
        state[:,:3]=row[:,:3]+dt*vel
        state[:,7:10]=vel+dt*(vel.new_tensor([0.,0.,-9.81])-vel.norm(dim=1,keepdim=True)*vel/4.1)
        self.sh.write_root_state_to_sim(state)
        self.sh.update(.002)
        self.shuttle_origin=state[:,:3].clone()
        self.hit=self.z.bool()
        self.string=self.z.bool()
        self.air=self.z.bool()
        self.cross=self.z.bool()
        self.landed=self.z.bool()
        self.target=self.z.bool()
        self.hittime=self.z-10
        self.vout=vel*0
        self.landing=vel*0
        self.at_net=self.z-10
        self.minsep=self.z+100.
        self.ground=self.z.bool()
        self.front=self.front_limit()
        self.max_front=self.front.clone()
        self.at_hit=self.z-10

    def step(self,q,j,fine=False):
        self.command(q)
        # Adaptive PhysX resolution, no kinematic shuttle corrections or synthetic impulse.
        tight=37<=j<41
        near=34<=j<44
        count=(320 if fine else 80) if tight else (40 if near else 10)
        dt=.02/count
        sensor=29<=j<54
        ball=self.sh
        fmax=self.z.clone()
        for k in range(count):
            v=ball.data.root_lin_vel_w
            force=(-.0052/4.1)*v.norm(dim=1,keepdim=True)*v
            ball.set_external_force_and_torque(force[:,None],self.env._shuttle_zero_torque,is_global=True)
            ball.write_data_to_sim()
            self.advance(dt)
            ball.update(dt)
            if j>=29:
                matrix=self.cv.get_contact_force_matrix(dt=dt)
                ground=matrix[:,1,:].square().sum(1)>1e-6
                self.landing=torch.where((ground&~self.landed)[:,None],ball.data.root_pos_w,self.landing)
                self.landed|=ground
            if sensor:
                forces=matrix[:,0,:]
                f2=forces.square().sum(1)
                fmax=torch.maximum(fmax,f2)
                touch=f2>1e-6
                self.vout=torch.where((touch&(~self.hit|((j*.02-self.hittime)<.021)))[:,None],ball.data.root_lin_vel_w,self.vout)
            if j>=34 and (k+1)%max(1,count//5)==0:
                p=ball.data.root_pos_w
                first=(~self.landed)&(p[:,2]<=.026)
                self.landing=torch.where(first[:,None],p,self.landing)
                self.landed|=first
                passed=(self.hit|(fmax>1e-6))&~self.landed&(p[:,0]>=1.525)&~self.cross
                self.at_net=torch.where(passed,p[:,2],self.at_net)
                self.cross|=passed&(p[:,2]>=1.524+.026*(p[:,1]/3.05).square())&(p[:,1].abs()<=3.05)
        self.r.update(.02)
        self.front=self.front_limit()
        # Sample at policy rate while the ball is live. The scorer checks every substep.
        self.max_front=torch.where(~self.landed,torch.maximum(self.max_front,self.front),self.max_front)
        if sensor:
            touch=(fmax>1e-6)&~self.hit
            self.at_hit=torch.where(touch,self.max_front,self.at_hit)
            self.hittime=torch.where(touch,self.z+j*.02,self.hittime)
            self.hit|=touch
            feet=self.d.body_link_pos_w[:,self.env.foot_ids,2].amin(1)
            self.air|=touch&(feet>.045)
            # A central hit proxy for training only. Official scoring uses exact contact points.
            tool=self.d.body_link_pos_w[:,self.env.racket_body_id]
            diff=ball.data.root_pos_w-tool
            self.minsep=torch.minimum(self.minsep,diff.norm(dim=1))
            self.string|=touch&(self.minsep<.122)
        self.target=self.landed&self.cross&(self.landing[:,0]>=2.)&(self.landing[:,0]<=4.)&(self.landing[:,1].abs()<=1.)
        if j>=40:
            self.ground |= self.env.body_ground_contact.contact_physx_view.get_contact_force_matrix(dt=dt).abs().amax((1,2)).view(self.n,-1).amax(1)>1.

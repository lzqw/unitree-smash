"""Robot-only PhysX environment used for learning. No pretrained controller."""
import sys, os
from pathlib import Path
ROOT = Path('/home/autodrive/LZQW')
sys.path[:0] = [str(ROOT/'experiments/E2_clean_move_highjump_c5'), '/home/autodrive/supermimic_e1_v2_recovery_scale',str(ROOT/'REAL_SHUTTLE')]
os.environ['QUADSMASH_G07_EXECUTION_ROOT']=str(ROOT/'unitree_smash')

def create(n, dt, seed):
    from quadsmash.tasks.stand.coupled_env import CoupledEnv, CoupledEnvCfg
    from quadsmash.physics.full_racket_v4 import apply_neutral_arm_reset
    from clean_highjump_controller import apply_robot_usd_override,resolve_robot_usd_override,configure_env_actuators
    cfg=apply_neutral_arm_reset(CoupledEnvCfg())
    apply_robot_usd_override(cfg,resolve_robot_usd_override('measured_calibrated'))
    cfg.scene.num_envs=n
    cfg.scene.env_spacing=0.
    cfg.ground_size_m=(128.,128.,.1)
    cfg.sim.device='cuda:0'
    cfg.sim.dt=dt
    cfg.decimation=round(.02/dt)
    cfg.sim.render_interval=cfg.decimation
    cfg.seed=seed
    env=CoupledEnv(cfg)
    configure_env_actuators(env,hip_thigh_nm=23.5,calf_nm=40.5,leg_kp=43.,leg_kd=.58,piper_real_caps=True)
    return env

def advance(env,q,steps):
    env.robot.set_joint_position_target(q, joint_ids=env.joint_ids)
    env.robot.write_data_to_sim()
    for _ in range(steps):
        env.sim.step(render=False)
    env.robot.update(steps*env.physics_dt)

def procedural(t, r):
    # Open-loop, untrained family of joint splines. Each row of r is uniform [-1,1].
    import torch
    tau=t + r[:,0:1]*.07
    offset=torch.zeros((len(r),18),device=r.device)
    def ramp(start,end):
        u=((tau-start)/(end-start)).clamp(0,1)
        return u*u*(3-2*u)
    def v(i):
        return r[:,i:i+1]
    crouch=(ramp(-.62,-.46)-ramp(-.41,-.39))*(.26+.14*v(1))
    push=ramp(-.41,-.39)-ramp(-.21+.05*v(2),-.17+.05*v(2))
    tuck=ramp(-.21+.05*v(2),-.17+.05*v(2))-ramp(.045,.185)
    offset[:,4:8]=crouch-(.24+.38*v(3))*push+.22*tuck
    offset[:,8:12]=-2*crouch+1.2*push-.48*tuck
    offset[:,4:6]+=(.13+.5*v(4))*push+v(5)*.13*crouch
    offset[:,4:6]+=v(6)*.22*tuck
    offset[:,12:13]=.06*v(7)*(ramp(-.6,-.3)-ramp(.1,.46))
    wind=ramp(-.70,-.28)-ramp(-.16,.04)
    swing=ramp(-.16,.04)-ramp(.15,.48)
    offset[:,13:14]=(.27+.21*v(8))*wind+(-.14+.18*v(9))*swing
    offset[:,14:15]=(.15+.15*v(10))*(wind+swing)
    offset[:,16:17]=(.11+.24*v(11))*wind+(.035+.17*v(12))*swing
    return offset

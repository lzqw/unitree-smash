"""Read-only validation telemetry around contact for the unchanged benchmark controller."""
from pathlib import Path
import sys,os
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
src=(base/'run_exp1_correct.py').read_text()
if '--serve-set' not in sys.argv or sys.argv[sys.argv.index('--serve-set')+1]!='val128':raise ValueError('validation only')
needle='                    act = _norm_from_q(q)\n                    loco_settling_now'
assert src.count(needle)==1
src=src.replace(needle,'''                    if tick==0:
                        ft=[]
                    jt=((t_now-jump_start_s)*100).round().long()
                    k=(in_jump & ((jt==0)|((jt>=72)&(jt<=84))))
                    if k.any():
                        from scratch_jump.policy import features
                        f,root,tool,tv,norm=features(env,default_q)
                        delta=jump_controller.goal
                        ball=env.shuttle.data.root_pos_w-env.scene.env_origins
                        ft.append(torch.cat([jt[:,None],tau_rem[:,None],root,tool-delta,ball-delta,tv,norm,delta,env.shuttle.data.root_lin_vel_w,env.rally.had_contact[:,None]],1)[k].cpu())
                    if tick>=206:
                        print("FLAGS",{flag:int(getattr(env.rally,flag).sum()) for flag in env.rally.flags}, "phys_contacts",int((env.contact_events.count>0).sum()),flush=True)
                        a=torch.cat(ft).numpy()
                        for j in sorted(set(a[:,0])):
                            b=a[a[:,0]==j]
                            print('STEP',int(j),len(b),'rem root toolerr ballerr vtool norm goal vball contact',b[:,1:].mean(0).round(4),flush=True)
                        os._exit(0)
                    act = _norm_from_q(q)
                    loco_settling_now''')
exec(compile(src,str(base/'run_exp1_correct.py'),'exec'))

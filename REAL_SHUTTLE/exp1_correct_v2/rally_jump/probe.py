from court import build,Court,torch
from isaaclab.app import AppLauncher
import os,time,traceback
app=AppLauncher(headless=True).app
try:
    e=build(128,1928)
    c=Court(e)
    with torch.inference_mode():
        c.approach()
        g=torch.Generator(device='cuda').manual_seed(721)
        for a in range(2):
            c.reset(g,False,0.)
            print('launch',c.sh.data.root_pos_w[:1],c.d.root_link_pos_w[:1],c.rem[:1])
            t=time.time()
            for j in range(104):
                c.step(c.default.expand(c.n,-1),j,a==1)
                if j==38:print('approach error', (c.sh.data.root_pos_w-c.goal).mean(0),c.sh.data.root_lin_vel_w.mean(0))
            print('elapsed',time.time()-t,'hits',c.hit.sum(),c.cross.sum(),c.landed.sum(),c.ground.sum())
except Exception:
    traceback.print_exc()
    os._exit(1)
os._exit(0)

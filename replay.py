"""Повторить инференс, сверить результат и визуализировать один и тот же эпизод."""
from run import RUN, ROOT, EXPS, OUT
import csv, json, sys, os
sys.path.insert(0,str(RUN))
import inference as inf
import numpy as np
from PIL import Image

def main():
    args=sys.argv[1:] or list(EXPS)
    cfg=inf.registry.get_default_config(inf.ENV_NAME)
    inf.apply_mjx_overrides_to_playground_cfg(cfg)
    env=inf.registry.load(inf.ENV_NAME,config=cfg)
    reset,step=inf.jax.jit(env.reset),inf.jax.jit(env.step)
    model=env.mj_model
    model.vis.quality.shadowsize=1024
    device=inf.default_torch_device()
    for name in args:
        folder=OUT/name
        m=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        ckpt=RUN/"logs"/name/m["checkpoint"]
        runner=inf.build_runner(str(ckpt),device)
        policy=runner.get_inference_policy(device=device)
        rows=[]
        with (folder/"episodes.csv").open() as f:
            for row in csv.DictReader(f):
                seed=int(row["seed"])
                traj,_,up,ok,d=inf.rollout_single_episode(env,policy,inf.jax.random.PRNGKey(seed),
                    cfg.episode_length,isinstance(env.observation_size,dict),reset,step)
                assert abs(d-float(row["distance_m"]))<1e-5 and int(ok)==int(row["success"])
                distance=[float(np.linalg.norm(np.asarray(s.data.site_xpos[env._gripper_site])-np.asarray(s.data.xpos[env._obj_body]))) for s in traj[1:]]
                rows.append([seed,min(distance),distance[-1]])
                if seed==42:
                    frames=env.render([traj[i] for i in [0,len(traj)//3,2*len(traj)//3,-1]],height=225,width=300)
                    Image.fromarray(np.hstack(frames)).save(folder/"seed42.png")
                del traj
        with (folder/"approach.csv").open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["seed","min_gripper_distance_m","last_gripper_distance_m"])
            w.writerows(rows)
        print(name,np.median(rows,axis=0),flush=True)

if __name__=="__main__":
    main()

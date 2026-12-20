"""Десять эпизодов из inference.py. Запись измерений вместо открытия окна."""
from pathlib import Path
import csv
import inference as inf
import numpy as np

def main():
    args=inf.parse_args()
    assert args.episodes==10 and args.seed==42
    device=inf.default_torch_device(args.device)
    inf.torch.manual_seed(args.seed)
    runner=inf.build_runner(args.checkpoint,device)
    policy=runner.get_inference_policy(device=device)
    cfg=inf.registry.get_default_config(inf.ENV_NAME)
    inf.apply_mjx_overrides_to_playground_cfg(cfg)
    env=inf.registry.load(inf.ENV_NAME,config=cfg)
    reset,step=inf.jax.jit(env.reset),inf.jax.jit(env.step)
    log=Path("../results")/Path(args.checkpoint).parent.name
    rows=[]
    traces=[]
    distances=[]
    for ep in range(args.episodes):
        seed=ep+args.seed
        trajectory, reward, up, ok, dist=inf.rollout_single_episode(
            env,policy,inf.jax.random.PRNGKey(seed),cfg.episode_length,
            isinstance(env.observation_size,dict),reset,step)
        qpos=np.stack([np.asarray(s.data.qpos) for s in trajectory])
        height=float(qpos[:,11].max())
        motion=float(np.linalg.norm(qpos[:,:7]-qpos[0,:7],axis=1).max())
        reached=int(trajectory[-1].info["reached_box"])
        assert np.isfinite(qpos).all() and np.isfinite(dist)
        assert ok==(dist<0.05) and up==(height>0.2)
        row=[ep+1,seed,len(trajectory)-1,reached,int(up),int(ok),dist,height,motion,reward]
        rows.append(row)
        print(row,flush=True)
        for t,q in enumerate(qpos):
            traces.append([seed,t,*q[9:12],*inf._target_pos(trajectory[t]),*q[:7]])
        delta=[float(np.linalg.norm(np.asarray(s.data.site_xpos[env._gripper_site])-np.asarray(s.data.xpos[env._obj_body]))) for s in trajectory[1:]]
        distances.append([seed,min(delta),delta[-1]])
        if seed==42:
            try:
                from PIL import Image
                env.mj_model.vis.quality.shadowsize=1024
                frames=env.render([trajectory[i] for i in [0,len(trajectory)//3,2*len(trajectory)//3,-1]],height=225,width=300)
                Image.fromarray(np.hstack(frames)).save(log/"seed42.png")
            except Exception as exc:
                print("Render warning",exc)
        del trajectory
    for filename,columns,data in [
        ("approach.csv","seed min_gripper_distance_m last_gripper_distance_m",distances),
        ("episodes.csv","episode seed steps reached lifted success distance_m max_z_m max_joint_delta_rad reward",rows),
        ("trajectories.csv","seed step x y z target_x target_y target_z q1 q2 q3 q4 q5 q6 q7",traces)]:
        with (log/filename).open("w",encoding="utf-8",newline="") as f:
            w=csv.writer(f)
            w.writerow(columns.split())
            w.writerows(data)
    print("success rate =",sum(x[5] for x in rows),"/10")

if __name__=="__main__":
    main()

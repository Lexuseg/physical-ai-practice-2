"""Run individual 4096-environment experiments with the course files in /workspace."""
import os, shutil, pathlib, sys, json, subprocess, importlib.metadata as md, re, csv
from pathlib import Path
import run

def run_one(name):
    if name not in run.EXPS: raise ValueError(name)
    source=Path('/workspace')
    for f in ('inference.py','config.py','device_utils.py'):
        shutil.copyfile(source/f,run.RUN/f)
    shutil.copyfile(run.ROOT/'evaluate_policy.py',run.RUN/'evaluate_policy.py')
    raw=(source/'train.py').read_text(encoding="utf-8")
    marker='    device_rank = rslrl_brax_wrapper_jax_device_rank(device)'
    assert raw.count(marker)==1
    raw=raw.replace(marker,marker+'\n    assert num_envs==4096 and device.startswith("cuda") and jax.devices()[0].platform=="gpu"')
    run.experiment(name,raw)
    d=run.OUT/name
    meta=json.loads((d/'metrics.json').read_text())
    assert meta["num_envs"]==4096 and meta['device']=='cuda:0'
    with (d/'episodes.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==10
    last=meta['iterations']-1
    with (d/'training.csv').open() as t, (d/'reward_samples.csv').open("w") as w:
        w.write('iteration,mean_reward\n')
        for r in csv.DictReader(t):
            it=int(r["iteration"])
            if it%25==0 or it==last:
                w.write(f"{it},{float(r['mean_reward']):.2f}\n")
    log=(run.RUN/(name+'.log')).read_text(encoding='utf-8',errors='replace')
    filtered=[line.strip() for line in log.splitlines() if any(k in line for k in ('Learning iteration ', 'Mean reward:', 'Обучение завершено за ', 'Параллельных сред:', 'Устройство:'))]
    text=meta['command']+'\n'+'\n'.join(re.sub(r'\x1b\[[0-9;]*m','',x).strip() for x in filtered)
    text+='\n'+str(meta)+'\n'+(d/'episodes.csv').read_text()+'\nSR '+str(sum(int(r['success']) for r in rows))+' /10\n'
    (d/'docker.txt').write_text(text,encoding='utf-8')
    packages={n:md.version(n) for n in ('jax','jaxlib','torch','torchvision','rsl-rl-lib','mujoco','mujoco-mjx','playground','numpy','brax','tensordict')}
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
    (d/'environment.json').write_text(json.dumps(dict(gpu=gpu,packages=packages,source=run.REV),indent=2))
    print("Validated",name,rows[-1]['episode'],flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        run_one(name)

"""Подготовить копию учебного кода в отдельной папке и запустить пять опытов."""
from pathlib import Path
import math, os, re, subprocess, sys, shutil, json, hashlib, csv
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
REV = "70ea0fe0e039846126bd0f87f38738b710a0d515"
URL = "https://git@git.sourcecraft.dev/practicum/ap-physicalai-1.git"
BASE = ROOT / "source"
RUN = ROOT / "runtime"
OUT = ROOT / "results"
RUN.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
os.environ.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_COMPILATION_CACHE_DIR=str(RUN/"jax-cache"), JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="1")
EXPS = {
    "baseline": ("", 1001),
    "max_iters_500": ("", 500),
    "box_target_strong": ("env_cfg.reward_config.scales.box_target = 40.0", 1001),
    "qpos_strong": ("env_cfg.reward_config.scales.robot_target_qpos = 30.0", 1001),
    "gripper_box_zero": ("env_cfg.reward_config.scales.gripper_box = 0.0", 1001),
}

def prepare():
    if not BASE.exists():
        subprocess.run(["git","clone","--no-checkout", URL, str(BASE)], check=True)
        subprocess.run(["git","-C",str(BASE),"checkout","--detach",REV],check=True)
    for f in ["config.py","device_utils.py","train.py","inference.py"]:
        data=subprocess.check_output(["git","-C",str(BASE),"show",REV+":"+f])
        (RUN/f).write_bytes(data)
    shutil.copyfile(ROOT/"evaluate_policy.py", RUN/"evaluate_policy.py")

def execute(args, logfile):
    print("python3", *args, flush=True)
    with logfile.open("w",encoding="utf-8") as log:
        proc=subprocess.Popen([sys.executable,*args],cwd=RUN, stdout=log,stderr=subprocess.STDOUT)
        try:
            rc=proc.wait()
        except BaseException:
            proc.terminate()
            raise
    if rc:
        print(logfile.read_text(encoding="utf-8",errors="replace")[-2400:])
        raise RuntimeError(f"Ошибка запуска. См. {logfile}")

def experiment(name,src):
    line,iters=EXPS[name]
    folder=RUN/"logs"/name
    dest=OUT/name
    dest.mkdir(exist_ok=True)
    marker="    raw_env = registry.load(ENV_NAME, config=env_cfg)"
    assert src.count(marker)==1
    code=src.replace(marker,"    "+line+"\n"+marker) if line else src
    code=code.replace("    args = parse_args()", "    args = parse_args()\n    torch.manual_seed(args.seed)")
    (RUN/"train.py").write_text(code,encoding="utf-8")
    args=["train.py"]+([] if iters==1001 else ["--max_iters",str(iters)])+["--exp_name",name]
    logfile=RUN/(name+".log")
    last=folder/f"model_{iters-1}.pt"
    if not (last.exists() and logfile.exists() and "Обучение завершено за" in logfile.read_text(encoding="utf-8",errors="replace")):
        if folder.exists() and any(folder.iterdir()):
            folder.rename(folder.with_name(name+"_partial_"+str(__import__("time").time_ns())))
        execute(args,logfile)
    assert last.exists()
    log=logfile.read_text(encoding="utf-8")
    elapsed=int(re.findall(r"Обучение завершено за (\d+) с", log)[-1])
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc=EventAccumulator(str(folder),size_guidance={"scalars":0}).Reload()
    rows=acc.Scalars("Train/mean_reward")
    assert rows[-1].step==iters-1 and all(math.isfinite(x.value) for x in rows)
    with (dest/"training.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(["iteration","mean_reward"])
        writer.writerows((x.step,x.value) for x in rows)
    metrics=dict(experiment=name,change=line,command="python3 "+" ".join(args),seconds=elapsed,
        mean_reward=rows[-1].value,iterations=iters,checkpoint=last.name,
        sha256=hashlib.sha256(last.read_bytes()).hexdigest(),
        num_envs=int(re.search(r"Параллельных сред:\s*(\d+)",log)[1]),
        device=re.search(r"Устройство:\s*(\S+)",log)[1])
    (dest/"metrics.json").write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding="utf8")
    shutil.copyfile(folder/"config.json",dest/"config.json")
    print(metrics,flush=True)
    execute(["evaluate_policy.py","--checkpoint",str(last.relative_to(RUN)),"--episodes","10"],RUN/(name+"-eval.log"))
    print((dest/"episodes.csv").read_text(),flush=True)

if __name__=="__main__":
    prepare()
    src=(RUN/"train.py").read_text(encoding="utf8")
    for name in sys.argv[1:] or EXPS:
        experiment(name,src)

"""Проверка 50 эпизодов и построение графиков на основе сохранённых измерений."""
import csv, json, statistics, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from run import EXPS, OUT

def load_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

def verify(name):
    d = OUT / name
    m = json.loads((d/"metrics.json").read_text(encoding="utf-8"))
    cfg = json.loads((d/"config.json").read_text(encoding="utf-8"))
    curve = load_csv(d/"training.csv")
    ep = load_csv(d/"episodes.csv")
    tracks = load_csv(d/"trajectories.csv")
    change, n = EXPS[name]
    assert m["change"]==change and m["iterations"]==n==cfg["max_iterations"]
    assert cfg["seed"]==1 and cfg["algorithm"]["learning_rate"]==0.001
    assert m["checkpoint"]==f"model_{n-1}.pt"
    assert int(curve[-1]["iteration"])==n-1 and float(curve[-1]["mean_reward"])==m["mean_reward"]
    assert [int(e["seed"]) for e in ep]==list(range(42,52))
    starts=[]
    for row in ep:
        points = [p for p in tracks if p["seed"]==row["seed"]]
        assert len(points)==int(row["steps"])+1
        starts.append([points[0][k] for k in ("x","y","z","target_x","target_y","target_z")])
        p = points[-1]
        dist = math.sqrt(sum((float(p[k])-float(p["target_"+k]))**2 for k in "xyz"))
        assert abs(dist-float(row["distance_m"]))<1e-5
        assert int(row["success"])==int(dist<0.05)
        assert int(row["lifted"])==int(max(float(p["z"]) for p in points)>.2)
    for k in ["reached","lifted","success"]:
        m[k]=sum(int(row[k]) for row in ep)
    for k in ["distance_m","max_z_m","max_joint_delta_rad"]:
        m[k]=statistics.median(float(row[k]) for row in ep)
    m["distance_min"]=min(float(row["distance_m"]) for row in ep)
    x,y=np.array([(int(p["iteration"]),float(p["mean_reward"])) for p in curve]).T
    assert np.all(np.diff(x)==1) and np.isfinite(y).all()
    m["early"]=y[:50].mean()
    m["previous"]=y[-100:-50].mean()
    m["late"]=y[-50:].mean()
    m["std"]=y[-50:].std()
    return m, x, y, ep, starts

def main():
    all_data = [verify(name) for name in EXPS]
    assert all(r[-1]==all_data[0][-1] for r in all_data)
    assert len({r[0]["num_envs"] for r in all_data})==1
    colors=["#115cab","#46778e","#00836f","#b74927","#7452a4"]
    titles=["Базовый запуск","500 итераций","Вес цели ×5","Вес исходной позы ×100","Без награды за сближение"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":"#182e44","axes.labelcolor":"#41536b","xtick.color":"#41536b","ytick.color":"#41536b"})
    fig,ax=plt.subplots(5,2,figsize=(12,10),gridspec_kw={"width_ratios":[1.45,1]})
    fig.subplots_adjust(left=.085,right=.97,top=.88,bottom=.09,hspace=.92,wspace=.24)
    fig.text(.028,.956,"PandaPickCube   /   Пять запусков PPO",fontsize=19,weight="bold")
    fig.text(.028,.918,"Средняя награда за эпизод при обучении",fontsize=12,weight="bold")
    fig.text(.64,.918,"Итоговое расстояние до цели, см",fontsize=12,weight="bold")
    for idx,((m,x,y,ep,_),color,title) in enumerate(zip(all_data,colors,titles)):
        a,b=ax[idx]
        a.set_title(title,loc="left",weight="bold",fontsize=11)
        a.plot(x,y,color=color,lw=1,alpha=.38)
        a.plot(x[24:],np.convolve(y,np.ones(25)/25,"valid"),color=color,lw=1.8)
        a.set_xlim(0,1000)
        a.yaxis.set_major_locator(MaxNLocator(4))
        b.set_title(f'SR  {m["success"]}/10',loc="right",weight="bold",fontsize=11)
        b.axhspan(0,5,color="#cef3df")
        b.axhline(5,ls="--",color="#086641",lw=1)
        b.scatter(np.arange(1,11),[float(e["distance_m"])*100 for e in ep],s=28,c=color)
        b.set_xticks(range(1,11))
        b.set_ylim(0,1.08*max(10,max(float(e["distance_m"])*100 for row in all_data for e in row[3])))
        b.yaxis.set_major_locator(MaxNLocator(4))
        for axis in (a,b):
            axis.spines[:].set_visible(False)
            axis.tick_params(length=0,pad=5,labelsize=9)
            axis.grid(axis="y",color="#dae3eb",lw=.6)
            axis.set_axisbelow(True)
    ax[-1,0].set_xlabel("Итерация")
    ax[-1,1].set_xlabel("Эпизод")
    fig.text(.028,.018,"Слева у каждого опыта своя шкала. Жирная линия показывает среднее за 25 итераций. Зелёная зона справа — успех (менее 5 см).",fontsize=9)
    fig.savefig(OUT/"curves.png",dpi=165)
    with (OUT/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["experiment","change","command","mean_reward","SR","d_reward","d_SR_pp","seconds","reached","lifted","median_dist_cm","median_max_z_cm","median_max_dq","first50","previous50","last50","std_last50"])
        base=all_data[0][0]
        for m,*_ in all_data:
            w.writerow([m["experiment"],m["change"] or "—",m["command"],round(m["mean_reward"],3),str(m["success"])+"/10",round(m["mean_reward"]-base["mean_reward"],3),10*(m["success"]-base["success"]),m["seconds"],m["reached"],m["lifted"],round(m["distance_m"]*100,2),round(m["max_z_m"]*100,2),round(m["max_joint_delta_rad"],3),*[round(m[k],2) for k in ["early","previous","late","std"]]])
    print("Проверены 5 запусков, 50 эпизодов и одинаковые начальные условия.")

if __name__=="__main__":
    main()

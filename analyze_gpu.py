"""Проверка результатов Colab и Docker и построение графика для отчёта."""
from pathlib import Path
import csv
import json
import math
import re
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
GPU = ROOT / 'gpu'
EXPERIMENTS = [
    ('baseline', 'T4   /   Базовая модель', ''),
    ('max_iters_500', 'T4   /   500 итераций', ''),
    ('box_target_strong', 'T4   /   Вес цели ×5', 'env_cfg.reward_config.scales.box_target = 40.0'),
    ('rtx_baseline', 'RTX 4050   /   Базовая модель', ''),
    ('qpos_strong', 'RTX 4050   /   Вес исходной позы ×100', 'env_cfg.reward_config.scales.robot_target_qpos = 30.0'),
    ('gripper_box_zero', 'RTX 4050   /   Без награды за сближение', 'env_cfg.reward_config.scales.gripper_box = 0.0')
]

def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def verify(name, change):
    path = GPU / name
    m = json.loads((path/'metrics.json').read_text(encoding='utf8'))
    episodes = read_rows(path/'episodes.csv')
    curve = read_rows(path/'reward_samples.csv')
    source = 'colab.txt' if (path/'colab.txt').exists() else 'docker.txt'
    raw = (path/source).read_text(encoding='utf8')
    n = 500 if name == 'max_iters_500' else 1001
    assert (m['experiment'], m['change'], m['iterations'], m['num_envs'], m['device']) == ('baseline' if name == 'rtx_baseline' else name, change, n, 4096, 'cuda:0')
    assert m['checkpoint'] == f'model_{n-1}.pt' and m['seconds'] > 0
    assert re.fullmatch('[a-f0-9]{64}', m['sha256']) and m['sha256'] in raw
    assert m['command'] in raw and change in raw
    assert [int(r['episode']) for r in episodes] == list(range(1,11))
    assert [int(r['seed']) for r in episodes] == list(range(42,52))
    for row in episodes:
        assert ','.join(row.values()) in raw
        assert all(math.isfinite(float(x)) for x in row.values())
        assert 1 <= int(row['steps']) <= 150
        assert int(row['success']) == int(float(row['distance_m']) < 0.05)
        assert int(row['lifted']) == int(float(row['max_z_m']) > 0.2)
    x = [int(r['iteration']) for r in curve]
    y = [float(r['mean_reward']) for r in curve]
    assert x == list(range(25,n-1,25))+[n-1]
    assert abs(m['mean_reward']-y[-1]) <= 0.0051
    assert all(math.isfinite(v) for v in y)
    if source == 'docker.txt':
        full = {int(row['iteration']):float(row['mean_reward']) for row in read_rows(path/'training.csv')}
        assert abs(full[n-1] - m['mean_reward']) < 1e-5
        tracks = read_rows(path/'trajectories.csv')
        for row in episodes:
            episode = [pt for pt in tracks if pt['seed'] == row['seed']]
            assert len(episode)==int(row['steps'])+1
            q = episode[-1]
            dist = math.sqrt(sum((float(q[k])-float(q['target_'+k]))**2 for k in 'xyz'))
            assert abs(dist-float(row['distance_m'])) < 1e-5
            assert abs(max(float(pt['z']) for pt in episode)-float(row['max_z_m'])) < 1e-5
    for it, val in zip(x,y):
        if source == 'colab.txt':
            assert re.search(fr'Learning iteration {it}/{n}\s+\d+:\d+:\d+ Mean reward:\s*{val:.2f}',raw)
        else:
            assert f'Learning iteration {it}/{n}' in raw
            assert abs(full[it] - val) < .0051
    for k in ['success', 'lifted', 'reached']:
        m[k] = sum(int(e[k]) for e in episodes)
    assert f"SR {m['success']} /10" in raw
    m['median_cm'] = statistics.median(float(e['distance_m'])*100 for e in episodes)
    m['motion_rad'] = statistics.median(float(e['max_joint_delta_rad']) for e in episodes)
    return m, x, y, episodes

def main():
    runs = [e for e in EXPERIMENTS if (GPU/e[0]/'metrics.json').exists()]
    data = [verify(name, change) for name,_,change in runs]
    table = {row[0]: entry[0] for row,entry in zip(runs, data)}
    assert len(table)==len(EXPERIMENTS), 'Incomplete GPU results'
    with (GPU/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['directory','control','experiment','change','command','mean_reward','delta_mean_reward','successes_out_of_10','delta_SR_pp','seconds','reached','lifted','median_cm','median_joint_excursion_rad'])
        for (name, _, _), (m, *_) in zip(runs, data):
            control = 'rtx_baseline' if (GPU/name/'docker.txt').exists() else 'baseline'
            base = table[control]
            w.writerow([name,control,m['experiment'],m['change'] or '—',m['command'],round(m['mean_reward'],3),
                        round(m['mean_reward']-base['mean_reward'],3),m['success'],10*(m['success']-base['success']),
                        m['seconds'],m['reached'],m['lifted'],round(m['median_cm'],3),round(m['motion_rad'],4)])

    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':'#132d47',
                         'xtick.color':'#3e556a','ytick.color':'#3e556a'})
    fig, axes=plt.subplots(len(runs),2,figsize=(12,2+1.6*len(runs)),gridspec_kw={'width_ratios':[1.45,1]})
    fig.subplots_adjust(left=.085,right=.97,top=1-1.32/fig.get_figheight(),bottom=.92/fig.get_figheight(),hspace=.95,wspace=.24)
    fig.text(.028,1-.42/fig.get_figheight(),'PandaPickCube на GPU',fontsize=20,weight='bold')
    fig.text(.028,1-.90/fig.get_figheight(),'Награда при обучении',fontsize=13,weight='bold')
    fig.text(.62,1-.90/fig.get_figheight(),'Расстояние от куба до цели, см',fontsize=13,weight='bold')

    for i,((m,x,y,eps),(_,title,_)) in enumerate(zip(data,runs)):
        a,b=axes[i]
        a.set_title(title,loc='left',fontsize=11,weight='bold')
        a.plot(x,y,'o-',color='#1c5e99',markersize=2.7,lw=1.8)
        a.set_xlim(0,1000)
        b.set_title(f"SR   {m['success']}/10",loc='right',fontsize=11,weight='bold')
        b.axhspan(0,5,color='#def5ed')
        b.axhline(5,ls='--',color='#087651',lw=1)
        b.scatter(range(1,11),[float(r['distance_m'])*100 for r in eps],s=32,
                  c=['#067259' if int(r['success']) else '#bf492e' for r in eps])
        b.set_ylim(-.5, max(14 if i < 3 else 50,1.07*max(float(r['distance_m'])*100 for r in eps)))
        b.set_xticks(range(1,11))
        for axis in (a,b):
            axis.spines[:].set_visible(False)
            axis.tick_params(length=0,pad=5,labelsize=9)
            axis.yaxis.set_major_locator(MaxNLocator(4))
            axis.grid(axis='y',color='#d4e0ea',lw=.6)
            axis.set_axisbelow(True)
    axes[-1,0].set_xlabel('Индекс итерации')
    axes[-1,1].set_xlabel('Эпизод')
    fig.text(.028,.02,'Шкалы зависят от опыта. Зелёная точка — успех (< 5 см), красная — промах.',fontsize=10)
    fig.savefig(GPU/'comparison.png',dpi=150)
    print('Validated runs:',len(data),'episodes:',len(data)*10)

if __name__ == '__main__':
    main()

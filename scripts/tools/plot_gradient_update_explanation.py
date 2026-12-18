"""Draw a single non-convex loss illustration for backpropagation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/figures'
OUT.mkdir(parents=True, exist_ok=True)
FONT = FontProperties(fname='C:/Windows/Fonts/YuGothM.ttc')
plt.rcParams['svg.fonttype'] = 'path'
# A constructed non-convex function, not a measured neural-network loss.
curve = lambda x: .15*(x*x-4)**2 + .22*x + 1
grad = lambda x: .6*x*(x*x-4) + .22
stationary = np.sort(np.roots([.6, 0, -2.4, .22]).real)
left, peak, right = stationary
assert curve(left) < curve(right)
fig, ax = plt.subplots(figsize=(11, 7.2), layout='constrained')
xx = np.linspace(-2.8,2.8,700)
ax.plot(xx,curve(xx),color='#183c62',lw=3)
for start,color in [(-.6,'#087d80'),(.7,'#c3512d')]:
    path = [start]
    for _ in range(90):
        path.append(path[-1] - .08*grad(path[-1]))
    path = np.array(path)
    assert curve(path[-1]) < curve(path[0])
    ax.scatter([start],[curve(start)],s=85,color=color,zorder=5)
    for idx in [0,2,5,9]:
        a,b=path[idx],path[idx+2]
        ax.annotate('',xy=(b,curve(b)),xytext=(a,curve(a)),arrowprops={'arrowstyle':'-|>','lw':2,'color':color})
    ax.annotate(f'初期値 w = {start:+.1f}\n' + ('正の傾き → 重みを減らす' if start < 0 else '負の傾き → 重みを増やす'),xy=(start,curve(start)),xytext=(start*1.8,3.85),ha='center',fontproperties=FONT,fontsize=12,color=color,arrowprops={'arrowstyle':'->','color':color})
for x,color,label in [(left,'#087d80','大域最小点\n全体で最も低い谷'),(right,'#c3512d','局所最小点\n近くでは最小だが、より低い谷がある')]:
    ax.scatter([x],[curve(x)],s=90,color=color,zorder=5)
    ax.annotate(f'{label}\nw ≈ {x:.2f}, L ≈ {curve(x):.2f}',xy=(x,curve(x)),xytext=(x*.83,1.55 if x<0 else 2),ha='center',fontproperties=FONT,fontsize=11,color=color,arrowprops={'arrowstyle':'->','color':color})
ax.scatter([peak],[curve(peak)],s=70,color='#634f93',zorder=5)
ax.annotate('この山頂でも勾配は0\n勾配0だけでは最小と判断できない',xy=(peak,curve(peak)),xytext=(.05,4.45),ha='center',fontproperties=FONT,fontsize=11,color='#634f93',arrowprops={'arrowstyle':'->','color':'#634f93'})
ax.set(xlim=(-2.8,2.8),ylim=(0,5.25))
ax.set_xlabel('重み w',fontproperties=FONT,fontsize=14)
ax.set_ylabel('エラー関数（説明用の損失）L(w)',fontproperties=FONT,fontsize=14)
ax.set_title('損失の傾きと更新方向：局所最小点・大域最小点',fontproperties=FONT,fontsize=16,pad=18)
ax.text(.5,.97,'L(w) = 0.15(w² - 4)² + 0.22w + 1',transform=ax.transAxes,ha='center',va='top',fontsize=12,color='#183c62')
ax.grid(alpha=.18)
ax.spines[['top','right']].set_visible(False)
fig.supxlabel('矢印：学習率0.08の単純な勾配降下法。説明用の関数であり、BCEや実モデルの損失面、AdamWの軌跡ではありません。',fontproperties=FONT,fontsize=9)
for suffix in ('png','svg'):
    fig.savefig(OUT / f'local_global_minima.{suffix}',dpi=190)
plt.close(fig)
print(OUT / 'local_global_minima.png')
print('Stationary points:', stationary)

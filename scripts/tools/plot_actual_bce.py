"""Plot the actual binary cross entropy against predicted probability."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

root = Path(__file__).resolve().parents[2]
out = root / 'docs/figures'
out.mkdir(parents=True, exist_ok=True)
font = FontProperties(fname='C:/Windows/Fonts/YuGothM.ttc')
plt.rcParams['svg.fonttype'] = 'path'
fig, ax = plt.subplots(figsize=(11, 6.8), layout='constrained')
p = np.linspace(.0001, .9999, 3000)
for t, color, label in [(0,'#087d80','教師値 t = 0'),(.5,'#7252a0','教師値 t = 0.5'),(1,'#c3512d','教師値 t = 1')]:
    loss = -(t*np.log(p)+(1-t)*np.log1p(-p))
    ax.plot(p,loss,color=color,lw=2.8,label=label)
ax.scatter([0,1],[0,0],s=75,c=['#087d80','#c3512d'],zorder=5,clip_on=False)
ax.scatter([.5],[np.log(2)],s=85,color='#7252a0',zorder=5)
ax.annotate('t = 0.5：p = 0.5 で最小\n最小損失 = log(2) ≈ 0.693',xy=(.5,np.log(2)),xytext=(.5,2.25),ha='center',fontproperties=font,fontsize=12,color='#7252a0',arrowprops={'arrowstyle':'->','color':'#7252a0'})
ax.annotate('t = 0：p → 0 で損失 → 0',xy=(.025,-np.log1p(-.025)),xytext=(.22,.42),ha='center',fontproperties=font,fontsize=11,color='#087d80',arrowprops={'arrowstyle':'->','color':'#087d80'})
ax.annotate('t = 1：p → 1 で損失 → 0',xy=(.975,-np.log(.975)),xytext=(.78,.42),ha='center',fontproperties=font,fontsize=11,color='#c3512d',arrowprops={'arrowstyle':'->','color':'#c3512d'})
ax.set(xlim=(0,1),ylim=(0,4.8),xticks=np.linspace(0,1,11))
ax.set_xlabel('予測確率 p（重みではありません）',fontproperties=font,fontsize=14)
ax.set_ylabel('Binary Cross Entropy 損失',fontproperties=font,fontsize=14)
ax.set_title('実際のBCE：教師値によって損失曲線が変わる',fontproperties=font,fontsize=17,pad=18)
ax.text(.5,.97,'BCE(p, t) = -[t log(p) + (1 - t) log(1 - p)]',transform=ax.transAxes,ha='center',va='top',fontsize=12,color='#183c62')
ax.legend(prop=font,loc='upper center',bbox_to_anchor=(.5,.91),ncols=3,frameon=False)
ax.grid(alpha=.18)
ax.spines[['top','right']].set_visible(False)
fig.supxlabel('1サンプル・1閾値の正確なBCE。今回の学習では6閾値とバッチ内サンプルで平均します。発散部分は表示範囲外です。',fontproperties=font,fontsize=9)
for ext in ['png','svg']:
    fig.savefig(out/f'actual_binary_cross_entropy.{ext}',dpi=190)
print(out/'actual_binary_cross_entropy.png')

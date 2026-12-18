"""Draw exact BCE as a function of a scalar weight."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

out = Path(__file__).resolve().parents[2] / 'docs/figures'
out.mkdir(parents=True, exist_ok=True)
font = FontProperties(fname='C:/Windows/Fonts/YuGothM.ttc')
plt.rcParams['svg.fonttype'] = 'path'
sigmoid = lambda w: 1/(1+np.exp(-w))
loss = lambda w: np.logaddexp(0,w)-.8*w
grad = lambda w: sigmoid(w)-.8
optimum = np.log(4)
assert np.isclose(grad(optimum),0)
fig, ax = plt.subplots(figsize=(11,7),layout='constrained')
w = np.linspace(-3,5,1000)
ax.plot(w,loss(w),color='#183c62',lw=3)
for value,color,desc,pos in [(-1,'#087d80','負の傾き → 重みを増やす',(-.8,1.96)),(3,'#c3512d','正の傾き → 重みを減らす',(3.1,1.65))]:
    g=grad(value)
    after=value-g
    assert loss(after)<loss(value)
    local=np.linspace(value-.7,value+.7,50)
    ax.plot(local,loss(value)+g*(local-value),'--',color=color,lw=2)
    ax.scatter([value],[loss(value)],color=color,s=85,zorder=5)
    ax.scatter([after],[loss(after)],facecolors='white',edgecolors=color,s=70,zorder=5)
    ax.annotate('',xy=(after,loss(value)),xytext=(value,loss(value)),arrowprops={'arrowstyle':'-|>','lw':2.7,'color':color})
    ax.annotate(f'{desc}\nw = {value:.1f}, 勾配 = {g:+.3f}',xy=(value,loss(value)),xytext=pos,ha='center',fontproperties=font,fontsize=12,color=color,arrowprops={'arrowstyle':'->','color':color})
ax.scatter([optimum],[loss(optimum)],color='#7252a0',s=90,zorder=5)
ax.annotate('最小点：重み w ≈ 1.386\n予測確率 p = 教師値 t = 0.8\n最小損失 ≈ 0.500',xy=(optimum,loss(optimum)),xytext=(.9,.94),ha='center',fontproperties=font,fontsize=11,color='#7252a0',arrowprops={'arrowstyle':'->','color':'#7252a0'})
ax.set(xlim=(-3,5),ylim=(.35,2.9))
ax.set_xlabel('重み w',fontproperties=font,fontsize=14)
ax.set_ylabel('Binary Cross Entropy 損失 L(w)',fontproperties=font,fontsize=14)
ax.set_title('BCEの傾きから重みを更新する方向を決める',fontproperties=font,fontsize=17,pad=18)
ax.text(.5,.97,'入力 x = 1、教師値 t = 0.8 を固定：p = Sigmoid(w × x)',transform=ax.transAxes,ha='center',va='top',fontproperties=font,fontsize=11,color='#183c62')
ax.text(.5,.91,'L(w) = log(1 + exp(w)) - 0.8w     /     dL/dw = Sigmoid(w) - 0.8',transform=ax.transAxes,ha='center',va='top',fontsize=11,color='#183c62')
ax.text(.5,.85,'破線：接線　／　横矢印：更新方向　／　白丸：更新後',transform=ax.transAxes,ha='center',va='top',fontproperties=font,fontsize=10,color='#48586a')
ax.grid(alpha=.18)
ax.spines[['top','right']].set_visible(False)
fig.supxlabel('正確なBCEを用いた1重みの例。更新は説明用の勾配降下法（学習率1）。実モデルのAdamWの軌跡ではありません。',fontproperties=font,fontsize=9)
for ext in ['png','svg']:
    fig.savefig(out/f'actual_bce_weight_update.{ext}',dpi=190)
print(out/'actual_bce_weight_update.png')

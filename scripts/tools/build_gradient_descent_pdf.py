"""Create a self-contained PDF from the gradient descent Markdown."""
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'docs/GRADIENT_DESCENT_EXPLAINED_JA.md'
OUT=ROOT/'output/pdf/gradient_descent_explained_ja.pdf'
OUT.parent.mkdir(parents=True,exist_ok=True)
FONT=FontProperties(fname='C:/Windows/Fonts/YuGothM.ttc')
plt.rcParams['pdf.fonttype']=42
pdf=PdfPages(OUT)
page_number=0
fig=None
bottom=.075

def plain(s):
    s=re.sub(r'\[([^]]+)\]\([^)]+\)',r'\1',s)
    return s.replace('**','').replace('`','')

def new_page():
    global fig, ax, y, page_number, renderer
    if fig is not None:
        pdf.savefig(fig); plt.close(fig)
    page_number+=1
    fig=plt.figure(figsize=(8.27,11.69),dpi=100,facecolor='white')
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
    ax.add_patch(Rectangle((0,.925),1,.075,color='#102c46'))
    ax.text(.07,.969,'勾配降下法で理解する学習',fontproperties=FONT,fontsize=15,color='white',va='top')
    ax.text(.07,.045,'BCE損失・勾配・重みの更新  |  解説資料',fontproperties=FONT,fontsize=8,color='#536574')
    ax.text(.93,.045,str(page_number),fontproperties=FONT,fontsize=9,ha='right',color='#536574')
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    y=.89

def wrap(s,size,width=.85):
    prop=FONT.copy(); prop.set_size(size)
    limit=width*fig.bbox.width
    result=[]
    for raw in s.split('\n'):
        current=''
        for ch in raw:
            if current and renderer.get_text_width_height_descent(current+ch,prop,False)[0]>limit:
                result.append(current); current=ch
            else: current+=ch
        result.append(current)
    return result

def need(height):
    if y-height<bottom: new_page()

def text_block(s,size=10.5,color='#172e42',gap=.014,box=False):
    global y
    lines=wrap(s,size,width=.81 if box else .85)
    line_height=size*1.55/(72*11.69)
    height=len(lines)*line_height
    need(height+gap+(.018 if box else 0))
    if box:
        ax.add_patch(Rectangle((.065,y-height-.012),.87,height+.023,facecolor='#edf3f8',edgecolor='#c8d6e2',lw=.7))
    ax.text(.085 if box else .07,y,'\n'.join(lines),fontproperties=FONT,fontsize=size,color=color,va='top',linespacing=1.55)
    y-=height+gap+(.02 if box else 0)

def table(rows):
    global y
    n=len(rows[0]); widths=([.23,.62] if n==2 else [.85/n]*n)
    all_lines=[[wrap(plain(cell),9.5,width=widths[c]-.018) for c,cell in enumerate(row)] for row in rows]
    heights=[max(len(cell) for cell in row)*9.5*1.55/(72*11.69)+.015 for row in all_lines]
    need(sum(heights)+.02)
    for r,(row,height) in enumerate(zip(all_lines,heights)):
        x=.07
        for c,cell in enumerate(row):
            ax.add_patch(Rectangle((x,y-height),widths[c],height,facecolor='#dfeaf4' if r==0 else '#f7fafc',edgecolor='#b3c5d4',lw=.6))
            ax.text(x+.008,y-.006,'\n'.join(cell),fontproperties=FONT,fontsize=9.5,va='top',linespacing=1.55,color='#172e42')
            x+=widths[c]
        y-=height
    y-=.018

new_page()
lines=SOURCE.read_text(encoding='utf-8').splitlines()
i=0
while i<len(lines):
    line=lines[i]
    if not line.strip(): i+=1; continue
    if line.startswith('# '):
        text_block(plain(line[2:]),17,gap=.025); i+=1
    elif line.startswith('##'):
        level=3 if line.startswith('###') else 2
        if line.startswith('## 4.'):
            i+=1; continue  # The section heading is printed with its chart.
        reserve=.13
        j=i+1
        while j<len(lines) and not lines[j].strip(): j+=1
        if j<len(lines) and lines[j].startswith('```'):
            k=j+1
            while k<len(lines) and not lines[k].startswith('```'): k+=1
            reserve=max(reserve,(k-j-1)*9.5*1.55/(72*11.69)+.105)
        need(reserve)
        text_block(plain(line[level:].strip()),13 if level==2 else 11.5,color='#145781',gap=.017); i+=1
    elif line.startswith('```'):
        block=[]; i+=1
        while i<len(lines) and not lines[i].startswith('```'):
            block.append(lines[i]); i+=1
        text_block('\n'.join(block),9.5,box=True); i+=1
    elif line.startswith('!['):
        # Embed the chart on a dedicated page, rather than leaving an external link.
        new_page()
        text_block('4. グラフの傾きから更新方向を決める',14,color='#145781')
        image=plt.imread(ROOT/'docs/figures/actual_bce_weight_update.png')
        chart=fig.add_axes([.025,.27,.95,.60]); chart.imshow(image); chart.axis('off')
        y=.25
        text_block('入力を1、教師値を0.8に固定した1重みモデルです。破線は接線、横矢印は更新方向、白丸は更新後の位置を示します。図はPDF内に埋め込んでいます。',10.5)
        text_block('教師値0.8・最適な重み約1.386・最小損失約0.500は、それぞれ異なる量です。実モデルを測定した曲線ではありません。',10.5)
        new_page(); i+=1
    elif line.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].startswith('|'):
            row=[c.strip() for c in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r'[:\- ]+',c) for c in row): rows.append(row)
            i+=1
        table(rows)
    else:
        block=[]
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','```','![','|')):
            block.append(plain(lines[i])); i+=1
        text_block('\n'.join(block))
pdf.savefig(fig); plt.close(fig); pdf.close()
print(OUT)
print('pages:',page_number)

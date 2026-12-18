"""Render the audited model explanation with embedded Japanese fonts and math."""
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/pdf'
OUT.mkdir(parents=True, exist_ok=True)
FONT = FontProperties(fname='C:/Windows/Fonts/YuGothM.ttc')
plt.rcParams.update({'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
pdf = PdfPages(OUT / 'model_architecture_detailed_ja.pdf')
num = 0

def page(title, sub=''):
    global num, fig, ax
    num += 1
    fig = plt.figure(figsize=(8.27, 11.69), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.axhspan(.90, 1, color='#102c46')
    txt(.065, .955, title, 18, 'white')
    txt(.065, .916, sub, 9, '#c8deed')
    txt(.065, .035, 'Concentration Measurement  |  実装・チェックポイント照合資料  |  2026-12-16', 8, '#536574')
    txt(.93, .035, str(num), 9)

def txt(x, y, s, size=11, color='#172e42'):
    ax.text(x, y, s, fontproperties=FONT, fontsize=size, color=color, va='top', linespacing=1.65)

def para(y, s, width=43, size=11):
    lines = []
    for line in s.split('\n'):
        lines.extend(textwrap.wrap(line, width=width, break_long_words=True) or [''])
    txt(.075, y, '\n'.join(lines), size)
    return y - len(lines)*.023 - .024

def math(y, s, size=14):
    ax.text(.09, y, '$'+s+'$', fontsize=size, va='top', color='#113d66')

def box(x, y, w, h, s, color='#eaf3f9', size=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h, boxstyle='round,pad=0.007', facecolor=color, edgecolor='#7e9fb7', linewidth=1))
    ax.text(x+w/2, y+h/2, s, fontproperties=FONT, fontsize=size, ha='center', va='center', linespacing=1.5)

def arrow(a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#355a77','lw':1.4})

def save():
    pdf.savefig(fig)
    plt.close(fig)

page('集中度推定モデルの詳細', '入力層から出力層／転移学習／時系列融合／損失関数／AdamW')
y=para(.855, '対象：merged_consensus_fusion.pt\noutputs/professional_school_for_teacher_educations 内の保存モデルを確認。別のチェックポイントでは構成が異なる場合があります。')
y=para(y, '確認結果\n・画像：ImageNet事前学習ResNet18 → 256次元\n・姿勢：動作特徴103次元 → MLP → 128次元\n・状況：聞く／書く／話し合う → 3次元\n・融合：連結387次元 → 全結合層256次元\n・時系列：2層Transformer、4ヘッド、FFN 2048\n・出力：6閾値の確率から集中度1～7を算出')
y=para(y, '保存された学習設定\nT=10、RGB 224×224、batch=16、最大50 epoch\nAdamW：学習率0.0001、weight decay=0.0001\n画像特徴の倍率0.5、dropout=0.1\n順序分類BCEで学習し、検証MSEでモデルを選択。\nwindow分割、検証比率0.2。')
para(y, '本資料はコードと保存重みの形状を照合した説明です。学習や精度評価の再実行は行っていません。')
save()

page('1. 入力から出力まで', 'B＝バッチ数、T＝10時点。標準の前処理は5秒窓・2 fps。')
box(.21,.80,.58,.055,'授業動画 → 人物検出・追跡 → 人物ごとの10時点')
box(.055,.68,.28,.07,'上半身RGB画像\nB × 10 × 3 × 224 × 224')
box(.365,.68,.28,.07,'姿勢17関節\nB × 10 × 17 × 3')
box(.685,.68,.26,.07,'独立した状況分類器\n画像＋姿勢系列から推定')
arrow((.35,.80),(.195,.755)); arrow((.5,.80),(.505,.755)); arrow((.66,.80),(.815,.755))
box(.055,.54,.28,.09,'ResNet18 → 512\n射影512→256\n特徴を0.5倍')
box(.365,.54,.28,.09,'座標正規化・動作特徴\n103→256→128\nReLU／Dropout')
box(.685,.54,.26,.09,'3クラスSoftmax\nB × 3\n10時点へ複製')
for x in [.195,.505,.815]: arrow((x,.68),(x,.638))
box(.20,.43,.60,.065,'特徴連結（Concatenation）\nB × 10 × (256＋128＋3) ＝ B × 10 × 387')
for x in [.195,.505,.815]: arrow((x,.54),(.50,.50))
steps=[('Linear 387→256 ＋ 学習可能な位置埋め込み',.335),('Transformer Encoder ×2 → B × 10 × 256',.25),('最終時点256 → Linear 128 → ReLU → Dropout',.165),('Linear 6 → Sigmoid → 1＋確率の総和＝集中度',.08)]
last=.43
for s,y in steps:
    box(.20,y,.60,.05,s); arrow((.5,last),(.5,y+.057)); last=y
save()

page('2. マルチモーダルをどう融合するか', '各モダリティを同じ次元に揃えてから足す構成ではありません。')
y=para(.85,'各時点で異なる長さの特徴を作り、それらを横に連結する「特徴レベルの連結融合」です。その後、学習可能な全結合層で共通の256次元表現を作ります。')
for yy,s in [(.65,'画像：ResNet18の512次元 → Linear 512→256 → ReLU → Dropout'),(.56,'姿勢：手設計の動作特徴103次元 → MLP 103→256→128'),(.47,'状況：3クラスの確率または正解one-hot → 3次元')]:
    box(.075, yy,.85,.065,s,size=10)
math(.40,r'c_t=[\,0.5f_t\ ;\ p_t\ ;\ s\,]\in\mathbb{R}^{387}',17)
math(.32,r'z_t=W_{\mathrm{in}}c_t+b_{\mathrm{in}}+e_t\in\mathbb{R}^{256}',17)
math(.24,r'W_{\mathrm{in}}\in\mathbb{R}^{256\times387},\quad b_{\mathrm{in}},e_t\in\mathbb{R}^{256}',14)
para(.175,'e は時点を区別する位置埋め込みです。入力形状は [B,10,387] → [B,10,256]。各時点が1つのトークンとなり、10トークンをTransformerへ渡します。モダリティ別トークンやCross-Attentionは使っていません。',size=10)
save()

page('3. 転移学習：ResNet18の内部', 'ImageNetの重みで初期化し、画像エンコーダも更新するファインチューニング。')
stages=[('RGB入力：3 × 224 × 224',.82),('Conv 7×7 / stride 2 / 64ch → BN → ReLU：64 × 112 × 112',.735),('MaxPool 3×3 / stride 2：64 × 56 × 56',.65),('BasicBlock ×2：64 × 56 × 56',.565),('BasicBlock ×2：128 × 28 × 28',.48),('BasicBlock ×2：256 × 14 × 14',.395),('BasicBlock ×2：512 × 7 × 7',.31),('Global Average Pooling → Flatten：512',.225),('新規Linear 512→256 → ReLU → Dropout 0.1',.14)]
prev=None
for s,y in stages:
    box(.09,y,.82,.05,s)
    if prev is not None: arrow((.5,prev),(.5,y+.055))
    prev=y
txt(.08,.105,'各BasicBlock：Conv 3×3 → BN → ReLU → Conv 3×3 → BN\n→ ショートカットと加算 → ReLU。縮小時はショートカットも変換。',9)
save()

page('4. 姿勢特徴と転移学習の範囲', '姿勢103次元の内訳と、更新されるパラメータ。')
y=para(.85,'姿勢の前処理\n信頼度0.2以上の関節で中心を計算し、座標から引きます。可視関節のRMS半径で割って正規化します。motion特徴ではさらに肩中心・肩幅を基準に相対位置を作ります。')
y=para(y,'103次元の内訳\n・相対位置：17関節 × 2座標 = 34\n・前時点との差：17関節 × 2座標 = 34\n・関節信頼度：17\n・9本の骨の単位方向：9 × 2座標 = 18\n合計：34＋34＋17＋18 = 103')
y=para(y,'相対位置・変位は可視性でマスクし、先頭時点の変位は0です。変位はサンプル間差であり、秒あたりの物理的速度ではありません。MLPの2つのLinearの後にそれぞれReLUとDropout 0.1が入ります。')
y=para(y,'転移学習の範囲\nImageNet用1000クラス出力層を除去し、512→256を追加。CNNの学習率倍率は1.0で、他の層と同じ学習率で更新。BNの学習時統計も更新します。姿勢MLP・Transformer・位置埋め込み・出力ヘッドは新規学習です。')
save()

page('5. Transformerの内部', '2層／隠れ256／4ヘッド／各ヘッド64次元／FFN 2048。')
for y,s in [(.79,'入力 Linear 387→256 ＋ 位置埋め込み'),(.69,'Self-Attention：4ヘッド'),(.59,'Dropout → 残差加算 → LayerNorm'),(.49,'FFN：256→2048 → ReLU → Dropout → 256'),(.39,'Dropout → 残差加算 → LayerNorm'),(.29,'同じ構造の第2層 → 最終時点の256次元を選択')]:
    box(.10,y,.8,.055,s)
    if y<.79: arrow((.5,y+.1),(.5,y+.06))
math(.235,r'Q=ZW_Q,\quad K=ZW_K,\quad V=ZW_V',13)
math(.18,r'\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{64}}\right)V',14)
para(.115,'位置埋め込みは学習可能な [1,512,256] の先頭10位置。因果マスクはなく、窓内の全時点を参照します。窓をまたぐ隠れ状態は持ち越しません。',size=10)
save()

page('6. 状況分類器と集中度の出力', '状況分類器は集中度モデルとは別の重みを持ちます。')
y=para(.85,'状況分類器\n画像256＋姿勢128＝384次元を連結。Linear 384→256 → 2層Transformer → 最終時点 → ヘッド256→128→3 → Softmax。状況分類器を先に学習します。')
y=para(y,'集中度学習時の状況入力\nサンプルごとに、正解one-hotを50％の確率、状況モデルの推定確率を50％の確率で選択します。数値を半分ずつ混ぜる処理ではありません。状況モデルはno_gradで動作し、集中度誤差は状況モデルへ逆伝播しません。')
y=para(y,'集中度ヘッド\n最終時点256 → Linear 128 → ReLU → Dropout 0.1 → Linear 6。6個のlogitにSigmoidを適用します。')
math(y-.005,r'p_{ik}=\sigma(z_{ik}),\qquad \hat y_i=1+\sum_{k=1}^{6}p_{ik}',17)
para(y-.10,'例：[0.98, 0.95, 0.80, 0.30, 0.10, 0.02] → 4.15点。今回、閾値確率の単調性は強制していません。出力は1～7に収まりますが、常に整合した7クラス分布の期待値になるとは限りません。',size=10)
save()

page('7. 学習に使う損失関数', '集中度：順序分類BCE。授業状況：多クラス交差エントロピー。')
para(.85,'正解集中度 y、閾値 k=1,…,6、バッチ数 B とします。小数の合意ラベルも使えるよう、閾値教師値を作ります。')
math(.745,r't_{ik}=\operatorname{clip}(y_i-k,0,1),\quad p_{ik}=\frac{1}{1+e^{-z_{ik}}}',15)
para(.67,'y=4 → [1,1,1,0,0,0]\ny=4.3 → [1,1,1,0.3,0,0]')
math(.565,r'\mathcal{L}_{\mathrm{ord}}=-\frac{1}{6B}\sum_{i=1}^{B}\sum_{k=1}^{6}',17)
math(.505,r'\qquad\left[t_{ik}\log p_{ik}+(1-t_{ik})\log(1-p_{ik})\right]',15)
para(.43,'実装はBCEWithLogitsで数値安定性を確保しています。今回、補助スコア損失の重みは0で、クラス頻度重みも無効です。')
math(.32,r'q_{ic}=\frac{e^{a_{ic}}}{\sum_{j=1}^{3}e^{a_{ij}}},\qquad\mathcal{L}_{\mathrm{sit}}=-\frac{1}{B}\sum_i\log q_{i,c_i}',15)
para(.22,'a は状況分類のlogit、c は正解状況クラスです。状況分類の損失は別の学習段階で最小化します。\n回帰モードに切り替える場合は出力128→1、損失MSEとなり、出力の範囲制約はなくなります。',size=10)
save()

page('8. 検証で使う評価関数', '学習のBCEと、モデル選択のMSEは異なる量です。')
para(.85,'N は検証サンプル数。MSEを最小にしたモデルを選択します。RMSE・MAEは集中度と同じ「点」の単位です。')
math(.745,r'\mathrm{MSE}=\frac{1}{N}\sum_i(\hat y_i-y_i)^2',17)
math(.66,r'\mathrm{RMSE}=\sqrt{\mathrm{MSE}},\quad\mathrm{MAE}=\frac{1}{N}\sum_i|\hat y_i-y_i|',16)
math(.565,r'R^2=1-\frac{\sum_i(\hat y_i-y_i)^2}{\max(\sum_i(y_i-\bar y)^2,10^{-8})}',16)
math(.465,r'\rho_s=\operatorname{Corr}(\operatorname{rank}(y),\operatorname{rank}(\hat y))',14)
math(.375,r'\kappa_w=1-\frac{\sum_{a,b}w_{ab}O_{ab}}{\sum_{a,b}w_{ab}E_{ab}},\quad w_{ab}=\frac{(a-b)^2}{36}',15)
para(.28,'O は観測混同行列、E は周辺度数から求めた期待度数。κと一致率では真値・予測値を丸め、1～7に制限します。完全一致率は同じクラスの割合、±1一致率はクラス差が1以内の割合です。これらの検証指標から重み更新の勾配は計算しません。',size=10)
save()

page('9. 誤差逆伝播と勾配の流れ', '逆伝播は勾配の計算、最適化は勾配を使った重み更新です。')
para(.85,'zero_grad → 順伝播 → 損失 → backward → 勾配クリップ → AdamW.step の順で、各ミニバッチを処理します。')
math(.75,r'\frac{\partial\mathcal{L}_{\mathrm{ord}}}{\partial z_{ik}}=\frac{p_{ik}-t_{ik}}{6B}',20)
para(.655,'予測確率が教師値より高ければ正、低ければ負の勾配です。最終全結合層 z=Wu+b では次のように前段へ返します。')
math(.55,r'\frac{\partial L}{\partial W}=\sum_i\delta_i u_i^\top,\quad\frac{\partial L}{\partial b}=\sum_i\delta_i,\quad\frac{\partial L}{\partial u_i}=W^\top\delta_i',15)
para(.455,'ヘッド → TransformerのAttention・FFN・位置埋め込み → 融合層 → 画像CNN／姿勢MLPへ、連鎖律で勾配が流れます。最終時点の出力からも、Attentionを通じて他の時点へ勾配が流れます。')
math(.33,r'c_t=[0.5f_t;p_t;s],\quad\frac{\partial L}{\partial f_t}=0.5\left(\frac{\partial L}{\partial c_t}\right)_{\mathrm{image}}',15)
para(.225,'画像特徴の0.5倍は、この分岐の勾配にも作用します。共有CNNの勾配は10時点からの寄与を合算します。学習中のDropoutでは残された要素へ勾配が流れ、状況分類器はno_gradで切り離されます。',size=10)
save()

page('10. AdamWの更新式', '学習率 η=0.0001、重み減衰 λ=0.0001。')
para(.85,'全パラメータの勾配をまとめてノルム上限1.0に制限します。損失・予測・勾配が非有限のバッチは更新しません。')
math(.755,r'g\leftarrow g\min\left(1,\frac{1}{\Vert g\Vert_2+10^{-6}}\right)',17)
math(.65,r'm_n=\beta_1m_{n-1}+(1-\beta_1)g_n',17)
math(.58,r'v_n=\beta_2v_{n-1}+(1-\beta_2)g_n^2',17)
math(.49,r'\hat m_n=\frac{m_n}{1-\beta_1^n},\qquad\hat v_n=\frac{v_n}{1-\beta_2^n}',17)
math(.385,r'\theta_n=(1-\eta\lambda)\theta_{n-1}-\eta\frac{\hat m_n}{\sqrt{\hat v_n}+\epsilon}',18)
para(.275,'β1=0.9、β2=0.999、ε=10の−8乗。m は勾配、v は勾配二乗の移動平均です。初期バイアスを補正し、各パラメータの更新幅を調整します。重み減衰はBCEへの追加項ではなく更新時に分離して適用します。今回、学習率スケジューラと早期終了は無効です。',size=10)
save()

page('11. 実装との対応・補足', '資料の根拠と、設定変更時に変わる部分。')
y=para(.85,'参照実装\nscripts/lib/model_defs.py\n画像・姿勢エンコーダ、Transformer、2種類のヘッド。\nscripts/lib/training_options.py\n損失関数、AdamW、学習率制御。\nscripts/07_train.py\n前処理、状況学習、teacher forcing、逆伝播、検証。\nscripts/lib/pose_norm.py、scripts/lib/infer.py\n姿勢正規化と推論処理。')
y=para(y,'構成を変えた場合\nimage：画像256＋状況3＝259次元\nskeleton：姿勢128＋状況3＝131次元\nfusion：画像256＋姿勢128＋状況3＝387次元\nそれぞれ選択した入力次元から256次元へ射影します。状況特徴を無効にする場合も実装では3次元のゼロを残します。')
y=para(y,'GRUの選択肢もありますが、対象モデルはTransformerです。GRUなら連結特徴 → 2層GRU（hidden 256）→ 最終時点 → 同じ出力ヘッドになります。')
para(y,'動画推論には状況確率の人物間集約・時間平滑化もあります。検出・追跡・姿勢抽出は前処理で、集中度の損失からYOLOへ逆伝播する構成ではありません。',size=10)
save()
pdf.close()
print(OUT / 'model_architecture_detailed_ja.pdf')
print('pages:', num)

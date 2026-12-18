# 集中度推定モデル：詳細ブロック図と学習数式

作成日：2026-12-16。現在の実装と、次のチェックポイントの設定・重み形状を照合した資料。

`outputs/professional_school_for_teacher_educations/merged_consensus_fusion/merged_consensus_fusion.pt`

「今回」の対象が明示されていないため、この保存モデルを対象とする。別モデルでは設定が異なる可能性がある。以下の図はMermaid対応のMarkdownビューアで表示できる。

## 1. 確認した構成

| 項目 | 保存モデルの設定 |
|---|---|
| 入力 | RGB画像＋姿勢＋授業状況（fusion） |
| 時間窓 | 標準5秒、2 fps、T=10、均等サンプリング |
| 画像 | 上半身ROI、RGB、224×224、ImageNet事前学習ResNet18 |
| 画像特徴 | 256次元、融合前に0.5倍 |
| 姿勢 | COCO 17関節×(x,y,confidence)、motion特徴103次元→128次元 |
| 状況 | 聞く・書く・話し合うの3次元 |
| 時系列 | Transformer Encoder 2層、隠れ256、4ヘッド、FFN 2048 |
| 時間集約 | 最終時点の出力（last） |
| 集中度出力 | 6閾値の順序分類→連続集中度1～7 |
| 最適化 | AdamW、学習率0.0001、weight decay 0.0001 |
| 学習条件 | バッチ16、最大50 epoch、dropout 0.1 |
| 損失 | 閾値ごとのBCEを平均。補助スコア損失・クラス重みなし |
| 検証 | window分割、検証比率0.2、MSEで選択 |

学習率スケジューラなし、早期終了なし。`ordered_ordinal=false`なので、6個の閾値確率の単調性は強制されない。

## 2. 入力から出力までの全体図

Bはバッチ数、T=10は時点数。画像・姿勢のエンコーダ重みは、各時点で共通に使用する。

```mermaid
flowchart TD
 V[授業動画] --> D[人物検出・追跡／人物ごとの5秒窓]
 D --> S[同一人物の10時点を抽出]
 S --> I[上半身RGB画像系列]
 S --> P[姿勢系列：B×10×17×3]
 I --> IP[画像前処理・ImageNet正規化\nB×10×3×224×224]
 IP --> IE[ResNet18＋射影\n各時点256次元]
 IE --> IS[画像特徴を0.5倍\nB×10×256]
 P --> PN[可視関節の中心・RMS半径で座標正規化]
 PN --> PM[相対位置・時点間変位・信頼度・骨方向\nB×10×103]
 PM --> PE[MLP：103→256→128\nB×10×128]
 IP --> SC[独立した授業状況分類器\n画像・姿勢の別エンコーダ＋Transformer]
 PN --> SC
 SC --> SP[Softmax：聞く／書く／話し合う\nB×3]
 SP --> REP[10時点に同じ状況確率を展開\nB×10×3]
 IS --> CAT[特徴連結：256＋128＋3＝387]
 PE --> CAT
 REP --> CAT
 CAT --> PR[Linear：387→256\n学習可能な位置埋め込みを加算]
 PR --> TR[Transformer Encoder ×2\nB×10×256]
 TR --> LAST[最終時点を選択\nB×256]
 LAST --> H[Linear 256→128／ReLU／Dropout 0.1]
 H --> O[Linear 128→6：閾値logit]
 O --> SIG[Sigmoid：各閾値を超える確率]
 SIG --> Y[1＋6個の確率の総和\n連続集中度 B×1：1～7]
```

検出・追跡・姿勢抽出は集中度ネットワークの前処理。集中度損失からYOLOまで勾配を返して学習する構成ではない。動画推論では状況確率を複数人物で集約・平滑化する処理もあり、上図はネットワークへ入る1系列を示す。保存・表示のため整数化する場合は、出力を丸めて1～7へ制限する。

## 3. 転移学習部分：ResNet18の内部

BT=B×10として、全時点をまとめて同じCNNへ入力する。

```mermaid
flowchart TD
 A[RGB：BT×3×224×224] --> B[Conv 7×7／stride 2／64ch\nBatchNorm／ReLU\nBT×64×112×112]
 B --> C[MaxPool 3×3／stride 2\nBT×64×56×56]
 C --> D[残差ステージ1：BasicBlock ×2\n64ch／56×56]
 D --> E[残差ステージ2：BasicBlock ×2\n128ch／28×28]
 E --> F[残差ステージ3：BasicBlock ×2\n256ch／14×14]
 F --> G[残差ステージ4：BasicBlock ×2\n512ch／7×7]
 G --> H[Global Average Pooling\nBT×512×1×1]
 H --> I[Flatten：512]
 I --> J[新規Linear：512→256]
 J --> K[ReLU／Dropout 0.1]
 K --> L[B×10×256へ復元／0.5倍]
```

BasicBlockは「Conv 3×3→BN→ReLU→Conv 3×3→BN→残差加算→ReLU」。ステージ2～4の最初ではstride 2で縮小し、ショートカットにも1×1 Conv＋BNを入れて形状を合わせる。

元のImageNet用1000クラス全結合層を除き、512→256の射影を追加する。CNNはImageNetの学習済み重みで初期化し、射影・姿勢MLP・Transformer・出力ヘッドは新規に学習する。

このチェックポイントでは`backbone_lr_scale=1.0`であり、CNNも他の層と同じ学習率で更新する全面的なファインチューニング。`freeze_batchnorm=false`のため、学習時のBN統計も更新する。転移学習は主に画像枝に該当し、時系列Transformer自体に事前学習済み重みを読み込む処理はない。

## 4. 姿勢の103次元と時系列処理

姿勢座標は、信頼度0.2以上の関節の平均座標を引き、可視関節のRMS半径で割る。その後、motion特徴を計算する。

| 特徴 | 次元 | 内容 |
|---|---:|---|
| 肩基準の相対位置 | 34 | 17関節×2座標。肩中心を原点、肩幅を尺度とする。値は−5～5に制限 |
| 時点間変位 | 34 | 上記相対位置の前時点との差。先頭時点は0 |
| 関節信頼度 | 17 | 0～1に制限したconfidence |
| 骨の単位方向 | 18 | 9本×2座標 |
| 合計 | 103 | MLP 103→256→128の入力 |

骨方向は、左右肩、肩から腰、左右上腕・前腕、左右肩から鼻の9本。相対位置・変位は肩や関節の可視性でマスクする。変位はサンプル間の差であり、秒で除した物理的な速度ではない。

MLPの各Linearの後にReLUとDropout 0.1が入る。

```mermaid
flowchart TD
 X[10時点×387特徴] --> P[Linear 387→256＋位置埋め込み]
 P --> A[Multi-Head Self-Attention\n4ヘッド／各64次元]
 A --> B[Dropout／入力との残差加算／LayerNorm]
 B --> C[FFN：Linear 256→2048\nReLU／Dropout／Linear 2048→256]
 C --> D[Dropout／残差加算／LayerNorm]
 D --> E[同じ構造の第2 Encoder層]
 E --> F[10時点目の256次元を取り出す]
 F --> G[集中度ヘッド：256→128→6]
```

位置埋め込みは学習可能な`[1,512,256]`の先頭10位置を使用する。正弦波位置符号ではない。

各ヘッドでは、入力ZからQ=ZW_Q、K=ZW_K、V=ZW_Vを作り、

\[
 A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{64}}\right),\qquad O=AV
\]

を計算する。4ヘッドの出力を連結・線形変換することで、「どの時点の姿勢・画像を重視するか」を学習する。因果マスクは指定されておらず、窓内の全時点を相互参照する。最終時点の出力にも窓全体の情報が含まれる。窓をまたぐ隠れ状態の持ち越しはない。

実装にはGRUもあるが、この保存モデルはTransformer。GRUを選んだ場合は、連結特徴387→2層GRU（hidden 256）→最終出力256→同じヘッドとなる。

## 5. 授業状況分類器と学習の分離

状況分類器は集中度モデルとは別の重みを持つ。今回の保存設定では、同じ画像256＋姿勢128を連結した384次元を、Linear 384→256→2層Transformer→最終時点256→Linear 256→128→3へ通す。ヘッド中間にはReLU・Dropoutがある。

```mermaid
flowchart LR
 A[画像・姿勢] --> B[状況モデルを先に学習]
 B --> C[状況モデルを固定して推定\nno_grad]
 C --> D[推定状況確率]
 T[正解状況のone-hot] --> E[サンプルごとに選択\n正解50％／推定50％]
 D --> E
 E --> F[集中度モデルへ入力して学習]
 F --> G[集中度損失を逆伝播]
 G --> H[集中度モデルのCNN・MLP・Transformer・ヘッドを更新]
```

50％は各サンプルを選ぶ確率であり、正解と推定を数値的に半分ずつ混ぜる処理ではない。集中度損失は状況分類器へ逆伝播しない。検証時には状況分類器がある場合、その推定確率を使用する。

## 6. 学習に使う損失関数

### 集中度：順序分類BCE

正解集中度をy_i∈[1,7]、6個の出力logitをz_ik、閾値k=1,…,6とする。

\[
 t_{ik}=\operatorname{clip}(y_i-k,0,1),\quad
 p_{ik}=\sigma(z_{ik})=\frac{1}{1+e^{-z_{ik}}}
\]

整数ラベルならt_ikは「y_iがkを超えるか」の0/1。たとえばy=4では[1,1,1,0,0,0]。評価者平均y=4.3では[1,1,1,0.3,0,0]となり、小数ラベルも扱う。

\[
 \mathcal L_{ord}=-\frac{1}{6B}\sum_{i=1}^{B}\sum_{k=1}^{6}
 \left[t_{ik}\log p_{ik}+(1-t_{ik})\log(1-p_{ik})\right]
\]

実装は数値安定性の高い`binary_cross_entropy_with_logits`を使用する。連続スコアは

\[
 \hat y_i=1+\sum_{k=1}^{6}p_{ik}
\]

とする。たとえば確率[0.98,0.95,0.80,0.30,0.10,0.02]なら4.15点。単調性を強制していないため、厳密に整合した7クラス分布の期待値とは限らないが、スコアは1～7の範囲に収まる。

### 授業状況：多クラス交差エントロピー

状況logitをa_ic、正解クラスをc_iとして、

\[
 q_{ic}=\frac{e^{a_{ic}}}{\sum_{j=1}^{3}e^{a_{ij}}},\qquad
 \mathcal L_{sit}=-\frac1B\sum_i\log q_{i,c_i}
\]

を使う。集中度BCEとは別の学習段階で最小化する。

### 切り替え可能な損失

`objective=regression`なら最後のLinearは128→1となり、Sigmoid和を使わず、

\[
 \mathcal L_{MSE}=\frac1B\sum_i(\hat y_i-y_i)^2
\]

で学習する。この回帰出力自体には1～7の範囲制約がない。

順序分類では`score_loss_weight=λ`を指定するとBCEにSmooth L1を加えられる。

\[
 \mathcal L=\mathcal L_{ord}+\frac{\lambda}{B}\sum_i h(\hat y_i-y_i),\quad
 h(e)=\begin{cases}e^2/2&|e|<1\\|e|-1/2&|e|\ge1\end{cases}
\]

今回λ=0であり、この追加項は使わない。クラス頻度重みも無効。

## 7. 検証時のエラー評価

Nは検証サンプル数、e_i=ŷ_i−y_i、ȳは正解平均。学習損失BCEと、モデル選択に使うMSEは別の量。

\[
 MSE=\frac1N\sum_i e_i^2,\qquad RMSE=\sqrt{MSE},\qquad MAE=\frac1N\sum_i|e_i|
\]

\[
 R^2=1-\frac{\sum_i e_i^2}{\max(\sum_i(y_i-\bar y)^2,10^{-8})}
\]

MSEは大きな誤差を強く罰する。RMSE・MAEは元の集中度と同じ「点」の単位で解釈できる。R²は1に近いほど良い。

さらにSpearman順位相関（同順位は平均順位）、二次重み付きκ、整数化後の完全一致率・±1一致率を出力する。

\[
 \rho_s=\operatorname{Corr}(\operatorname{rank}(y),\operatorname{rank}(\hat y))
\]

\[
 \kappa_w=1-\frac{\sum_{a,b}w_{ab}O_{ab}}{\sum_{a,b}w_{ab}E_{ab}},\quad
 w_{ab}=\frac{(a-b)^2}{(7-1)^2}
\]

Oは観測混同行列、Eは周辺度数から求めた独立仮定の期待度数。真値・予測値を丸め1～7に制限したクラスをc_i・ĉ_iとすると、

\[
 Accuracy=\frac1N\sum_i\mathbf1[\hat c_i=c_i],\quad
 Within1=\frac1N\sum_i\mathbf1[|\hat c_i-c_i|\le1]
\]

となる。これらの検証指標から勾配を計算して更新する処理はない。

## 8. 誤差逆伝播とAdamW

逆伝播は損失から各パラメータの勾配を求める処理、AdamWはその勾配から更新量を決める処理。

```mermaid
flowchart TD
 A[バッチ読込／状況入力の選択] --> B[zero_grad：前バッチの勾配を消去]
 B --> C[順伝播：CNN・MLP→融合→Transformer→logit]
 C --> D[BCE損失を計算]
 D --> E[backward：連鎖律で全学習層の勾配を計算]
 E --> F[全パラメータの勾配ノルムを上限1.0に制限]
 F --> G[AdamW：1次・2次モーメントと重み減衰で更新]
 G --> H[次のミニバッチ]
```

今回のBCEのlogitに対する微分は、

\[
 \frac{\partial\mathcal L_{ord}}{\partial z_{ik}}
 =\frac{p_{ik}-t_{ik}}{6B}
\]

となる。正解より確率が高すぎれば正の勾配、低すぎれば負の勾配が生じる。

最終Linearの入力をu_i、z_i=Wu_i+b、δ_i=∂L/∂z_iとすると、

\[
 \frac{\partial L}{\partial W}=\sum_i\delta_i u_i^\top,\quad
 \frac{\partial L}{\partial b}=\sum_i\delta_i,\quad
 \frac{\partial L}{\partial u_i}=W^\top\delta_i
\]

で前段へ勾配を返す。ReLUでは正の入力部分、Dropoutでは学習時に残された部分へ勾配が流れる。TransformerではAttentionのQ・K・V、FFN、残差経路、位置埋め込みへ連鎖律で伝播する。最終時点のみを取り出しても、その出力がAttentionで他の時点を参照するため、他時点にも勾配が届く。

融合特徴がx_t=[0.5f_t,p_t,s_t]なら、画像特徴への勾配は

\[
 \frac{\partial L}{\partial f_t}=0.5\left(\frac{\partial L}{\partial x_t}\right)_{image}
\]

となる。その後、画像射影とResNet18へ戻る。同じCNNを10時点で共有しているため、CNNのパラメータ勾配は各時点の寄与を足し合わせたものになる。状況入力の先にある独立分類器では`no_grad`により計算グラフが切れている。

全パラメータの勾配をまとめてgとすると、勾配クリッピングは概ね

\[
 g\leftarrow g\min\left(1,\frac{1}{\|g\|_2+10^{-6}}\right)
\]

で表せる。大きな勾配による不安定な更新を抑える。損失・予測・勾配が非有限のバッチは更新しない。

更新ステップnで、クリップ後の勾配g_nについてAdamWは

\[
 m_n=\beta_1m_{n-1}+(1-\beta_1)g_n,\quad
 v_n=\beta_2v_{n-1}+(1-\beta_2)g_n^2
\]

\[
 \hat m_n=\frac{m_n}{1-\beta_1^n},\quad
 \hat v_n=\frac{v_n}{1-\beta_2^n}
\]

\[
 \theta_n=(1-\eta\lambda_{wd})\theta_{n-1}
 -\eta\frac{\hat m_n}{\sqrt{\hat v_n}+\epsilon}
\]

と更新する。今回η=10⁻⁴、λ_wd=10⁻⁴。使用環境のAdamW既定値はβ₁=0.9、β₂=0.999、ε=10⁻⁸。mは勾配の移動平均、vは勾配二乗の移動平均で、パラメータごとに更新幅を調整する。重み減衰はBCEに直接加算する損失項ではなく、更新時に分離して適用する。この実装はbias・BNを重み減衰から除外する専用グループを設けていない。

## 9. 実装との対応

- `scripts/lib/model_defs.py`：ResNet18、姿勢103次元特徴、Transformer、集中度・状況ヘッド。
- `scripts/lib/training_options.py`：BCE、任意のSmooth L1、AdamW、学習率制御。
- `scripts/07_train.py`：前処理、状況モデルの事前学習、teacher forcing、逆伝播、勾配クリップ、検証。
- `scripts/lib/pose_norm.py`：可視関節による姿勢座標の正規化。
- `scripts/lib/infer.py`：推論前処理、状況確率、集中度出力。
- `config.yaml`：5秒窓・2 fpsなどの前処理設定。

チェックポイントから構成と重み形状を確認した資料であり、学習の再実行や精度の再検証は行っていない。

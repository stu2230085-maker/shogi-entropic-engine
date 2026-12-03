# 評価システム・探索則 数学仕様書 (`math_spec`)

本ドキュメントは、本将棋AIエンジンにおける**確率測度評価・ゼロ和指数リスク測度・KL正則化変分自由エネルギーMCTS**の数学的定義、成立すべき定理、および C++17 実装上の数値安定性仕様を定める。

---

## 1. 離散確率測度空間 $\mathcal{P}([-1, 1])$

盤面集合を $\mathcal{S}$ とする。ニューラルネットの Value Distribution Head はスカラー勝率ではなく、区間 $[-1, 1]$ 上の離散確率測度

$$\nu(s) = (p_0, p_1, \dots, p_{K-1}) \in \Delta^{K-1} \quad \left(p_k \ge 0,\; \sum_{k=0}^{K-1} p_k = 1\right)$$

を出力する。ビン数は偶数かつ AVX2（256-bit SIMD × 8 レジスタ）に整合する **$K = 64$** とする。

### 1.1 中点サポートの定義
各ビンの代表点（サポート）を等間隔の中点として定義する：

$$z_k = -1 + \frac{2k + 1}{K} \qquad (k = 0, 1, \dots, 63)$$

この定義により厳密な鏡像対称性

$$z_{K-1-k} = -z_k$$

が成立する。したがって、手番反転（$Z \mapsto -Z$）に伴う反転測度 $\nu^\sharp$ は、配列の単純反転のみで誤差なく構成できる：

$$(\nu^\sharp)_k = p_{K-1-k}$$

### 1.2 モーメント
離散確率測度 $\nu$ の平均・分散・3次中心モーメントを次で定義する：

$$\mu(\nu) = \sum_{k=0}^{K-1} p_k z_k, \qquad \sigma^2(\nu) = \sum_{k=0}^{K-1} p_k (z_k - \mu)^2, \qquad \kappa_3(\nu) = \sum_{k=0}^{K-1} p_k (z_k - \mu)^3$$

---

## 2. ゼロ和指数リスク測度 $\rho(\nu)$

### 2.1 奇関数リスク回避度 $\beta(\mu)$
リスク回避度（逆温度）を平均 $\mu(\nu)$ の線形奇関数として定める：

$$\beta(\mu) = c \cdot \mu \qquad (0 \le c < 2)$$

- $\mu > 0$（優位）：$\beta > 0$（リスク回避＝手堅く勝ち切る）
- $\mu < 0$（劣勢）：$\beta < 0$（リスク選好＝荒らして勝負手を放つ）
- $\mu = 0$（互角）：$\beta = 0$（期待値評価と一致）

デフォルト値は $c = 1.5$ とし、USI オプションから $[0, 2)$ の範囲で変更可能とする。

### 2.2 評価汎関数の定義と数値安定接続
キュムラント母関数 $\psi(\lambda) = \ln \sum_{k=0}^{K-1} p_k e^{\lambda z_k}$ に基づき、評価汎関数 $\rho: \Delta^{K-1} \to [-1, 1]$ を次で定義する（$\varepsilon = 10^{-3}$）：

$$\rho(\nu) = \begin{cases} -\dfrac{1}{\beta} \ln \displaystyle\sum_{k=0}^{K-1} p_k e^{-\beta z_k} & (|\beta| \ge \varepsilon) \\[10pt] \mu - \dfrac{\beta}{2}\sigma^2 + \dfrac{\beta^2}{6}\kappa_3 & (|\beta| < \varepsilon) \end{cases}$$

**数値安定性（Log-Sum-Exp トリック）**:
$|\beta| \ge \varepsilon$ の計算ではオーバーフロー・アンダーフローを防ぐため、$M = \max_k (-\beta z_k)$ を用いて次式で評価する：

$$\rho(\nu) = -\frac{1}{\beta} \left( M + \ln \sum_{k=0}^{K-1} p_k \exp(-\beta z_k - M) \right)$$

---

## 3. 本評価汎関数の3大定理

### 定理 1（厳密なゼロ和反対称性）
任意の $\nu \in \Delta^{K-1}$ に対し、$\rho(\nu^\sharp) = -\rho(\nu)$ が成り立つ。

**証明**:
$\mu(\nu^\sharp) = -\mu(\nu)$ より $\beta' = \beta(\mu(\nu^\sharp)) = -\beta(\mu(\nu)) = -\beta$。
$|\beta| \ge \varepsilon$ のとき、$z_{K-1-k} = -z_k$ より

$$\rho(\nu^\sharp) = -\frac{1}{-\beta} \ln \sum_{k=0}^{K-1} p_{K-1-k} e^{\beta z_k} = \frac{1}{\beta} \ln \sum_{j=0}^{K-1} p_j e^{-\beta z_j} = -\rho(\nu)$$

$|\beta| < \varepsilon$ のときも $\sigma^2(\nu^\sharp) = \sigma^2(\nu),\; \kappa_3(\nu^\sharp) = -\kappa_3(\nu)$ より

$$\rho(\nu^\sharp) = (-\mu) - \frac{-\beta}{2}\sigma^2 + \frac{(-\beta)^2}{6}(-\kappa_3) = -\rho(\nu) \qquad \blacksquare$$

### 定理 2（有界性）
任意の $\nu \in \Delta^{K-1}$ に対し、$\min_k z_k \le \rho(\nu) \le \max_k z_k$（したがって $\rho(\nu) \in (-1, 1)$）が成り立つ。

### 定理 3（大域的な平行移動単調性）
確率変数 $Z \in [-1, 1]$ の分布を $+\delta$ だけ平行移動した分布を $\nu + \delta$ とする。パラメータが $0 \le c < 2$ を満たすならば、任意の分布 $\nu$ に対して評価逆転は起きない：

$$\left.\frac{d}{d\delta}\,\rho_{c(\mu+\delta)}(\nu + \delta)\right|_{\delta=0} > 0$$

**証明**:
固定された $\beta$ に対する平行移動不変性 $\rho_\beta(\nu + \delta) = \rho_\beta(\nu) + \delta$ より、連鎖律から

$$\left.\frac{d}{d\delta}\,\rho_{c(\mu+\delta)}(\nu + \delta)\right|_{\delta=0} = 1 + c \frac{\partial \rho_\beta(\nu)}{\partial \beta}$$

キュムラント母関数 $\psi(\lambda) = \ln \mathbb{E}[e^{\lambda Z}]$ の 2 階微分は指数チルト測度 $q_\lambda$ 下の分散 $\psi''(\lambda) = \mathrm{Var}_{q_\lambda}(Z)$ である。
$Z \in [-1, 1]$ より、**Popoviciu の不等式**から任意の測度 $q_\lambda$ で $0 \le \mathrm{Var}_{q_\lambda}(Z) \le \dfrac{(1 - (-1))^2}{4} = 1$ が成り立つ。
積分表示を用いると

$$\frac{\partial \rho_\beta}{\partial \beta} = -\frac{1}{\beta^2}\int_0^\beta t\,\psi''(-t)\,dt \in \left[-\frac{1}{2},\, 0\right]$$

したがって $0 \le c < 2$ ならば

$$1 + c\frac{\partial \rho_\beta}{\partial \beta} \ge 1 - \frac{c}{2} > 0 \qquad \blacksquare$$

### 補足：変分表現（Donsker-Varadhan 双対性）
$\beta > 0$ のとき、$\rho_\beta(\nu)$ は最悪ケースの分布歪みに対するロバスト最適化と等価である：

$$\rho_\beta(\nu) = \inf_{q \ll \nu} \left\{ \mathbb{E}_{Z \sim q}[Z] + \frac{1}{\beta}\,D_{\mathrm{KL}}(q \,\|\, \nu) \right\}$$

---

## 4. KL正則化変分自由エネルギー MCTS

探索木内部の計算量・メモリ消費を抑えるため、木内のノード価値伝播はスカラーの変分自由エネルギー $V_\tau$ で行い、測度 $\nu$ の合成は学習蒸留時（Stage 2）にルートでのみ実施する。

### 4.1 探索温度の冷却スケジュール
ノード $s$ の訪問回数 $N_s$ に応じて正則化温度 $\tau(N_s)$ を下げる：

$$\tau(N_s) = \frac{\tau_0}{\sqrt{1 + N_s / N_0}} \qquad (\text{初期値例: } \tau_0 = 0.25,\; N_0 = 16)$$

- 訪問が少ない浅い状態：事前方策 $p_\theta$ に近い滑らかな平均として振る舞う。
- $N_s \to \infty$：$\tau \to 0^+$ となり、厳密なミニマックス $\max_a Q(s, a)$ へ収束する。

### 4.2 行動価値 $Q(s, a)$ と FPU（First Play Urgency）
- 既訪問の合法手 $a$（$N(s, a) > 0$）：手番反転した子ノードの自由エネルギー
  $$Q(s, a) = -V_\tau(s')$$
- 未訪問の合法手 $a$（$N(s, a) = 0$）：親ノードのリーフ評価 $v_{\text{leaf}}(s) = \rho(\nu_\theta(s))$ からの減点
  $$Q_{\text{fpu}}(s) = v_{\text{leaf}}(s) - c_{\text{fpu}} \sqrt{\sum_{b:\, N(s,b) > 0} p_\theta(b \mid s)}$$

### 4.3 変分問題・最適方策・自由エネルギーバックアップ
ノード $s$ において、事前方策 $p_\theta(\cdot \mid s)$ からの KL 正則化付き期待効用最大化問題を解く：

$$\pi^*(s) = \arg\max_{\pi \in \Delta(\mathcal{A}(s))} \left\{ \mathbb{E}_{a \sim \pi}[Q(s, a)] - \tau(N_s)\,D_{\mathrm{KL}}(\pi \,\|\, p_\theta(\cdot \mid s)) \right\}$$

ラグランジュ未定乗数法により、最適値（変分自由エネルギー）と最適方策は解析的に与えられる：

$$V_\tau(s) = \tau(N_s) \ln \sum_{a \in \mathcal{A}(s)} p_\theta(a \mid s) \exp\!\left(\frac{Q(s, a)}{\tau(N_s)}\right)$$

$$\pi^*(a \mid s) = p_\theta(a \mid s) \exp\!\left(\frac{Q(s, a) - V_\tau(s)}{\tau(N_s)}\right)$$

※C++ 実装では $m = \max_{a \in \mathcal{A}(s)} Q(s, a)$ を引いた Log-Sum-Exp 形式で計算する。

### 4.4 並列探索における手選択則（正則化最適方策への追跡）
訪問比率が $\pi^*$ に追従するよう、Virtual Loss カウンタ $N_{\text{vloss}}(s, a)$ を含めて次手を選択する：

$$a^* = \arg\max_{a \in \mathcal{A}(s)} \frac{\pi^*(a \mid s)}{1 + N(s, a) + N_{\text{vloss}}(s, a)}$$

---

## 5. 学習時の損失関数

離散測度の順序幾何（ビン間の実数距離）を反映するため、交差エントロピーと **1次 Wasserstein 距離 $W_1$** を併用する。累積分布関数を $F_k = \sum_{j=0}^k p_j$、教師測度の累積分布関数を $\hat{F}_k = \sum_{j=0}^k \hat{p}_j$ とすると：

$$W_1(\nu, \hat{\nu}) = \frac{2}{K} \sum_{k=0}^{K-1} |F_k - \hat{F}_k|$$

全体の学習損失関数：

$$\mathcal{L} = \mathcal{L}_{\text{policy}} + \lambda_{\text{ce}}\left(-\sum_{k=0}^{K-1} \hat{p}_k \ln p_k\right) + \lambda_W\,W_1(\nu, \hat{\nu}) + \lambda_{\text{aux}}\,\mathcal{L}_{\text{aux}}$$

---

## 6. C++ 単体テスト（GoogleTest）の必須検証項目

`engine/src/math/` 実装時に必ず自動テストで検証する不変条件：

1. **ゼロ和反対称性**: ランダム生成した 1,000 個以上の測度 $\nu$ で $|\rho(\nu^\sharp) + \rho(\nu)| < 10^{-6}$。
2. **接続点の連続性**: $|\beta| = 10^{-3} \pm 10^{-6}$ の境界で厳密式と 3 次キュムラント近似が滑らかに一致すること。
3. **平行移動単調性**: $c \in [0, 2)$ に対し、分布を右シフトした際に $\rho$ が厳密に増加すること。
4. **極端分布の数値安定性**: 1点集中分布（ディラック測度）・両端 2 点分布（$\sigma^2 = 1$ 最大分散）・極小温度 $\tau = 10^{-5}$ の自由エネルギー $V_\tau$ で `NaN` / `Inf` が発生しないこと。
5. **極限一致**: $\tau \to 0^+$ で $V_\tau(s) \to \max_a Q(s, a)$、$\beta \to 0$ で $\rho(\nu) \to \mu(\nu)$ に収束すること。

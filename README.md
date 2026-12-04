# shogi-entropic-engine

**ゼロ和指数リスク測度（Entropic Risk Measure）** と **KL 正則化変分自由エネルギー MCTS** を単一の変分・キュムラント構造で統一した、C++17 製の将棋 AI エンジン（25.2M パラメータ：双方向 Dense GATv2 + Transformer with `smolgen`）。

> **Status (`v0.1.0-dev` — Weightless Engine Skeleton)**
> 本リリースは **学習済み重みを含まないエンジン骨格・推論基盤** です。C++17 盤面／合法手生成、数学評価コア、C++ ↔ Python ビット完全一致エンコーダ、並列バッチ MCTS、USI プロトコル、25.2M PyTorch モデル、および ONNX Runtime CUDA 推論（FP32 / FP16）までを統合・実測検証済みです。モデルの本格学習（Stage 1–3）および量子化（INT8 + QAT）は次フェーズ（Phase 5）として Google Colab + Google Drive 上で進めます。

---

## 1. 数学的評価システムの特徴

従来のスカラー勝率評価 $V(s) \in [-1, 1]$ では、「堅く穏やかな互角」と「1 手間違えると即詰みする激しい互角」を区別できません。本エンジンでは評価の像空間を **区間 $[-1, 1]$ 上の離散確率測度空間 $\mathcal{P}([-1, 1])$**（$K = 64$ 等間隔中点ビン）へ引き上げ、評価と木探索を同じ指数チルト／KL 正則化構造で統一しています（詳細は [`docs/math_spec.md`](docs/math_spec.md)）。

### ゼロ和指数リスク測度 $\rho(\nu)$
平均勝率 $\mu(\nu)$ に対し、リスク回避度（逆温度）を線形奇関数 $\beta(\mu) = c \cdot \mu$（$0 \le c < 2$、デフォルト $c = 1.5$）として定義します：

$$\rho(\nu) = \begin{cases} -\dfrac{1}{\beta} \ln \displaystyle\sum_{k=0}^{63} p_k e^{-\beta z_k} & (|\beta| \ge 10^{-3}) \\[8pt] \mu - \dfrac{\beta}{2}\sigma^2 + \dfrac{\beta^2}{6}\kappa_3 & (|\beta| < 10^{-3}) \end{cases}$$

この定義により、以下の 3 つの数学的性質が厳密に保証されます：
1. **厳密なゼロ和反対称性**：手番反転測度 $\nu^\sharp$（配列逆順）に対し $\rho(\nu^\sharp) = -\rho(\nu)$。優位時はリスク回避（安全に勝ち切る）、劣勢時はリスク選好（勝負手を放つ）が自然に発現します。
2. **有界性**：常に $\rho(\nu) \in (-63/64,\; 63/64)$ に収まり、詰み・必勝の終端値 $\pm 1.0$ と厳密に分離されます。
3. **大域的な平行移動単調性**：Popoviciu の不等式により、$0 \le c < 2$ の範囲ではいかなる極端な分布でも評価逆転が起きないことが証明されています。

### KL 正則化変分自由エネルギー MCTS $V_\tau(s)$
各ノード $s$ において、事前方策 $p_\theta(\cdot \mid s)$ からの KL 距離を正則化項とする変分問題の解析解で価値と最適方策を更新します：

$$V_\tau(s) = \tau(N_s) \ln \sum_{a \in \mathcal{A}(s)} p_\theta(a \mid s) \exp\!\left(\frac{Q(s, a)}{\tau(N_s)}\right), \qquad \tau(N_s) = \frac{\tau_0}{\sqrt{1 + N_s / N_0}}$$

訪問回数 $N_s \to \infty$ で $\tau \to 0^+$ となり、厳密なミニマックス $\max_a Q(s, a)$ に収束します。

---

## 2. モデルアーキテクチャ（約 25.2M パラメータ）

疎グラフによるバッチ推論崩れを防ぐため、将棋局面を **手番正規化済みの完全固定長 95 トークン**（盤面 81 マス + 自持駒 7 + 敵持駒 7）と `uint8` 密エッジ行列 `(95, 95, 12)` で表現します（詳細は [`docs/architecture.md`](docs/architecture.md)）。

| コンポーネント | 構成 | パラメータ数 |
| :--- | :--- | ---: |
| **Input Embedding** | `node_feat (95, 64) → 384` + 学習可能位置埋込 | 0.06M |
| **Front-end: Dense GATv2 × 3 層** | 双方向エッジ（outgoing $E_{ij}$ + incoming $E_{ji}$）、$d_g=16, d=384, H=12$、Pre-RMSNorm + SwiGLU | 4.89M |
| **Back-end: Transformer × 8 層** | 層間共有 `smolgen`（動的盤面バイアス生成）、$d=384, H=12, d_{\text{ff}}=1024$、Pre-RMSNorm + SwiGLU | 18.53M |
| **Policy Head** | 持駒ゲート融合 + `81 × 27 = 2187` 出力（dlshogi 互換） | 0.45M |
| **Value Distribution Head** | `[自玉ノード, 敵玉ノード, 盤面Pool, 持駒Pool]`（1536）→ 512 → 64 ビン測度 | 0.82M |
| **Aux Heads（学習時のみ）** | 利き圧力ポテンシャル `(81, 2)` + 残り手数分布 `(32,)` | 0.45M |
| **合計** | **学習時 `25.17M` / 推論 ONNX 時 `24.72M`（FP16 約 50 MB）** | **25.17M** |

---

## 3. 実測ベンチマーク（Google Colab / Tesla T4）

未学習 24.72M 推論モデルを ONNX エクスポートし、C++17 エンジン（`shogi_bench` + `OnnxRuntimeEvaluator`）から CUDA 上で実測した結果です（再現ノートブック：[`notebooks/01_build_and_bench.ipynb`](notebooks/01_build_and_bench.ipynb)）。

- **実行環境**: NVIDIA Tesla T4 (15,360 MiB) / Driver `580.82.07` / CUDA `13.0` / Intel Xeon 2.00 GHz (2 vCPU) / CMake `3.31.10` / Python `3.13.16`
- **検証内容**: 各バッチサイズで 20 回推論の平均スループット計測 + `startpos` から 500 ノードの並列バッチ MCTS 実行

| Precision | Batch `B` | Threads | Eval Latency (ms/batch) | Eval Throughput (pos/s) | MCTS NPS | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 (CUDA) | 1 | 4 | 7.09 | 141.0 | 129 | 405 |
| FP32 (CUDA) | 8 | 8 | 24.60 | 325.1 | 310 | 1173 |
| FP32 (CUDA) | 16 | 16 | 47.32 | 338.1 | 314 | 2197 |
| FP32 (CUDA) | 32 | 32 | 95.21 | 336.1 | 309 | 4373 |
| FP32 (CUDA) | 64 | 64 | 186.05 | 344.0 | 320 | 7573 |
| FP16 (CUDA) | 1 | 4 | 5.21 | 191.8 | 193 | 279 |
| FP16 (CUDA) | 8 | 8 | 18.12 | 441.5 | 479 | 663 |
| **FP16 (CUDA)** | **16** | **16** | **24.95** | **641.2** | **576** | **1175** |
| **FP16 (CUDA)** | **32** | **32** | **48.42** | **660.9** | **581** | **2263** |
| FP16 (CUDA) | 64 | 64 | 95.60 | 669.5 | 553 | 4375 |

**主な所見**:
- **FP16 高速化 ＆ 省 VRAM**: T4 の Tensor Core により FP32 比で推論スループットが **約 1.95 倍**（最大 669.5 pos/s）、ピーク VRAM がほぼ半減しました。
- **実戦スイートスポット**: `FP16 / BatchSize=16〜32` で **576〜581 NPS**・VRAM **1.18〜2.26 GB**（8 GB クラスのコンシューマ GPU でも十分動作するメモリ占有）。
- **低オーバーヘッドな C++ 探索**: 純粋推論（641.2 pos/s）に対して MCTS 込み（576 NPS）で **約 90% のスループット効率** を維持しており、特徴量エンコードや木探索のボトルネックは最小限です。
- **USI 結合確認**: `shogi_engine` に `shogi_25m_fp16.onnx`（CUDA）を読み込んだ 6 手自己対局で、ウォームアップ後 **581〜600 NPS** で正常完走・終了コード `0` を確認済み。

---

## 4. ビルド・テスト・実行方法

### 4.1 C++17 標準ビルド（外部依存なし・`DummyEvaluator`）
```bash
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHOGI_BUILD_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### 4.2 ONNX Runtime 有効ビルド（CPU / CUDA）
ONNX Runtime C++ SDK（`include/`, `lib/`）を配置したディレクトリを `ONNXRUNTIME_ROOT` に指定してビルドします（Colab 上では `notebooks/01_build_and_bench.ipynb` が公式 NuGet パッケージから自動取得します）。

```bash
cmake -S engine -B build_ort -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSHOGI_BUILD_TESTS=ON \
  -DSHOGI_USE_ONNXRUNTIME=ON \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build_ort --parallel
ctest --test-dir build_ort --output-on-failure
```

### 4.3 Python テスト ＆ ONNX エクスポート
```bash
pip install -e "./python[dev]"
pytest -c python/pyproject.toml python/tests -v

# 未学習ランダム重みの FP16 ONNX エクスポート
python3 python/export_onnx.py --output shogi_25m_fp16.onnx --precision fp16 --opset 17
```

### 4.4 USI エンジン実行 ＆ 主なオプション
`./build_ort/shogi_engine` を将棋所・ShogiGUI 等の USI 対応 GUI または標準入出力から起動します。

| USI オプション | 型 | デフォルト | 説明 |
| :--- | :---: | :---: | :--- |
| `RiskSlopeC` | string | `1.5` | 指数リスク測度の傾き $c \in [0.0, 1.99]$（`0.0` で期待値評価） |
| `Threads` | spin | `4` | 並列 MCTS ワーカースレッド数（ONNX バッチ効率のため `>= BatchSize` 推奨） |
| `BatchSize` | spin | `16` | バッチ推論の最大バッチサイズ |
| `Tau0` | string | `0.25` | KL 変分自由エネルギーの初期探索温度 $\tau_0$ |
| `FpuReduction` | string | `0.25` | 未訪問枝の FPU 減点係数 $c_{\text{fpu}}$ |
| `ModelPath` | string | *(空)* | `.onnx` モデルファイルパス（空文字時は `DummyEvaluator`） |
| `UseCuda` | check | `false` | `true` で ONNX Runtime CUDA Execution Provider を使用 |

---

## 5. リポジトリ構成 ＆ ドキュメント

```text
shogi-entropic-engine/
├── docs/
│   ├── plan.md                 # 全体ロードマップ・学習/量子化計画
│   ├── math_spec.md            # 確率測度・指数リスク測度 ρ_β・KL変分 MCTS V_τ の厳密仕様
│   └── architecture.md         # 95トークンテンソル契約・25.2Mモデル層構成・2187手ID定義
├── engine/
│   ├── CMakeLists.txt
│   ├── src/
│   │   ├── board/              # 81マスビットボード・SFEN・完全合法手生成・千日手判定
│   │   ├── math/               # 64ビン測度・ρ_β・V_τ・Log-Sum-Exp バックアップ
│   │   ├── eval/               # 特徴量エンコーダ・2187手ID・IEvaluator (Dummy / ONNX)
│   │   ├── search/             # Virtual Loss 付き並列バッチ MCTS
│   │   ├── usi/                # USI プロトコル
│   │   └── bench_main.cpp      # 推論 ＆ MCTS ベンチマーク CLI (shogi_bench)
│   └── tests/                  # GoogleTest（数学不変条件・perft・エンコーダ・探索/USI）
├── python/
│   ├── model/                  # Dense GATv2 + Transformer (smolgen) 25.2M モデル
│   ├── data/                   # 純粋 Python+NumPy 独立エンコーダ（クロス一致検証用）
│   ├── export_onnx.py          # 動的バッチ FP32/FP16 ONNX エクスポート ＆ ORT 検証
│   └── tests/                  # pytest（モデル・ONNX・27局面 C++/Python ビット完全一致）
├── notebooks/
│   └── 01_build_and_bench.ipynb # Google Colab ビルド ＆ GPU ベンチマーク
└── .github/workflows/
    └── ci.yml                  # C++17 ctest + Python/クロス一致テスト自動 CI
```

## 6. 今後の予定（Phase 5）
- **Stage 1**: 強豪ソフト教師データ（`hcpe`）＋未来評価値推移からのターゲット測度構築による教師あり事前学習（$W_1$ Wasserstein Loss + 補助タスク）
- **Stage 2**: KL 変分 MCTS による先読み経験測度の蒸留
- **Stage 3**: Gumbel MCTS 強化学習 ＋ Mixed-Precision INT8 / QAT 量子化

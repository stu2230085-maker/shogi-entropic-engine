# 開発計画書 — shogi-entropic-engine

## 1. プロジェクト概要・方針

- **目的**: 評価式と探索則に数学的な新規性を持たせた、ゼロから構築する将棋AIエンジン（約 25M パラメータ規模）。
- **コアの差別化**: 既存の `GATv2 + Transformer + MCTS` 構成に対し、評価値の像空間を「スカラー」から「離散確率測度空間 $\mathcal{P}([-1, 1])$」へ引き上げ、**ゼロ和指数リスク測度 $\rho_\beta$** と **KL正則化変分自由エネルギーMCTS $V_\tau$** を単一の変分・キュムラント構造で統一する。
- **リリース方針**: まずは**重みを含まないエンジン骨格（v0.1）**を完成させ、未学習ランダム重みでの推論・ベンチマーク（NPS / VRAM）まで通した状態で公開する。モデルの本格学習は公開後フェーズとして Google Colab + Google Drive 上で進める。

---

## 2. 言語・技術スタック

| 担当パート | 言語・技術 | 採用理由 |
| :--- | :--- | :--- |
| **将棋エンジン本体** | **C++17**（CMake + Ninja） | ビットボード盤面・合法手生成・USIプロトコル・並列MCTS・$\rho_\beta / V_\tau$ の高速数値計算 |
| **C++推論ランタイム** | **ONNX Runtime (C++ API)** | 固定長95トークンの静的グラフ推論で高速かつ軽量。PyTorch C++ フロントエンド（LibTorch）の非推奨化も踏まえ、本体は `IEvaluator` 抽象層を挟んで ONNX Runtime / AOTInductor / TensorRT を差し替え可能にする |
| **モデル定義・学習** | **Python 3.11+ / PyTorch 2.15** | Dense GATv2 + Transformer (smolgen付き) の実装、`torch.compile`、BF16混合精度学習、ONNXエクスポート |
| **棋譜・教師データ処理** | **Python + `cshogi`** | C実装による高速な盤面処理および標準的な `hcpe` 教師データ読み込み |
| **CI・自動検証** | **GitHub Actions** | push 毎の C++ ビルドチェック、`perft` テスト、数学的性質テストの自動実行 |
| **計算資源・データ保管** | **Google Colab + Google Drive** | ローカルPCのスペック・容量を消費せず、ビルド検証・GPUベンチマーク・学習をクラウドへ完全オフロード |

---

## 3. 学習・量子化計画（公開後フェーズ）

通常の「最終勝敗のみ」の学習では測度が2点分布に潰れ、固定分散の HL-Gauss では局面ごとのリスク差（分散 $\sigma^2$・歪度 $\kappa_3$）を表現できない。そのため、以下の3段階ハイブリッド学習を採用する。

### Stage 1: 教師あり事前学習（SL）— 未来評価値推移からの分布構築
- **データ**: 公開されている強豪ソフト生成の教師局面データ（`hcpe` 形式等）。
- **ターゲット測度 $\hat{\nu}(s_t)$ の構成**: 局面 $s_t$ における現時点評価値 $y_t$ だけじゃなく、$h$ 手先までの実戦評価値推移の散らばりと最終勝敗 $z_{\text{end}}$ を用いて、穏やかな局面（低分散）と激しい終盤（高分散・高歪度）が区別されるターゲット分布を構成する。
- **損失関数**: Policy 交差エントロピー + Value 交差エントロピー + **1次 Wasserstein 距離 $W_1$** + 補助タスク（玉への利き圧力ポテンシャル、残り手数分布）。
- **高速化**: BF16 混合精度 + `torch.compile` を Colab GPU 上で実行。

### Stage 2: MCTS 分布蒸留（Search Distillation）
- Stage 1 学習済みモデルを自身の KL 変分 MCTS に載せて短手数探索を実施。
- ルートノードにおいて、変分最適方策 $\pi^*(a \mid s)$ で子ノード測度を混合した**先読み後の経験測度**を生成：
  $$\hat{\nu}_{\text{tree}}(s) = \sum_{a \in \mathcal{A}} \pi^*(a \mid s)\,\nu_{\text{child}}(s, a)$$
- この経験測度を新たな教師分布として蒸留することで、探索によって露見した頓死スジ（歪度 $\kappa_3$）をニューラルネットへ直接フィードバックする。

### Stage 3: 省計算強化学習（Gumbel MCTS）＆ 混合精度量子化
- **強化学習**: 16〜32 回程度の極小シミュレーション数でも理論的な方策改善が保証される **Gumbel MCTS** で仕上げの微調整を回す。
- **量子化（FP16 → Mixed-Precision INT8）**:
  1. 標準ターゲットは **FP16**（約 50 MB、精度劣化ほぼゼロ）。
  2. 高速化版として **INT8（W8A8）** 化する際は、GATv2/Transformer の Softmax 周辺と 64 ビン確率測度を出力する **Value Distribution Head のみ FP16 に残す混合精度** を採用する。
  3. 終盤の詰み付近での丸め誤差を抑えるため、**QAT（Quantization-Aware Training）** を数エポック通してから ONNX 書き出しを行う。

---

## 4. Colab + Google Drive + GitHub 運用ルール

1. **GitHub には重い資産を置かない**: ソースコード、仕様書、CMake 設定、軽量テスト、Colab ノートブックのみ管理する。重み（`.onnx`, `.pt`）、`hcpe` データ、ONNX Runtime バイナリは `.gitignore` で除外する。
2. **Drive は倉庫、作業は必ず Colab の `/content`**: Drive マウント領域上で直接ビルドやデータ読み込みを行うと I/O ボトルネックが発生する。Colab 起動後に `/content`（ローカル SSD）へコピー・展開してから処理し、チェックポイントや成果物のみ Drive へ同期する。
3. **ビルド依存の自動取得**: CMake の `FetchContent` 等で GoogleTest / ONNX Runtime を自動取得し、環境構築の手間を最小化する。

---

## 5. リポジトリ構成

```text
shogi-entropic-engine/
├── docs/
│   ├── plan.md                # 本開発計画書
│   ├── math_spec.md           # 評価システム・MCTS の厳密な数式仕様
│   └── architecture.md        # テンソル契約 ＆ 25.2M モデル層構成
├── engine/                    # C++17 将棋エンジン本体
│   ├── CMakeLists.txt
│   ├── src/
│   │   ├── board/             # ビットボード・合法手生成・千日手・打ち歩詰め
│   │   ├── math/              # 64ビン測度・指数リスク ρ_β・自由エネルギー V_τ
│   │   ├── search/            # バッチ推論キュー・並列 MCTS
│   │   ├── eval/              # 特徴量エンコーダ・2187手ID・IEvaluator (Dummy / ONNX)
│   │   ├── usi/               # USI プロトコル入出力
│   │   └── bench_main.cpp     # 推論 ＆ MCTS ベンチマーク CLI
│   └── tests/                 # perft・数学不変条件・エンコーダ・探索/USI テスト
├── python/                    # PyTorch 25M モデル ＆ 学習パイプライン
│   ├── model/                 # Dense GATv2 + Transformer(smolgen) + 測度 Head
│   ├── data/                  # 独立エンコーダ（クロス一致テスト用）
│   ├── train/                 # Stage 1 (SL) / Stage 2 (蒸留) / Stage 3 (Gumbel & QAT)
│   └── export_onnx.py         # 未学習 / 学習済み重みの ONNX エクスポート
├── notebooks/                 # Google Colab 用ワークスペース
│   ├── 01_build_and_bench.ipynb
│   └── 02_train_pipeline.ipynb
└── .github/workflows/
    └── ci.yml                 # C++ 自動ビルド ＆ Python/クロス一致テスト
```

---

## 6. 開発ロードマップ

### Phase 1: 数式仕様・アーキテクチャ確定
- [x] 評価システム数式仕様（`docs/math_spec.md`）策定
- [x] テンソル契約 ＆ 25.2M モデル構成（`docs/architecture.md`）策定
- [x] リポジトリ初期セットアップ（`GEMINI.md` / `CMakeLists.txt` / GitHub Actions CI）

### Phase 2: C++17 コア ＆ 数学モジュールの構築・検証
- [x] ビットボード盤面表現・合法手生成・ルール判定（二歩・打ち歩詰め・千日手）
- [x] `perft` テストによる合法手生成の完全一致検証
- [x] `math/` モジュール実装（64ビン測度・$\rho_\beta$・$V_\tau$）
- [x] 数学的性質テスト（ゼロ和反対称性・有界性・平行移動単調性・数値安定性）全通過

### Phase 3: バッチ MCTS ＆ USI エンジンの完成（重みなし）
- [x] C++ ↔ Python 特徴量エンコーダ ＆ 2187手 Policy ID の 27 局面ビット完全一致検証
- [x] `IEvaluator` 抽象インターフェース ＆ `DummyEvaluator` 実装
- [x] Virtual Loss 付きマルチスレッド並列 MCTS ＆ バッチ推論キュー実装
- [x] USI プロトコル対応（36 手自己対局結合テスト含む）

### Phase 4: 25M モデル骨格の接続・ベンチマーク → v0.1 公開
- [x] PyTorch による双方向 Dense GATv2 (3層) + Transformer with smolgen (8層) 実装（25.17M）
- [x] パラメータ数検証 ＆ 未学習ランダム重みの ONNX（FP32 / FP16）エクスポート
- [x] `OnnxRuntimeEvaluator` 実装 ＆ Colab Tesla T4 上での実測（FP16 最大 669.5 pos/s / 581 NPS / VRAM 1.18–2.26 GB）
- [x] `README.md` 整備 ＆ エンジン骨格（v0.1）完成

### Phase 5: 本格学習 ＆ 量子化（Colab + Drive）
- [ ] Stage 1: 教師あり事前学習（SL + 未来評価値推移ターゲット測度 + $W_1$ Loss + 補助タスク）
- [ ] Stage 2: MCTS 経験測度蒸留
- [ ] Stage 3: Gumbel MCTS 強化学習 ＆ Mixed-Precision INT8 + QAT

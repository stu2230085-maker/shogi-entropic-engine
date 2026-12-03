# GEMINI.md — Agent Development Guide for `shogi-entropic-engine`

このリポジトリで実装・レビュー・テストを行う AI エージェント（Antigravity / Web agy 等）は、作業開始前に必ず本ガイドラインと `docs/` 配下の仕様書を読むこと。

---

## 1. 必読ドキュメント（Single Source of Truth）

実装前に該当するドキュメントを必ず参照し、数式やテンソル形状を勝手に改変しないこと。

1. `docs/plan.md` — 全体ロードマップ、技術スタック、学習・量子化方針
2. `docs/math_spec.md` — 64ビン確率測度 $\nu$、ゼロ和指数リスク測度 $\rho_\beta$、KL変分自由エネルギー MCTS $V_\tau$、単体テスト必須項目
3. `docs/architecture.md` — 95トークン固定長テンソル契約、25.2M モデル構造（Dense GATv2 3層 + Transformer with smolgen 8層）、`IEvaluator` 抽象インターフェース

---

## 2. 絶対厳守ルール

### 2.1 数学仕様・テンソル契約の厳守
- Value 測度のビン数は **`K = 64`（等間隔中点サポート $z_k = -1 + \frac{2k+1}{64}$）** で固定する。端点サポートや奇数ビンに変更しないこと。
- リスク回避度パラメータ $\beta(\mu) = c \cdot \mu$ は単調性定理のため **$0 \le c < 2$** を厳守する（デフォルト $c = 1.5$）。
- $|\beta| < 10^{-3}$ の領域では必ず 3 次キュムラント近似 $\mu - \frac{\beta}{2}\sigma^2 + \frac{\beta^2}{6}\kappa_3$ へ滑らかに接続し、ゼロ除算・桁落ちを防ぐこと。
- $\rho_\beta$ および $V_\tau$ の対数和指数計算には必ず **Log-Sum-Exp トリック** を適用すること。
- ニューラルネット入力は **常に手番側を先手（盤面下側）に正規化** した固定長 95 トークン（盤面 81 + 自持駒 7 + 敵持駒 7）で統一する。

### 2.2 技術スタック・ファイル管理
- C++ コードは **C++17** 標準準拠で記述する（OS固有の非標準拡張を避ける）。
- **LibTorch（PyTorch C++ フロントエンド）は使用しない**。C++ 推論は `IEvaluator` 抽象層越しに行い、実推論バックエンドは ONNX Runtime (C++ API) とする。
- 重みファイル（`.onnx`, `.pt`, `.pth`）、棋譜データ（`.hcpe`, `.kif`, `.sfen`）、ビルド成果物、サードパーティの巨大バイナリは **絶対にコミットしない**。

### 2.3 完了条件（テスト必須）
- テストが 1 件でも失敗する状態、またはビルドが通らない状態でタスク完了を宣言しないこと。
- 変更後は必ずローカル／サンドボックスでビルドおよび全テストを実行し、成功ログを確認すること。

---

## 3. ビルド・テストコマンド

### C++17 エンジン
```bash
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHOGI_BUILD_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Python モデル・検証スクリプト
```bash
pytest python/tests -v
```

---

## 4. ディレクトリ責務と並列作業（`/swarm`）時のファイル境界

並列タスク実行時のコンフリクトを防ぐため、各モジュールは担当ディレクトリ外を原則変更しないこと。

| モジュール | 担当パス | 備考 |
| :--- | :--- | :--- |
| 数学評価コア | `engine/src/math/`, `engine/tests/math_test.cpp` | 盤面・探索に依存しない純粋計算 |
| 盤面・合法手生成 | `engine/src/board/`, `engine/tests/board_test.cpp`, `engine/tests/perft_test.cpp` | `math/` や `eval/` に依存しない |
| 特徴量・推論抽象層 | `engine/src/eval/`, `engine/tests/eval_test.cpp` | `board/` に依存、`docs/architecture.md` 準拠 |
| 並列バッチ MCTS | `engine/src/search/`, `engine/tests/search_test.cpp` | `board/`, `math/`, `eval/` を統合 |
| USI プロトコル | `engine/src/usi/`, `engine/src/main.cpp` | エンジン起動・標準入出力制御 |
| PyTorch 25.2M モデル | `python/model/`, `python/export_onnx.py`, `python/tests/` | C++ 側と独立して開発可能 |

---

## 5. コミット・PR 規約

- 1 つの Issue に対して 1 つの作業ブランチ・PR を基本とする。
- コミットメッセージは Conventional Commits 形式（`feat:`, `fix:`, `test:`, `docs:`, `chore:`）を使う。
- 仕様の変更が必要な場合はコードより先に `docs/` 配下の仕様書を更新し、PR 説明に根拠を明記する。

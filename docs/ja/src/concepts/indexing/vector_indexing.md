# Vector インデキシング

Vector インデキシングは、類似性ベースの検索を支える仕組みです。ドキュメントのベクトルフィールドがインデキシングされると、Laurus はエンベディングベクトルを専用のインデックス構造に格納し、高速な近似最近傍探索（Approximate Nearest Neighbor, ANN）を可能にします。

## Vector インデキシングの仕組み

```mermaid
sequenceDiagram
    participant Doc as Document
    participant Embedder
    participant Normalize as Normalizer
    participant Index as Vector Index

    Doc->>Embedder: "Rust is a systems language"
    Embedder-->>Normalize: [0.12, -0.45, 0.78, ...]
    Normalize->>Normalize: L2 normalize
    Normalize-->>Index: [0.14, -0.52, 0.90, ...]
    Index->>Index: Insert into index structure
```

### ステップごとの流れ

1. **エンベディング（Embed）**: テキスト（または画像）が、設定されたエンベッダーによってベクトルに変換される
2. **正規化（Normalize）**: ベクトルは **Cosine メトリックの場合のみ** L2 正規化される（大きさ不変なメトリック）。Euclidean / DotProduct / Manhattan のフィールドは距離を保つため元のベクトルのまま保存される
3. **インデキシング（Index）**: ベクトルが設定されたインデックス構造（Flat、HNSW、または IVF）に挿入される
4. **フラッシュとコミット（Flush and commit）**: バッファのベクトルが見積もりで 256 MiB か 100,000 本に達すると、セグメントとして永続ストレージに書き出される。`commit()` が残りを書き、すべてを検索できるようにする

## インデックスタイプ

Laurus は 3 種類のベクトルインデックスタイプをサポートしており、それぞれ異なるパフォーマンス特性を持ちます。

### 比較

| 特性 | Flat | HNSW | IVF |
| :--- | :--- | :--- | :--- |
| **精度** | 100%（厳密） | 約 95-99%（近似） | 約 90-98%（近似） |
| **検索速度** | O(n) 線形スキャン | O(log n) グラフ走査 | O(n/k) クラスタスキャン |
| **メモリ使用量** | 低 | 高（グラフエッジ） | 中程度（セントロイド） |
| **インデックス構築時間** | 高速 | 中程度 | 低速（クラスタリング） |
| **最適な用途** | 1 万ベクトル未満 | 1 万 - 1,000 万ベクトル | 100 万ベクトル以上 |

### Flat インデックス

最もシンプルなインデックスです。クエリベクトルを格納されたすべてのベクトルと比較します（総当たり）。

```rust
use laurus::vector::FlatOption;
use laurus::vector::core::distance::DistanceMetric;

let opt = FlatOption {
    dimension: 384,
    distance: DistanceMetric::Cosine,
    ..Default::default()
};
```

- **利点**: 100% の再現率（厳密な結果）、シンプル、低メモリ
- **欠点**: 大規模データセットでは低速（線形スキャン）
- **使用場面**: ベクトル数が約 1 万未満の場合、または厳密な結果が必要な場合

### HNSW インデックス

**Hierarchical Navigable Small World** グラフ。デフォルトで最も一般的に使用されるインデックスタイプです。

```mermaid
graph TB
    subgraph "Layer 2 (sparse)"
        A2["A"] --- C2["C"]
    end

    subgraph "Layer 1 (medium)"
        A1["A"] --- B1["B"]
        A1 --- C1["C"]
        B1 --- D1["D"]
        C1 --- D1
    end

    subgraph "Layer 0 (dense - all vectors)"
        A0["A"] --- B0["B"]
        A0 --- C0["C"]
        B0 --- D0["D"]
        B0 --- E0["E"]
        C0 --- D0
        C0 --- F0["F"]
        D0 --- E0
        E0 --- F0
    end

    A2 -.->|"entry point"| A1
    A1 -.-> A0
    C2 -.-> C1
    C1 -.-> C0
    B1 -.-> B0
    D1 -.-> D0
```

すべてのベクトルがレイヤー 0 にあり、各レイヤーのベクトルのうち約 `m` 件に 1 件が、1 つ上のレイヤーにも載ります。デフォルトの `m`（16）では、レイヤー 1 に 6%、レイヤー 2 に 0.4% のベクトルが載ります。

HNSW アルゴリズムは、上位の疎なレイヤーから下位の密なレイヤーへと検索し、各レベルで検索空間を絞り込みます。

```rust
use laurus::vector::HnswOption;
use laurus::vector::core::distance::DistanceMetric;

let opt = HnswOption {
    dimension: 384,
    distance: DistanceMetric::Cosine,
    m: 16,                  // max connections per node per layer
    ef_construction: 200,   // search width during index building
    ..Default::default()
};
```

#### HNSW パラメータ

| パラメータ | デフォルト | 説明 | 影響 |
| :--- | :--- | :--- | :--- |
| `m` | 16 | レイヤーごとのノードあたりの最大双方向接続数 | 大きいほど再現率が向上するが、メモリ消費が増加 |
| `ef_construction` | 200 | インデックス構築時の探索幅 | 大きいほど再現率が向上するが、構築が低速に |
| `dimension` | 128 | ベクトルの次元数 | エンベッダーの出力と一致させる必要あり |
| `distance` | Cosine | 距離メトリクス | 下記の距離メトリクスを参照 |

**チューニングのヒント:**

- 再現率を向上させるには `m` を増やす（例: 32 または 64）。ただしメモリ消費が増加する
- `m` は 8 以上にする。接続数が少ないと検索が文書を見落とし、`ef_search` を大きくしても一部しか取り戻せない。SIFT のベクトル 10 万件で `ef_search` を 400 にしたときの recall@10 は、`m` が 2 で 0.70、4 で 0.98、8 で 0.999 だった
- インデックス品質を向上させるには `ef_construction` を増やす（例: 400）。ただし構築時間が増加する
- 検索時には、検索リクエストで設定する `ef_search` パラメータが探索幅を制御する
- フィルター付きの検索では、フィルターなしより大きい `ef_search` が必要になる。同じベクトルで `m` が 16 のとき、`ef_search` が 10・50・200 の recall@10 は 0.80・0.98・0.999 だったが、文書の 1 割だけを通すフィルターを付けると 0.40・0.87・0.996 だった。フィルターが通す文書が少なく、セグメントが [graph を使わずに直接採点する](../search/vector_search.md#filter-aware-hnsw-トラバーサル) ときは、`ef_search` がいくつでも exact な検索になる

#### 長さの違うベクトルと `DotProduct`

内積では、長いベクトルはほかのどのベクトルにとっても近くなります。内積だけでリンクを選ぶと、ほとんどのベクトルが長いベクトル 1〜2 件にしかつながらず、検索は最良の文書を見つける前に終わります。そのため Laurus は、内積で選んだ近傍が `m` 件に満たないベクトルを、ユークリッド距離で近いベクトルにもつなぎます（Issue #2088）。

- このようなベクトルは、グラフの構築時に 2 回目の探索が要ります。構築時間は、正規化していないテキスト埋め込みで 25〜50% 増え、一部だけが極端に長い音楽推薦のベクトルでは 2.6 倍になりました。
- 長さの差が 2% 以内のベクトル（正規化済みのベクトルなど）と、ほかのメトリックのフィールドは、そのメトリックだけでリンクを選び、余分なコストはかかりません。
- 大半の文書と逆を向いたクエリでは、最も短い文書が最良の文書になり、検索がその一部を見落とすことがあります。`ef_search` を大きくすると、見つかる文書が増えます。
- この変更の前に書かれたセグメントのグラフは、マージされるかインデックスを再構築するまで変わりません。

### IVF インデックス

**Inverted File Index**。ベクトルをクラスタに分割し、関連するクラスタのみを検索します。

```mermaid
graph TB
    Q["Query Vector"]
    Q --> C1["Cluster 1\n(centroid)"]
    Q --> C2["Cluster 2\n(centroid)"]

    C1 --> V1["vec_3"]
    C1 --> V2["vec_7"]
    C1 --> V3["vec_12"]

    C2 --> V4["vec_1"]
    C2 --> V5["vec_9"]
    C2 --> V6["vec_15"]

    style C1 fill:#f9f,stroke:#333
    style C2 fill:#f9f,stroke:#333
```

```rust
use laurus::vector::IvfOption;
use laurus::vector::core::distance::DistanceMetric;

let opt = IvfOption {
    dimension: 384,
    distance: DistanceMetric::Cosine,
    n_clusters: 100,   // number of clusters
    n_probe: 10,       // least number of clusters to search at query time
    ..Default::default()
};
```

#### IVF パラメータ

| パラメータ | デフォルト | 説明 | 影響 |
| :--- | :--- | :--- | :--- |
| `n_clusters` | 100 | ボロノイセル（Voronoi Cell）の数 | クラスタ数が多いほど検索は高速になるが、再現率は低下 |
| `n_probe` | 1 | クエリ時に検索するクラスタ数の下限 | 大きいほど再現率が向上するが、検索が低速に |
| `dimension` | （必須） | ベクトルの次元数 | エンベッダーの出力と一致させる必要あり |
| `distance` | Cosine | 距離メトリクス | 下記の距離メトリクスを参照 |

**チューニングのヒント:**

- `n_clusters` はベクトル数 `n` に対して `sqrt(n)` 程度に設定する
- 再現率と速度のバランスを取るため、`n_probe` を `n_clusters` の 5-20% に設定する
- IVF はトレーニングフェーズが必要なため、初回のインデキシングが遅くなる場合がある
- 近い方から `n_probe` 個のクラスタに、検索が求める件数のベクトルがなければ、次に近いクラスタも調べる。セグメントが小さい場合や、削除やフィルターがある場合も、結果の件数は不足しない（Issue #2092）。ただし、揃うのは件数で、再現率ではない。デフォルトの設定で 10 件を求める検索は、1,000 件のセグメントで上位 10 件の 60〜90% を見つけた。再現率を上げるには `n_probe` を大きくする

#### `DotProduct` のクラスタ

内積では、長いセントロイドはほとんどのベクトルにとって近くなり、少数のクラスタに大半のベクトルが集まってしまいます。そのため Laurus は、`DotProduct` のフィールドのベクトルを、`Cosine` と同じように、長さによらず向きでクラスタに分けます（Issue #2090）。セントロイドは元の長さのままのベクトルの平均で、検索はクエリとの内積が大きいセントロイドのクラスタを調べます。

- `n_probe` を `n_clusters` の 10% にすると、正規化していないテキスト埋め込みと音楽推薦のベクトルでは、検索がベクトルの 9〜11% を調べて、上位 10 件の 81〜96% を見つけました（ベクトル 20,000 件、クラスタ 141 個）。
- 値がランダムなベクトルや、大半が同じような向きで一部だけが数十倍長いベクトルでは、向きだけでは上位の文書を見分けにくくなります。テストでは、同じ `n_probe` で 32% しか見つからない場合がありました。このようなベクトルでは、`n_probe` を大きくするか、HNSW のフィールドを使ってください。
- クラスタの作成には、`Cosine` と同じくらいの時間がかかります。以前は学習が早く終わりすぎていたため、コミットは前より長くなります。768 次元のベクトル 20,000 件・クラスタ 141 個で 0.3 秒から 1.5 秒に、64 次元のベクトル 100,000 件・クラスタ 316 個で 0.7 秒から 2.8 秒になりました（32 スレッド）。
- この変更の前に書かれたセグメントのクラスタは、マージされるかインデックスを再構築するまで変わりません。

## 距離メトリクス（Distance Metrics）

| メトリクス | 説明 | 値の範囲 | 最適な用途 |
| :--- | :--- | :--- | :--- |
| `Cosine` | 1 - コサイン類似度 | [0, 2] | テキストエンベディング（最も一般的） |
| `Euclidean` | L2 距離 | [0, +inf) | 空間データ |
| `Manhattan` | L1 距離 | [0, +inf) | 特徴ベクトル |
| `DotProduct` | 負の内積 | (-inf, +inf) | 内積で学習した埋め込み（正規化の有無を問わない） |
| `Angular` | 角度距離 | [0, pi] | 方向の類似性 |

```rust
use laurus::vector::core::distance::DistanceMetric;

let metric = DistanceMetric::Cosine;      // Default for text
let metric = DistanceMetric::Euclidean;    // For spatial data
let metric = DistanceMetric::Manhattan;    // L1 distance
let metric = DistanceMetric::DotProduct;   // For embeddings trained for it
let metric = DistanceMetric::Angular;      // Angular distance
```

> **注意:** ベクトルがインデキシング前に自動的に L2 正規化されるのは **`Cosine` メトリックの場合のみ**です。正規化は大きさ不変なので Cosine では安全（かつ int8 量子化の範囲も締まる）ですが、大きさに依存するメトリックでは距離が変わってしまうため、`Euclidean` / `DotProduct` / `Manhattan` のフィールドは正規化せずに保存されます。距離が小さいほど、より類似していることを示します。
>
> **マイグレーション注記:** この挙動が修正される前に作成した非 Cosine フィールドは、ディスク上に L2 正規化済みのベクトルを持ちます（元の大きさは復元できません）。正しい距離を得るにはインデックスを再構築してください。

## 量子化（Quantization）

デフォルトでは、ベクトルはディスク上で **8 ビットスカラー量子化された
整数** として保存されます（Issue #481 Stage 1）。以前の 32 ビット浮動
小数点形式と比較して **約 4 倍小さく**、recall 損失は実用上ほぼ無視
できる範囲（f32 ground truth に対して Recall@10 ≥ 0.95 — recall テスト
`laurus/tests/vector_recall_test.rs` 参照）です。

| 方式 | Enum バリアント | 説明 | メモリ削減率 | 対応インデックス |
| :--- | :--- | :--- | :--- | :--- |
| **スカラー 8 ビット** *(デフォルト)* | `Scalar8Bit` | per-segment global affine による `u8` 量子化 | 約 4 倍 | HNSW、Flat、IVF |
| **プロダクト量子化** | `ProductQuantization { subvector_count }` | Issue #481 Stage 3 — `M × 256` centroid の codebook（segment ごとに学習、または `pq_codebook_path` で[一度だけ学習して共有](#共有-pq-codebookissue-631)）、各ベクトルを `M` バイトで保存 | 約 16-64 倍 | HNSW |
| **PQ FastScan** *(実験的)* | `ProductQuantizationFastScan { subvector_count }` | Issue #695 — `M × 16` centroid、各ベクトルを `M` 個の 4 ビットコードで保存。cargo feature `pq-fastscan` が必要 | 約 32-128 倍 | HNSW |
| **Float16** | `Float16` | Issue #623 — IEEE 754 半精度、1 次元あたり 2 バイト。学習は不要（[Float16](#float16issue-623) を参照） | 約 2 倍 | HNSW、Flat、IVF |

Product Quantization と PQ FastScan が対応する距離メトリクスは
`Euclidean` と `Cosine` のみです。これ以外のメトリクスを使った HNSW
フィールド定義は拒否されます。既存インデックスを開くと警告されますが、
`Engine::update_field` で修復できます。その他の距離メトリクスには
`Scalar8Bit` や `Float16` などの非 PQ quantizer を選択してください。

インデックス型が対応していない quantizer を Flat / IVF のフィールドに
指定すると、インデックスの作成時とフィールドの追加・更新時に拒否します
（Issue #1457）。

> **破壊的変更（Issue #1457）:** Flat / IVF のフィールドに
> `ProductQuantization`（または `ProductQuantizationFastScan`）を
> 指定すると、以前はエラーにならず `Scalar8Bit` で保存されていました。
> 今は拒否し、`schema.toml` に既にそのフィールドがあるインデックスは
> 開けません。セグメントは既に `Scalar8Bit` なので、`schema.toml` の
> そのフィールドの quantizer を `Scalar8Bit` に書き換えれば、そのまま
> 開けます。`Float16` に移すときは、まず開いてから `update_field` で
> quantizer を変えてください（reindex になります）。

```rust
use laurus::vector::HnswOption;
use laurus::vector::core::quantization::QuantizationMethod;

// `quantizer` は `Scalar8Bit` がデフォルト。下記は
// `HnswOption { dimension: 384, ..Default::default() }` と等価。
let opt = HnswOption {
    dimension: 384,
    quantizer: QuantizationMethod::Scalar8Bit,
    ..Default::default()
};
```

> **破壊的変更（Issue #481 Stage 1）:** `quantizer` フィールドはもはや
> `Option<QuantizationMethod>` ではなく必須となり、デフォルトは
> `Scalar8Bit` です。f32 のままディスクに保存する形式は廃止されまし
> た。Stage 1 より前に作成した既存 vector index は意図的に読み取り
> 不可能で、ソースデータからの再構築が必要です。

### Scalar8Bit のしくみ

- 各 segment は flush 時に f32 ベクトル群から **global** な
  `(offset, scale)` ペア 1 組をトレーニング
  （`offset = min`, `scale = (max - min) / 255`）。
- 各 `f32` 要素は `u8 = clamp(round((v - offset) / scale), 0, 255)`
  でエンコード。
- 値が segment の範囲に収まるクエリも、segment のペアでエンコードする。
  範囲に収まっている必要はない（Issue #2085）。
  - Cosine / Angular / DotProduct では、範囲の外の値を持つクエリと、値の
    幅が範囲の 1/16 に満たないクエリに、クエリ自身の `min` と `max` から
    求めた専用の `(offset, scale)` ペアを使い、丸めで失われる分を 2 組目の
    符号で補う。
  - Euclidean / Manhattan では、範囲の外にはみ出した分を距離に加える。
    Euclidean では、その分を 2 組目の符号で持つ。範囲の幅より遠くまで
    はみ出すときは、3 組目も使う。
  - 符号が 1 組増えるごとに、候補ごとに int8 の内積が 1 回増える。範囲に
    収まるクエリでは増えない。
- 各ベクトル単位のメタデータ（`sum_q: u32`, `norm_q: f32`）を
  事前計算して int8 ペイロードと併置するため、cosine 検索の hot loop
  は int8 SIMD multiply-accumulate 1 回 + scalar 補正 3 回に縮約され、
  検索時の per-element dequantize は不要。
- segment ファイルは `LVS1` magic + 16 byte header で始まり、reader
  はロード時にフォーマットを判定。header はバージョン（機能のはしご:
  v2 = HNSW グラフブロックの ordinal エンコード、v3 = セグメントごとの
  フィールド名辞書）を持ち、v3 以降は辞書そのものも header に載る —
  各レコードはフィールド名をインラインで繰り返す代わりに 16 ビット ID
  で参照する。
- 行の置き場所はロードモードで決まります。
  どちらのモードも同じ int8 カーネルを使い、同じスコアを返します。
  デフォルトの mmap ベースの `FileStorage`（`Lazy`）では、int8 の行とメタデータをマップしたセグメントファイルからその場で読みます（Issue #1463）。
  ヒープにはコピーせず、検索は候補ごとの確保をしません。
  `Eager` ロード（`MemoryStorage`、または `LAURUS_NO_MMAP=1` を指定した `FileStorage`）では、セグメントのロード時に行をメモリにコピーし、各行の末尾を 32 バイトの倍数までゼロで埋めます。
  Windows では、merge が削除したマップ中のセグメントファイルは、その reader が破棄されるまでディスクに残ります。
  残ったファイルは次回のオープン時に削除されます。

### Two-stage rerank（Issue #481 Stage 2）

Stage 1 ではベクトルを int8 のみで保持します。グラフ検索は完全に int8
距離に対して行われ、高速ですがわずかな量子化誤差が入ります。Stage 2
ではフィールド単位で **任意の** f32 sidecar を追加し、上位候補を元の
完全精度ベクトルで再スコアできるようにします:

1. HNSW int8 グラフ検索が量子化コサイン距離で最大 `ef_search` 件の
   候補を返す。
2. 上位 `top_k * rerank_factor` 件を [LRS1
   sidecar](#lrs1-rerank-sidecar)（`*.hnsw.f32`）から読み込んだ f32
   ベクトルで再スコアする。
3. 新しいランキングを `top_k` に切り詰めて返す。

Issue #932 以降、同じ sidecar 機構は共有 `RerankPipeline`（#650）を
通じて Flat / IVF でも機能します（以下の説明は Stage 2 の元ホストである
HNSW を例にしています）。Stage 2 はフィールド単位で
[`HnswOption.rerank_storage`](../../laurus-cli/schema_format.md#rerank-storage)
で opt-in します:

```rust
use laurus::vector::HnswOption;
use laurus::vector::core::rerank::RerankStorageKind;

let opt = HnswOption {
    rerank_storage: Some(RerankStorageKind::F32),
    ..HnswOption::default()
};
```

クエリ側は `VectorIndexQuery::rerank_factor`（low-level）、
`SearchRequestBuilder::vector_rerank_factor`（engine）、
gRPC / JSON の `VectorParams.rerank_factor` のいずれかで rerank
factor を渡します。

`rerank_storage` が無効なフィールドでは `rerank_factor` を指定しても
silent に Stage 1 int8 ランキングへフォールバックします — Stage 1
セグメントから f32 情報を復元することはできません。

#### LRS1 rerank sidecar

sidecar は `rerank_storage` が有効なときに LVS1 セグメントの隣に
書かれる別ファイルです:

```text
offset  size  field
------  ----  -------------------------------------------
     0     4  magic         ASCII "LRS1"
     4     2  version       u16 LE  (current = 1)
     6     2  storage_kind  u16 LE  (1 = F32; 0 reserved; 2.. future)
     8     8  reserved      zero-padded
    16     4  dim           u32 LE
    20     4  vector_count  u32 LE
    24     -  payload       vector_count * dim * bytes_per_element
   end     8  footer        magic "LRC1" u32 LE + CRC-32 u32 LE
                             （header + payload が対象）
```

ベクトルは LVS1 セグメントと同じ `(doc_id, field_name)` 順で書かれる
ので、(sidecar position) → (LVS1 position) のマッピングは恒等関数に
なります。reader（HNSW、Flat、IVF）は、どちらの loading mode でも、
セグメントを開くときに sidecar を `RerankStoragePool` にロードします。
行をどこに置くかは loading mode で決まります（Issue #1853）。

- `Eager` では sidecar をメモリに写すので、`rerank_storage` を有効に
  すると、セグメントごとに `vector_count * dim * 4` バイトのメモリを
  使います。
- `Lazy`（mmap を使う `FileStorage`）では、ベクトルの行と同じく、
  sidecar の行もマップしたファイルからその場で読みます。セグメントが
  ヒープに持つのは引きの表だけで、どの行をメモリに残すかはページ
  キャッシュが決めます。ファイル全体を 1 つのスライスとして出せない
  storage の入力では、写す形に戻ります。`engine.warmup()` は、マップした
  sidecar のページを、セグメントの行より先に読み込みます（Issue #663。
  [ウォームアップ](../../laurus/engine.md#ウォームアップ) を参照）。

reader は生きている間 sidecar のファイルをマップしたまま持つので、
merge や purge がファイルを消した後も読み続けられます。

sidecar はスキーマの HNSW オプションの `rerank_storage` でフィールド
ごとに有効化され、その設定はすべての書き込み経路で尊重されます。直接
の commit、アクティブな書き込みセグメント、セグメントの merge いずれも
生成したセグメントに対して sidecar を再出力します。マージ後セグメント
の sidecar は **ソースセグメントの原 f32 サイドカー** から再構築されます
（int8 復元値ではなく）。これによりマージはマージごとに量子化誤差を 1 段
ずつ蓄積させず、rerank ベクトルを無損失に保ちます。

新しい sidecar は末尾に header + payload を対象とする 8 バイトの
CRC-32 footer を持ち、sidecar を読むすべての経路（searcher のロードと
writer の再ロード。`Lazy` ではセグメントを開くときにマップしたバイト列
の上で）で検証されます。これにより、ディスク上の静かな破損
が rerank スコアを歪める代わりに拒否されます。header からコンテンツ長
が一意に決まるため、footer は payload の後ろに残っているバイト数で
検出されます — footer 導入前に書かれた sidecar は末尾バイトがゼロ
なのでそのままロードでき、検証はスキップされます。

#### recall と速度の trade-off

`rerank_factor` は per-query rerank コスト（`top_k * rerank_factor`
回の exact distance 計算 — dim 128 で数 µs）と引き換えに Recall@10 の
向上を得る lever です。実際の効果はコーパスとグラフ検索 budget
（`ef_search`）に依存します:

- 実際の clustered な embedding（text-embedding-3、BERT など）は
  低い `ef_search` で `Recall@10 ≥ 0.99` に到達し、rerank は微小な
  latency 増で順位を磨きます。
- 合成 random unit-norm（HNSW 復元の最悪ケース）では int8 グラフが
  真の top-10 候補を十分に visit するために高い `ef_search` が必要で、
  rerank は visit 済み候補を並び替えられても visit していないものは
  取り戻せません。

recall acceptance は rerank kernel と HNSW フルパイプラインを独立に
落とせるよう、CI gate を 2 段に分けています:

- `stage2_brute_force_rerank_recall_at_10_meets_kernel_gate` は
  `Recall@10 ≥ 0.99` を assert します。HNSW グラフを完全にバイパス
  し（brute-force int8 で corpus 全体を採点 → `top_k * rerank_factor`
  に絞る → f32 で再スコア）miss すれば rerank kernel の regression
  と切り分けられます。
- `hnsw_quantized_recall_at_10_with_rerank_meets_stage2_recall_gate`
  は `Recall@10 ≥ 0.98` を assert します。HNSW build の
  non-determinism（f32 HNSW baseline でも同様に出るノイズ）を
  含むため、合成 adversarial 分布での run-to-run 観測幅に合わせて
  しきい値を緩めています。実 embedding の clustered 分布や
  強めの HNSW config（m=32, ef_construction=500）はこのパス
  でも ≥ 0.99 に到達します（下の diagnostic sweep を参照）。

companion の `stage2_recall_sweep_diagnostic`（`LAURUS_STAGE2_SWEEP=1`
で opt-in）は `(ef_search, rerank_factor)` を 3 種の corpus / query
分布 × 2 種の HNSW config で sweep するので、production deployment
は実際の embedding 分布で budget を calibrate できます。

#### 実データ検証（Issue #498）

3 つめの opt-in CI gate として、 Stage 2 を実 ANN benchmark dataset
（TEXMEX の SIFT1M）で検証します。 synthetic data の gate だけが
signal にならないようにするためのものです。

- `hnsw_quantized_recall_at_10_with_rerank_on_sift_meets_stage2_real_data_recall_gate`
  は SIFT1M の 50 000 ベクトルサブサンプル上で
  `(m=16, ef_construction=200, ef_search=200, rerank_factor=5)` の
  Recall@10 ≥ 0.99 を assert します。
- companion bench `bench_hnsw_graph_search_rerank_real_data`
  （`laurus/benches/vector_search_bench.rs`）は同じ fixture で
  end-to-end Stage 2 latency を測定します。 同梱の
  `laurus/examples/sift_rerank_probe.rs` は
  `(ef_search × rerank_factor × HNSW config)` を sweep して
  `(Recall, latency)` を per-cell で報告するので、運用側は自分の
  データに合った operating point を選べます。

両者は `LAURUS_REAL_BENCHMARK=1` と `.cache/sift/sift/` 配下の
SIFT1M `.fvecs` ファイルの存在で gate されます。 デフォルトの CI
runs は変化しません。 ローカルで有効化するには:

```sh
./scripts/fetch-sift.sh --large   # ~478MB
LAURUS_REAL_BENCHMARK=1 cargo test --release \
    --test vector_recall_test \
    hnsw_quantized_recall_at_10_with_rerank_on_sift_meets_stage2_real_data_recall_gate \
    -- --nocapture
LAURUS_REAL_BENCHMARK=1 cargo bench --bench vector_search_bench \
    -- "HNSW Graph Search Rerank Real"
```

Issue #481 の原文は "≥ 3× speedup vs the pre-Stage-1 f32 baseline"
を要求していましたが、 SIFT1M-50k での cross-branch Criterion 計測
（30 サンプル中央値、同じ `(m, ef_construction, ef_search)`）では
pre-Stage-1 f32 HNSW path が 625 µs/query、 Stage 2 int8 + rerank
path が 323 µs/query となり、 speedup は **1.94×** でした。 この
実測結果を受けて Issue #498 では real-data gate を **≥ 1.5×** に
下げています（recall 側は元の 0.99 を維持）。 3× との gap は、
rerank が int8 graph traversal で visit 済みの候補を re-rank する
だけで、 `ef_search` を下げると candidate set 自体が狭くなり rerank
で回収できないことに起因します。 follow-up としては graph search
budget を `ef_search` から独立に広げる（Lucene 99 pattern）案が
あります。

### Product Quantization + rerank（Issue #481 Stage 3）

Stage 3 は HNSW index 向けに opt-in の **Product Quantization** path を
追加します。 各 segment は per-field の codebook（`M` 個の sub-vector
× `K = 256` centroid）を k-means++ + Lloyd 反復で学習し、 各ベクトル
を `M` バイトで保存します（sub-vector あたり 1 centroid index）。
検索ホットループでは int8 SIMD kernel を **asymmetric distance
computation**（ADC）に置き換えます: query 1 回ごとに query
sub-vector と codebook entry の squared distance を `M × K`
look-up table に展開し、候補ごとに `Σ_m lut[m][codes[m]]` で
スコアリング（1 候補あたり `M` lookups + `M − 1` add）。

PQ は per-field `HnswOption.quantizer` で有効化:

```rust
use laurus::vector::HnswOption;
use laurus::vector::core::quantization::QuantizationMethod;
use laurus::vector::core::rerank::RerankStorageKind;

let opt = HnswOption {
    dimension: 128,
    quantizer: QuantizationMethod::ProductQuantization { subvector_count: 32 },
    // SIFT1M の PQ-only Recall@10 は 0.78-0.92 で頭打ちのため、
    // production では LRS1 rerank sidecar との組み合わせを推奨
    // （Stage 2 と同じ仕組み、 candidate 生成側のみ int8 から PQ
    // に置き換わる）。
    rerank_storage: Some(RerankStorageKind::F32),
    ..Default::default()
};
```

**最小学習サイズ**: PQ はサブ量子化器ごとに `K = 256` 個の k-means
セントロイドを学習するため、256 ベクトル未満のセグメントでは意味のある
codebook を学習できません。そのようなセグメントは **Scalar8Bit** で
書き出されます（`LVS1` ヘッダは自己記述型のため、reader は保存された
種別で透過的にディスパッチします）。セグメントが成長するか、より大きな
セグメントへマージされれば、次の書き込みで設定どおり PQ が学習されます。
`subvector_count` の検証は、0 の場合も含め、セグメントサイズに
かかわらず常に適用されます。なお、
[共有 codebook](#共有-pq-codebookissue-631) を設定した場合はこの
フォールバックも最小サイズも適用されません — セグメントごとの学習が
発生しないため、小さな per-commit セグメントもそのまま PQ を維持します。

**学習の標本**: 65,536 件を超えるセグメントでは、codebook の学習に、
セグメント全体から偏りなく選んだ 65,536 件の標本を使います
（Issue #2076）。このため、学習の時間とメモリは、セグメントがそれより
大きくなっても増えません。[共有 codebook](#共有-pq-codebookissue-631) の
学習には、渡されたベクトルをすべて使います。

`subvector_count` は 1 以上で `dimension` を割り切る値を選択。
フィールドの定義（インデックスの作成、`add_field`、`update_field`）
はそれ以外の値を拒否します（Issue #1491）。 `dim = 128`
での候補: `M ∈ {8, 16, 32}`（sub_dim 16 / 8 / 4）。 `M` を大きく
すると compression は下がるが recall は上がります。 Issue #481
Stage 3 は 8 bit（K = 256）のみを ship、 on-disk format は
将来の 4 bit（K = 16）variant 用に枠を予約しています。

#### 共有 PQ codebook（Issue #631）

デフォルトでは segment の書き込みごとに codebook をゼロから学習
します — segment-per-commit レイアウト（#634/#889）では、この数秒
オーダーの k-means コストが **commit と merge のたびに**繰り返され
ます。 FAISS / Lucene99 の前例に倣い、 codebook を代表サンプルで
**一度だけ**学習して以後のすべての segment 書き込みで再利用でき、
encode はテーブル参照だけになります（2,048〜8,192 ベクトルで
インライン学習比 約 91-92% 高速の実測値）。

有効化はフィールドに codebook ファイル名を設定して学習するだけです:

```toml
[fields.embedding.Hnsw]
dimension = 128
pq_codebook_path = "embedding.pqcb"

[fields.embedding.Hnsw.quantizer.ProductQuantization]
subvector_count = 32
```

```shell
laurus train pq-codebook --field embedding --input vectors.jsonl --update-schema
```

（`--input` の代わりに `--from-index` でインデックスにコミット済みの
ベクトルを直接サンプリングすることも、`laurus create index
--train-pq-codebook <jsonl>` で学習をインデックス作成に畳み込んで
train-before-first-commit の順序ハザードを完全に解消することもできます
— いずれも Issue #920）、または
プログラムから
[`Engine::train_pq_codebook`](https://docs.rs/laurus/latest/laurus/struct.Engine.html)
（`engine.train_pq_codebook("embedding", &vectors, None)`。from-index
フローには `engine.sample_committed_vectors("embedding", Some(n))` を
組み合わせます）を使います。学習は同期・CPU-bound で、代表的な
ベクトル数千件で十分です（全コーパスは不要）。

セマンティクス:

- **segment format は不変。** 共有 codebook も従来どおり各 segment
  header にインライン埋め込みされるため、共有 codebook の segment と
  インライン学習の segment はマイグレーション無しで共存でき、生成
  される code は同一サンプルでインライン学習した場合と
  **byte-identical** です。
- `pq_codebook_path` は、**ベクトルの storage のルートからの相対パス**
  です。学習もそこにファイルを書きます（CLI とサーバーでは、index の
  ディレクトリの `store/vector/`）。フィールドのディレクトリ
  （`store/vector/<field>/`）は探しません。そこにある同じ名前のファイル
  （フィールド `a` のディレクトリにある、フィールド `a/b` の codebook など）
  は、そのフィールド自身の codebook が無いときも使いません（Issue #1738）。
- codebook ファイルは、**フィールドの index を開くときに一度だけ**解決
  されます。エンジンを開くとき、`add_field` でフィールドを足すとき、
  `update_field` でフィールドを作り直すとき（`Reindex` と `Destructive` の
  変更。Issue #1735）です。作り直すときは、その間に再学習したファイルを
  読みます。それ以外では、エンジンを開いたまま再学習しても mid-session で
  hot-swap されません（意図的な仕様 — 1 セッションの commit 間で codebook が
  変わってはならないため）。`default_ef_search` などの `MetadataOnly` の変更
  でも、使っている codebook のままです。新しいファイルは、再オープンか
  フィールドの作り直しで反映されます。
- **失敗ポリシー — 無言のフォールバック無し。** `pq_codebook_path` が
  設定済みで未学習の場合、 open は lenient（学習前にスキーマを作成
  できる）ですが、 encode が必要な commit は実行すべき学習コマンドを
  示すエラーで失敗します。ファイルは存在するが破損している場合は open 時に
  エラーです。フィールドの index を開く `add_field`・`update_field` も、何も
  変える前にエラーになります。ジオメトリ（次元・`subvector_count`）が違う
  ファイルでは、両方の値を明示するエラーで commit が失敗し、作り直しは公開の
  前に失敗します。 laurus が per-segment 学習へ無言で
  フォールバックすることはありません — 数秒オーダーの学習コストへの
  見えない回帰は本機能の意義を損なうためです。
- Cosine メトリックのフィールドでは、 writer がインデックス時に行う
  L2 正規化と同じ正規化を学習サンプルにも適用し、 codebook の基底を
  常に一致させます（#794 の罠への対処）。
- **FastScan フィールドにも対応**（Issue #920、`pq-fastscan` feature）:
  `ProductQuantizationFastScan` フィールドは同じコマンド・同じファイル
  フォーマットで k=16 の共有 codebook を学習・エンコードします —
  `.pqcb` header は `k` をそのまま保存するため 2 つの variant は
  保存された値で区別され、k 不一致の codebook（例: k=256 のファイルを
  FastScan フィールドに設定）は両方の値を明示するエラーで commit が
  失敗します。

#### on-disk format

PQ segment は Scalar8Bit と同じ `LVS1` header を使用（`quant_kind =
2`）し、 codebook は per-segment metadata block 内に格納:

```text
[ Fixed header           16 bytes ]
[ PQ params               8 bytes ]    m / k / sub_dim / padding (u16 × 4)
[ Codebook                m × k × sub_dim × 4 bytes ]
[ Per-vector codes        num_vectors × m bytes ]
```

`dim = 128, M = 32, K = 256` の場合 codebook = `32 × 256 × 4 × 4 =
131 072 bytes`（128 KB）+ ベクトル 1 件あたり 32 byte。

#### Recall と speed gate（Issue #481 Stage 3）

- **Kernel レベルテスト** — synthetic 5 000 ベクトル / dim 128 / 100
  query、 `(m=16, ef_construction=200, ef_search=200,
  rerank_factor=10, M=32)`:
  `hnsw_pq_rerank_recall_at_10_meets_stage3_recall_gate` が
  Recall@10 ≥ 0.95 を assert。 実測 0.9660。
- **実データテスト** — SIFT1M-50k subsample（opt-in:
  `LAURUS_REAL_BENCHMARK=1`、同設定）:
  `hnsw_pq_rerank_recall_at_10_on_sift_meets_stage3_real_data_recall_gate`
  が Recall@10 ≥ 0.95 を assert。 実測 0.9965。
- **実データ speed bench** —
  `bench_hnsw_graph_search_pq_rerank_real_data`（opt-in、Criterion）。
  同 SIFT1M-50k 設定での cross-branch 計測: pre-Stage-1 f32 HNSW =
  625.21 µs/query（PR #500 計測値）、 Stage 3 PQ + rerank =
  **299.54 µs/query** = **2.09× speedup**。

Issue #481 の原文は Recall ≥ 0.95 で ≥ 5× speedup を要求していました
が、 本 PR の実測で SIFT1M ではその target が到達不可能と判明。
Stage 2（#500）と Stage 3 は両方とも 1.9-2.1× の band で着地しており、
candidate set を recall が回収可能な幅まで広げると rerank がホット
パスを支配することが原因です。 これを受けて gate は ≥ 1.5× に
下げられています。 follow-up としては Lucene 99 pattern（graph
search の独立 budget）や 4 bit PQ variant でこの gap を埋める方向が
考えられます。

#### PQ → SQ → f32 の3段 rerank（Issue #673）

Stage 3 の rerank は PQ ADC の候補集合を `top_k * rerank_factor` まで
広げ、その先頭部分だけを exact な f32 サイドカーに対して rescore
します — グラフ探索がその予算を超えて見つけた候補は捨てられます。
以前は PQ フィールドで `ef_search` をこの予算より広く設定しても、
予算を超えた分には何の効果もありませんでした。#673 以降は、その
`ef_search` サイズの候補集合**全体**を、狭い exact-stage 予算で
切り出す前に安価な int8 kernel で再ランキングする **int8（SQ）段**
が追加で有効化されます — グラフがすでに計算済みのサープラス分が、
到着時点の PQ ADC 順序よりもずっと良い代理指標（int8）で競争する
機会を得られるようになり、単純に捨てられることがなくなります。

この int8 ビューは exact 段が読む **同じ LRS1 f32 サイドカーから
導出**されます（初回利用時に一度だけ遅延学習し、セグメントの生存期間
中キャッシュされます）— 新たなディスク上サイドカーも、新しい
フィールド設定も、新しいクエリパラメータも不要です。このビューは、
`Lazy` で sidecar 自体をマップしているときも、ヒープに 1 ベクトル
あたり「`dim` バイトを 32 の倍数に切り上げた値 + 8」バイトを持ちます。3段チェーンは
以下すべてを満たすときにクエリごと自動的に有効化されます:

- フィールドが PQ 量子化されている（`ProductQuantization` または
  `ProductQuantizationFastScan`）
- rerank サイドカー（`rerank_storage: Some(F32)`）がロード済み
- クエリに `rerank_factor` が指定されている
- `effective_ef_search > top_k * rerank_factor` — つまりグラフ探索が
  実際に exact 段単体が消費する量より多くの候補を計算している場合。
  `ef_search` をエンジンの既定のままにしている場合（既定の
  `ef_construction`（`200`）では `400`。
  [`default_ef_search`](../schema_and_fields.md#default_ef_search-検索時の-recall-調整パラメータ)
  を参照）、`10 * 10` のように `top_k * rerank_factor` が `400` 未満なら
  この条件を満たします。満たさない場合（たとえばクエリが
  `top_k * rerank_factor` 以下の `ef_search` を指定した場合）、SQ 段は
  何も絞り込まないため skip され、クエリはこれまでと同一の2段
  （PQ → f32）経路をたどります。

`score_basis` の契約（Issue #927）はどちらの場合でも影響を受けません
— パイプラインは常に exact な f32 段で終わるため、SQ 段が事前に
走ったかどうかに関わらず、マルチセグメント fan-out はそのスコアを
引き続き exact でセグメント間比較可能な basis として扱います。

### Float16（Issue #623）

`Float16` は各値を IEEE 754 の半精度浮動小数点数として保存します。
1 次元あたり 2 バイトで、f32 の半分、`Scalar8Bit` の 2 倍です。
HNSW・Flat・IVF のフィールドで使え（HNSW 専用の Product Quantization とは異なります）、5 つの距離メトリクスすべてに対応します。

```rust
use laurus::vector::FlatOption;
use laurus::vector::core::quantization::QuantizationMethod;

let opt = FlatOption {
    dimension: 384,
    quantizer: QuantizationMethod::Float16,
    ..Default::default()
};
```

スキーマの TOML ファイルでは `quantizer = "Float16"` と書きます（[スキーマ形式 → 量子化](../../laurus-cli/schema_format.md#float16) を参照）。

#### エンコード

- 各値は、最も近い半精度の値に丸められます。
  ±65504（半精度で表せる最大の有限値）を超える値は、無限大にならず ±65504 に飽和します。
  これは [MultiVector ストレージ](#multivector-ストレージ) の `F16` と同じ変換です。
- 学習するものはなく、セグメントごとのパラメータもありません。
  セグメントは `quant_kind = 4` の `LVS1` ヘッダーを使い、メタデータブロックを持ちません。
  各レコードは `dim × 2` バイトです。
- merge は行をデコードしてから、エンコードし直します。
  すでに半精度になっている値をエンコードし直しても値は変わらないため、merge でベクトルが劣化することはありません。
  テストではセグメントを 10 回書き直しても、どの成分も変化しませんでした。
  書き込みのたびに行を正規化し直す Cosine フィールドでも同じです。

#### 検索

- クエリは f32 のままです。
  距離カーネルは保存された値を読みながら f32 に広げるため、ルーティングされた検索経路で行をバッファにデコードすることはありません。
  カーネルはターゲットごとに選ばれます。
  aarch64 では NEON、x86_64 では F16C + AVX2 + FMA（実行時に検出）、それ以外（wasm32 を含む）ではポータブルなカーネルを使います。
  カーネルごとに加算の順序が違うため、結果は f32 の丸め誤差の範囲で一致しますが、ビット単位では一致しません。
- 行の置き場所はロードモードで決まります。
  デフォルトの mmap ベースの `FileStorage`（`Lazy`）では、行はマップしたセグメントファイルからその場で読まれます。
  ヒープにはコピーされず、よく使う部分は OS のページキャッシュに残ります。
  `Eager` ロード（`MemoryStorage`、または `LAURUS_NO_MMAP=1` を指定した `FileStorage`）では、セグメントのロード時に行をメモリにコピーします。
  Windows では、merge が削除したマップ中のセグメントファイルは、その reader が破棄されるまでディスクに残ります。
  残ったファイルは次回のオープン時に削除されます。
- 次の 2 つの経路は、行をその場で採点せず、候補ごとに `get_vector` でデコードするため遅くなります。
  複数のフィールドを持つセグメントに対するフィールド名なしの Flat 検索と、HNSW の線形スキャンへのフォールバックです。
  フィールド名を指定した検索と、単一のフィールドしか持たないセグメントへの検索は、その場で採点するカーネルを使います。
- f32 の [rerank sidecar](#two-stage-rerankissue-481-stage-2)（`rerank_storage`）も併用できますが、効果は小さいです。
  下の計測では、Float16 だけで f32 の上位 10 件を再現しています。

#### 既存フィールドを Float16 に変更する

`quantizer` の変更は [Reindex 変更](../schema_and_fields.md#フィールドの変更) です。
`Engine::update_field` を `reindex: true` で呼ぶと、フィールドのセグメントを、保存されている値から Float16 で再構築します。
f32 sidecar を持たない `Scalar8Bit` フィールドは int8 のコードしか保存していないため、再構築の結果は元の精度ではなく、int8 から復元した値の Float16 コピーになります。
完全な精度を得るには、変更の前にフィールドが f32 sidecar（`rerank_storage = "F32"`）を持っているか、文書を取り込み直す必要があります。

> **互換性:** Float16 に対応する前の laurus は、Float16 のセグメントを含むインデックスを開けません。
> `unknown vector segment quant_kind = 4`、またはスキーマを解析するときの unknown variant エラーで失敗します。
> `QUANTIZATION_METHOD_FLOAT16` を知らない古いサーバーは、エラーにせず、そのフィールドを `Scalar8Bit` として保存します。
> 古いサーバーを相手にするときは、返ってきたスキーマを確かめてください。
> Float16 を知るサーバーは、知らない量子化方式を `INVALID_ARGUMENT`（HTTP では 400）で拒否します（Issue #1459）。

#### 計測結果

エンジンを通した品質と容量です。
BEIR SciFact（5,183 文書、300 クエリ）と NFCorpus（3,633 文書、323 クエリ）を `all-MiniLM-L6-v2`（384 次元）で埋め込み、Cosine で 500 文書ごとに commit して、`laurus/examples/beir_dense_probe.rs` で計測しました。
「f32 に対する Recall@10」は、f32 の厳密な検索の上位 10 件との一致率です。
f32 の厳密な検索の nDCG@10 は 0.6451（SciFact）と 0.3159（NFCorpus）です。

| フィールド | nDCG@10 SciFact / NFCorpus | f32 に対する Recall@10 | 1 ベクトルあたりのバイト数（Flat） |
| :--- | :--- | :--- | :--- |
| `Scalar8Bit`（Flat と HNSW） | 0.6460 / 0.3165 | 0.9933 / 0.9935 | 402 |
| `Scalar8Bit` + f32 sidecar、`rerank_factor = 4`（Flat） | 0.6451 / 0.3159 | 1.0000 / 1.0000 | 402 + 1,536 |
| `Float16`（Flat と HNSW） | 0.6451 / 0.3159 | 1.0000 / 1.0000 | 778 |

`Scalar8Bit` の nDCG@10 の f32 との差は、95% 信頼区間が 0 を含みます。
`MemoryStorage`（`Eager`）でも mmap の `FileStorage`（`Lazy`）でも結果は同じです。

検索のコストです。
Apple Silicon 上での 1 クエリあたりの命令数で、SciFact、1 セグメント、上位 10 件、rayon 1 スレッド、5 回の中央値です。
IVF は 64 個のリストのうち 8 個を探索します。

| インデックス | `Scalar8Bit` `Eager` | `Scalar8Bit` `Lazy` | `Float16` `Eager` | `Float16` `Lazy` |
| :--- | :--- | :--- | :--- | :--- |
| Flat | 5.14 M | 5.21 M | 6.69 M | 6.76 M |
| IVF | 0.83 M | 0.89 M | 1.05 M | 1.11 M |
| HNSW | 0.47 M | 0.49 M | 0.73 M | 0.75 M |

どちらのロードモードも、同じ行に同じカーネルを使います。
行をその場で読む場合は、ヒープから読む場合より命令数が 1〜7% 多くなります。
IVF の行はリストごとに別の run になるため、差がいちばん大きくなります。
`Scalar8Bit` は `Float16` より 1 クエリあたりの命令数が 19%（IVF）〜35%（HNSW）少なくなります。
Issue #1463 より前は、既定の mmap のストレージでは `Scalar8Bit` が候補ごとに新しいバッファへデコードしており、命令数は `Eager` の 3〜6 倍でした。
x86 の F16C カーネルは計測していません。

### MultiVector ストレージ

上記の量子化方式は、[量子化](#量子化quantization)の表でそれぞれに示した
ANN インデックスタイプに適用されます。[`MultiVector` フィールド](../schema_and_fields.md#multivector-フィールド)
は ANN 索引を持たないため `quantizer` は適用されません。代わりに独自の
`storage` オプション（Issue #1346）で、トークンベクトルのディスク上で
の要素形式を選びます。

| 種類 | Rust Enum バリアント | バイト数/要素 | 誤差 | 1 文書あたりのサイズ（300 × 128 トークン） |
| :--- | :--- | :--- | :--- | :--- |
| **F32** *(デフォルト)* | `MultiVectorStorage::F32` | 4 | 厳密 | 約 150 KB |
| **F16** | `MultiVectorStorage::F16` | 2 | 要素あたり約 2⁻¹¹ の相対誤差 | 約 75 KB |
| **Int8** | `MultiVectorStorage::Int8` | 約 1（1 行あたり `dimension + 2` バイト） | ベクトルごとのスケール `max(abs(vector)) / 127` で上界が決まる | 約 38 KB |
| **Binary** | `MultiVectorStorage::Binary` | 1/8（1 行あたり `ceil(dimension / 8)` バイト） | 非可逆。フィールドで学習した中心に対して要素ごとに 1 bit（[Binary](#binary) を参照）。`Cosine` が必要 | 約 4.7 KB |

```rust
use laurus::{MultiVectorOption, MultiVectorStorage};

let opt = MultiVectorOption::new(128).storage(MultiVectorStorage::Int8);
```

`quantizer` の per-segment グローバルスケールとは異なり、`Int8` のスケー
ルは**ベクトルごと**です: `scale = max(abs(vector)) / 127` を各トークン
ベクトルごとに個別に計算し、corpus や segment にまたがる学習済み状態は
持ちません。これにより segment のマージ時に行を再量子化せずバイト単位
でコピーできます。

ANN インデックスタイプと同じく、フィールドの writer は、トークンベクトルで
バッファが満杯になると、コミットの前にもセグメントとして書き出します。
満杯とみなすのは、見積もりで 256 MiB か 1,638 文書の早いほうです
（[#630](https://github.com/mosuka/laurus/issues/630)）。マージは 10 個の
セグメントを最大 16,384 文書の 1 つにまとめるので、その 10 分の 1 が
1,638 文書です。バッファは `storage` によらずベクトルを f32 で持つので、
300 × 128 トークンの文書なら、先に約 1,550 件で 256 MiB に達します。
グラフの構築がないので、満杯だと見つけた `put`/`add` が待つのは、ほぼ
ファイルに書く時間だけです（NVMe SSD を積んだ AMD Ryzen AI Max+ 395 で、
256 MiB あたり 0.2〜0.4 秒）。書き出したセグメントが検索に出る
時点、登録、クラッシュ後の復旧は、
[segment-per-commit レイアウト](#segment-per-commit-レイアウト3タイプ共通のデフォルト)の
**満杯のバッファ**と同じです。マルチベクトルフィールドのマージは、行を
ファイルからファイルへ写し、すべてをメモリに読むことはありません。そのため、
`optimize()` などの全体のマージは、大きさによらず 1 つのセグメントに書きます。

既存フィールドの `storage` を変更するのは **Reindex** 扱いの変更です。
`Engine::update_field` を `reindex: true` で呼び出すと、フィールドの
既存セグメントを新しいディスク上の形式で再構築します。保存されている値を
展開して作り直すので、非可逆な形式で失われた精度は戻りません。`storage`
キーを持たないスキーマ（このオプションが存在する前に書かれたもの）は
デフォルトの `F32` として扱われ、マイグレーションは不要です。

#### Binary

`Binary` は要素あたり 1 bit で保存します。96 次元ならトークンベクトル
1 つが 12 バイトで、`F32` の 1/32 です。late interaction モデルの
トークンベクトルは強く偏っていて（共通の方向を向いている）、各要素の
符号をそのまま取ると、どのトークンでもほぼ同じになります。そこで
`Binary` は、中心からのずれの符号を保存し、行を次のように展開します。

```text
x_i     = w_i * (bit_i ? +1 : -1)
decoded = c + x - ((x · c) / (c · c)) * c
```

`c` はトークンベクトルの平均、`w_i` は `|v_i - c_i|` の平均で、どちらも
f16 で保存します。展開したずれからは `c` 方向の成分を除きます。除かない
と、bit 列が持つ見かけの `c` 方向の成分が、MaxSim の中で query と無関係
な偏りとして働き、順位の品質が崩れます。query は 2 値化しません。保存
した bit 列を展開せずに、float の query ベクトルに対して直接採点します
（[コスト](../search/vector_search.md#コスト)を参照）。

- **フィールドは `c` と `w` を一度だけ学習します。** 学習するのは、
  トークンベクトルが 2,048 個以上あるセグメントを、書き出しか merge で
  最初に作るときです（文書全体から取った最大 16,384 個の標本を使います）。
  以後のセグメントはすべてこの値で符号化し、各 `Binary` セグメントは自分の写し（次元
  あたり 4 バイト）を持ちます。そのため、どのセグメントも単独で展開でき、
  merge は行をそのままコピーします。学習し直さないので、その後のコーパス
  の変化には追従しません。
- **それまでは、フィールドはセグメントを `F16` で書きます。** トークン
  ベクトルが 2,048 個以上集まった merge が学習して変換します。既存の
  フィールドを `update_field` で `Binary` に変える場合は、保存されている
  ベクトルから学習します。どの merge にも含まれない `F16` セグメントは、
  容量が大きいだけで、検索には影響しません。
- **`Binary` には `DistanceMetric::Cosine` が必要です。** 各トークン
  ベクトルの向きだけを保ち、大きさは保たないためです。`Cosine` では展開
  したベクトルのノルムが 1 以下（f16 の丸めの範囲で）なので、スコアは
  query ベクトルの数以下に収まります。
- **明らかに非可逆です**（[実測の品質](#実測の品質) を参照）。`storage`
  を `Binary` から別の形式に変えても、失われた精度は戻りません。

#### Token pooling

`pool_factor`（Issue #1346）は、文書ごとに保存するトークンベクトルの数を
減らして、フィールドを小さくします。インデックス時に、先頭以外のトークン
ベクトル（`r` 本）を `max(r / pool_factor, 1)` 個のクラスタにまとめ、各
クラスタを平均で置き換えます。保存する大きさと、保存したベクトルの数に
比例する MaxSim の計算量が、どちらも約 1/factor になります。どの `storage`
の形式とも組み合わせられます。

```rust
use laurus::{MultiVectorOption, MultiVectorStorage};

let opt = MultiVectorOption::new(128)
    .storage(MultiVectorStorage::Int8)
    .pool_factor(2);
```

- **方式**: Clavié らの階層的な pooling（arXiv 2409.14683）を、Sentence
  Transformers や PyLate と同じ形で実装しています。先頭のトークンベクトル
  （ColBERT モデルの `[CLS]`）はそのまま残し、ほかを cosine 距離による
  Ward の凝集型クラスタリングでまとめます。クラスタリングは SciPy と同じ
  結果になり、テストで SciPy の出力と突き合わせています。`Cosine` の
  フィールドでは、クラスタの平均を正規化し直します。これらの実装が使う
  正規化しない平均より、BEIR で良い順位になりました。
- **どの書き込みも一度だけ pooling します。** pooling は文書を埋め込んだ
  後、フィールドの writer を取る前に行うので、新しい文書、WAL からの復旧、
  フィールドの embedder が埋め込んだテキストのどれも pooling され、query は
  されません。保存した各文書には pooling に使った factor を記録するので、
  merge で再び pooling されることはありません。
- **既存のフィールドで pooling を有効にするのは Reindex です。** 保存
  されているベクトルはまだ元のままなので、`Engine::update_field` を
  `reindex: true` で呼ぶと、取り込み時と同じ結果に pooling されます（`F32`
  の場合。ほかの形式では展開した値を pooling し、`Binary` のフィールドは
  学習済みの params をそのまま使います）。merge は保存済みの文書を並列に
  pooling します（WebAssembly では 1 件ずつ）。終わるまで取り込みは待たされ
  ます。
- **使用中の factor を変える、または無効にするのは Destructive です。**
  pooling した後は元のトークンベクトルが残らない（MultiVector の値は文書
  ストアに保存されない）ので、フィールドのデータは捨てられ、文書を入れ直す
  必要があります。生きている文書がこのフィールドのトークンベクトルを持たない
  ときは、捨てるものが無いので `Reindex` です
  （[#1902](https://github.com/mosuka/laurus/issues/1902)）。
- **コスト**: `n` 本のトークンベクトルを持つ文書の pooling は、時間と
  メモリが `O(n²)` です。128 次元 300 本で約 3 ms、上限の 8,192 本で約 2 秒と
  290 MB でした（Apple M4、release ビルド）。同時に put された文書は、
  フィールドの writer の外で同時に pooling されます。同時に pooling する文書
  が持つメモリは合わせて 256 MiB まで（上限の長さの文書 1 件分で、その文書
  は単独で pooling されます）で、同時に走る数はコア数までです。Reindex は
  別に 256 MiB までを使うので、`VectorStore::rebuild_field` の実行中に
  `VectorStore` へ直接 put すると、合計で 512 MiB になりえます。
  `Engine::update_field` は、終わるまで put を待たせます。
- `Binary` のフィールドは pooling 後のベクトルから params を学習し、2,048 本
  という閾値も pooling 後の本数で数えます。

#### 実測の品質

[BEIR probe](../../development/benchmarking.md#検索品質の測定probe) で、
2 つの BEIR データセットを測りました。モデルは
`answerdotai/answerai-colbert-small-v1`（トークンベクトルは 96 次元、
1 文書あたり約 236 トークン）で、全ストレージ形式に同じベクトルを取り込んで
います。**全件** はコーパスの全文書を MaxSim で順位付けし、
**BM25 → rescore** は BM25 の上位 100 件を MaxSim で rescore します。各セル
は nDCG@10 と、F32 との対応のある差（95% ブートストラップ信頼区間付き）です。
probe は 500 文書ごとに commit するので、`Binary` のフィールドは最初の commit
で params を学習します。

| 種類 | バイト数/トークン（96 次元） | F32 比のサイズ | SciFact 全件 | SciFact BM25 → rescore | NFCorpus 全件 | NFCorpus BM25 → rescore |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **F32** | 384 | 1 | 0.7456 | 0.7284 | 0.3690 | 0.3458 |
| **F16** | 192 | 1/2 | 0.7446 (−0.0010 [−0.0029, 0.0000]) | 0.7284 (−0.0001 [−0.0002, 0.0000]) | 0.3689 (−0.0001 [−0.0008, +0.0006]) | 0.3457 (−0.0001 [−0.0009, +0.0007]) |
| **Int8** | 98 | 1/3.92 | 0.7457 (+0.0002 [−0.0038, +0.0044]) | 0.7264 (−0.0021 [−0.0052, +0.0000]) | 0.3686 (−0.0004 [−0.0043, +0.0034]) | 0.3460 (+0.0002 [−0.0034, +0.0037]) |
| **Binary** | 12 | 1/32 | 0.7176 (−0.0280 [−0.0481, −0.0087]) | 0.7139 (−0.0145 [−0.0297, +0.0008]) | 0.3192 (−0.0498 [−0.0626, −0.0373]) | 0.3264 (−0.0194 [−0.0279, −0.0116]) |

- F16 と Int8 の 95% 信頼区間はすべて 0 を含みます。つまり、これらの
  データセットでは F16 にも Int8 にも、測定できる nDCG@10 の低下はありま
  せん。点推定が最も大きいのは、SciFact の BM25 → rescore での Int8 の
  −0.0021 です。
- `Binary` は nDCG@10 が 1.5〜5.0 point 下がります。MaxSim だけでコーパス
  全体を順位付けするときより、BM25 が候補を絞った後の BM25 → rescore の方が
  下がり幅は小さくなります。
- 各要素の符号をそのまま取る方式（Vespa の ColBERT の 2 値化が保存するもの。
  これも 1 トークン 12 バイト）は、同じ列で 0.7018 / 0.6978 / 0.3113 /
  0.3202 でした。2 データセットの 623 クエリを合わせると、`Binary` は全件で
  +0.0117 [−0.0014, +0.0254]、BM25 → rescore で +0.0110 [−0.0001, +0.0225]
  上回ります。改善幅は params を学習するトークンによって変わり、先頭の 5、
  20、50、100、500 文書から学習した場合は全件で +0.016〜+0.023 でした。
  符号をそのまま取る方式を下回った標本はありません（Issue #1346）。
- F16 で nDCG@10 が変わったクエリは、SciFact では 300 件中最大 1 件、
  NFCorpus では 323 件中最大 18 件です。Int8 はほとんどのクエリで上位 10 件
  の並びを変えます（SciFact 全件で 300 件中 237 件）が、上がったクエリと
  下がったクエリが打ち消し合います（上がった 6 件、下がった 7 件）。
- F32 の全件の nDCG@10 は、model card の公表値（SciFact 0.7477、NFCorpus
  0.373。測定方法の記載なし）との差が 0.005 以内です。
- SciFact の 122 万トークンベクトルの payload は、F32 で 469 MB、F16 で
  235 MB、Int8 で 120 MB、Binary で 14.7 MB です。セグメントファイルは、
  これに 1 文書あたり 24 バイトと、1 セグメントあたり 80 バイトを加えます。
  `Binary` のセグメントには、さらに次元あたり 4 バイト（ここでは 384
  バイト）の params が加わります。
- NFCorpus の 25 クエリは BM25 で 1 件もヒットしません（`okra` のように
  コーパスに一度も出現しない 1 語のクエリ。デフォルトの analyzer は語幹処理
  をしない）。そのため BM25 → rescore では、どの形式でも 0 点になります。

[Token pooling](#token-pooling) を使った場合を、同じ方法で測りました
（大きさはセグメントファイルの大きさで、pooling しない F32 との比です）。

| 種類 | バイト数/トークン（96 次元） | F32 比のサイズ | SciFact 全件 | SciFact BM25 → rescore | NFCorpus 全件 | NFCorpus BM25 → rescore |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **F32**, `pool_factor` 2 | 384 | 1/2.00 | 0.7434 (−0.0021 [−0.0106, +0.0064]) | 0.7292 (+0.0008 [−0.0069, +0.0090]) | 0.3683 (−0.0007 [−0.0034, +0.0020]) | 0.3456 (−0.0002 [−0.0026, +0.0020]) |
| **F32**, `pool_factor` 3 | 384 | 1/2.99 | 0.7450 (−0.0005 [−0.0095, +0.0084]) | 0.7288 (+0.0004 [−0.0085, +0.0093]) | 0.3650 (−0.0040 [−0.0083, +0.0001]) | 0.3433 (−0.0025 [−0.0066, +0.0013]) |
| **F32**, `pool_factor` 4 | 384 | 1/3.97 | 0.7483 (+0.0028 [−0.0096, +0.0149]) | 0.7292 (+0.0008 [−0.0107, +0.0121]) | 0.3642 (−0.0048 [−0.0109, +0.0008]) | 0.3415 (−0.0043 [−0.0095, +0.0008]) |
| **Int8**, `pool_factor` 2 | 98 | 1/7.81 | 0.7428 (−0.0028 [−0.0097, +0.0042]) | 0.7277 (−0.0008 [−0.0077, +0.0064]) | 0.3662 (−0.0028 [−0.0072, +0.0014]) | 0.3447 (−0.0011 [−0.0051, +0.0028]) |
| **Int8**, `pool_factor` 3 | 98 | 1/11.67 | 0.7458 (+0.0002 [−0.0093, +0.0095]) | 0.7296 (+0.0012 [−0.0076, +0.0100]) | 0.3647 (−0.0043 [−0.0097, +0.0009]) | 0.3431 (−0.0027 [−0.0079, +0.0020]) |
| **Binary**, `pool_factor` 2 | 12 | 1/62.81 | 0.7088 (−0.0368 [−0.0555, −0.0188]) | 0.7038 (−0.0246 [−0.0404, −0.0093]) | 0.3184 (−0.0506 [−0.0640, −0.0383]) | 0.3217 (−0.0241 [−0.0328, −0.0158]) |
| **Binary**, `pool_factor` 3 | 12 | 1/93.23 | 0.7091 (−0.0365 [−0.0564, −0.0176]) | 0.7006 (−0.0278 [−0.0456, −0.0106]) | 0.3113 (−0.0577 [−0.0732, −0.0431]) | 0.3202 (−0.0256 [−0.0365, −0.0155]) |

- pooling した F32 と Int8 の信頼区間は、すべて 0 を含みます。2 データ
  セットの 623 クエリを合わせると、pooling しない F32 との差は、全件で
  factor 2 が −0.0014 [−0.0057, +0.0031]、factor 3 が −0.0023 [−0.0071,
  +0.0026]、factor 4 が −0.0012 [−0.0078, +0.0056]、Int8 の factor 2 が
  −0.0028 [−0.0069, +0.0014] で、BM25 → rescore ではさらに 0 に近くなり
  ます。点推定が先に下がるのは NFCorpus です（factor 3・4 で約 −0.004）。
- pooling と Int8 は掛け合わせられます。factor 2 と Int8 で F32 の 1/7.8
  の大きさになり、測定できる低下はありません。
- `Binary` は pooling でさらに下がります。`Binary` 単独の低下に加えて、
  全件で −0.0047 [−0.0120, +0.0024]、BM25 → rescore で −0.0074
  [−0.0139, −0.0009] です。
- クラスタの平均を正規化し直すことには効果があります。Sentence
  Transformers や PyLate が使う正規化しない平均では、F32 の factor 2・3・4
  が全件で 0.0033・0.0045・0.0098 低くなりました（2 データセットの合算で、
  どれも信頼区間が 0 より上。Issue #1346）。
- rescore の時間は、factor にほぼ比例して短くなりました。SciFact の全件で、
  pooling なしが 1 クエリ 104 ms、factor 2・3・4 が 50・37・27 ms でした
  （負荷の高いマシンでの壁時計なので、傾向だけに意味があります）。

再現するには `make beir-storage-eval BEIR_DATASET=scifact`（または
`nfcorpus`）を実行します。

## セグメントファイル

| インデックスタイプ | ファイル拡張子 | 内容 |
| :--- | :--- | :--- |
| HNSW | `.hnsw` | グラフ構造、ベクトル、メタデータ |
| Flat | `.flat` | 生ベクトルとメタデータ |
| IVF | `.ivf` | クラスタセントロイド、割り当て済みベクトル、メタデータ |

3つのインデックスタイプはすべてデフォルトで **segment-per-commit** レイアウトを
使用します（下記参照）。単一ファイルの monolithic レイアウトは、インデックスを
直接利用する場合に `{Flat,Hnsw,Ivf}IndexConfig { segmented: false, .. }` で
引き続き選択できます。

### segment-per-commit レイアウト（3タイプ共通のデフォルト）

[#634](https://github.com/mosuka/laurus/issues/634)（HNSW）および
[#889](https://github.com/mosuka/laurus/issues/889)（Flat・IVF）以降、各コミットは
**新規追加ベクトルのみ**を不変の `segment_NNNNNN.{hnsw,flat,ivf}` ファイルとして
seal し、原子的・チェックサム付きの `segments.json` manifest に登録します —
コミットあたりのコストは O(インデックス) から O(新規ドキュメント) に下がり、
既存セグメントの全面的な作り直しも発生しません。

- **満杯のバッファ**: フィールドの writer がバッファに持つのは、見積もりで 256 MiB か
  100,000 本の早いほうまでです。最後に 1 回だけコミットする投入でも、書き込みが
  すべてのベクトルをメモリに溜めることはありません
  （[#630](https://github.com/mosuka/laurus/issues/630)）。バッファが満杯だと
  見つけた `put`/`add` は、先にそれをセグメントとして書き出します。このとき、同じ
  本数のコミットと同じく、セグメントのグラフや centroid を構築します。32 スレッドの
  AMD Ryzen AI Max+ 395 では、768 次元の HNSW フィールドのバッファを満たす
  約 82,000 本で約 8 秒、IVF フィールドで 1〜2 秒かかります。その呼び出しと
  後に続く `put`/`add` はその間待ちますが、検索と削除は待ちません。
  書き出したセグメントは、コミットまで検索には出ません。
  コミットは、前回のコミットより後に書き出したセグメントと自分のセグメントを、
  manifest の 1 回の保存でまとめて登録します。その前にクラッシュすると、次に
  開いたときにそれらのファイルを消し、文書は WAL から戻します。大量の文書を
  1 回のコミットで投入すると、マージするだけの数が揃わないかぎり（下の**マージ**を
  参照）、結果は複数のセグメントになります。`optimize()` で、できるだけ少ない数に
  まとめられます（下の**全体のマージ**を参照）。
- **検索**は sealed セグメント群を（新しい世代から順に）fan-out し、
  同一ドキュメントの複製を newest-wins マスキングで重複排除します。
  再インデックスされたドキュメントは常に最新の埋め込みで解決されます。
  マージ待ちの stale 複製が深く積もっている場合も、セグメントごとの
  over-fetch 予算を幾何級数的に拡張し、マスキング後も十分な生存 hit が
  残るまで再取得する適応的 over-fetch により、結果品質は安定します。
- **マージ**: 世代連続・サイズ類似の tiered マージポリシーがインジェストの
  進行に応じてセグメント列を集約します（各ベクトルの生涯書き直し回数は
  O(log N)）。
  IVF のマージはセグメントごとの cluster ID を引き継ごうとしません
  （セグメントをまたいだ意味を持たないため）— 重複排除済みの生存ベクトルを
  平坦化し、union サイズに応じて適応的に再計算した cluster 数で centroid を
  ゼロから再学習します。Flat には f32 rerank サイドカーによるフォールバックが
  ないため、マージのたびに dequantize → scalar quantization パラメータの
  再学習 → requantize が発生し、HNSW/IVF のほぼロスレスな再量子化経路とは
  異なり、マージを重ねるごとにわずかな量子化ドリフトが蓄積します。
  マージは `commit()` の中で、まとめる対象がなくなるまで 1 つずつ走ります。
  まとめるのは、サイズの近い 10 個のセグメントで、合わせて 1,000,000 本までです。
  その本数に満たないセグメントが 100 個を超えると、サイズによらず、隣り合う 10 個の
  うちベクトルの合計が最も少ないものをまとめます。
  マージは、残すベクトルを f32 でセグメントの隣の一時ファイルに書き、それを
  mmap して、グラフや centroid を作り直します
  （[#2076](https://github.com/mosuka/laurus/issues/2076)）。そのため、使う
  ヒープは次元によりません。40,000 本のベクトルで、HNSW のフィールドは約 8 MB
  （大半はグラフ）、Flat と IVF のフィールドは 2 MB です。一時ファイルは値 1 つに
  4 バイトを使い、768 次元のベクトル 1,000,000 本で約 3.1 GB になります。
  ディスクにそれだけの空きがなければ、マージは失敗します。一時ファイルは、マージが
  終わると削除されます。どれだけをメモリに置くかは page cache が決め、収まらない
  ときは、グラフの構築がディスクから読み直すので遅くなります。`Eager` ロード
  （`MemoryStorage`、または `LAURUS_NO_MMAP=1` の `FileStorage`）では、この
  ファイルを作らず、ベクトルをヒープに持ちます。
  その時点でコミットのセグメントと削除は永続化されているので、
  マージが失敗してもコミットは失敗しません（Issue #1500）。失敗は
  フィールド名付きの警告としてログに出し、コミットするものがある次のコミットが再試行します（Issue #1509）。
  マージの最中も検索は止まらず、置き換えられるセグメントかマージ後の
  セグメントのどちらかを読みます。マージは、置き換えたセグメントを一覧に
  載せた検索がそれらを読み込み終えるまで、そのファイルを削除しないため、
  そうした検索を短時間待つことがあります（Issue #1678）。
- **全体のマージ**: `optimize()`、削除したドキュメントのコンパクション
  （[削除とコンパクション](../../laurus/deletions.md)を参照）、フィールドを再構築する
  `update_field` は、すべてのセグメントを書き直します。書き出すのは
  1,000,000 本ずつのセグメントと、残りを入れた最後の 1 つで、manifest の
  1 回の保存でまとめて登録します
  （[#630](https://github.com/mosuka/laurus/issues/630)）。そのため、生きている
  ベクトルがそれより多いフィールドは複数のセグメントのままで、検索はそれらに
  fan-out します。全体のマージは、新しいセグメントを 1 つずつ組み立てます。使うのは、
  同じ本数のマージと同じ一時ファイルとメモリ（上の**マージ**を参照）と、同じ
  ドキュメントの複製を見分けるための、フィールドのドキュメント 1 件あたり
  10〜20 バイトのメモリです。ディスクが一杯になるなどして失敗したときは、
  フィールドは元のセグメントのまま残ります。
- **セグメントごとの学習**: HNSW のグラフと IVF の centroid はいずれも
  セグメントごとに独立して構築されます（IVF はスキーマの `n_clusters` を
  上限としてセグメント自身のサイズに適応した cluster 数を学習します）。
  検索はセグメントごとに fan-out して top-k をマージするため、
  どちらのインデックスタイプもセグメント間の合意は不要です。
- **削除**は論理削除です。インデックスレベルの bitmap（`{name}.delmap`）を
  すべてのセグメントリーダーが参照し、マージ時に物理回収されます。
- **移行**はゼロコピーです。既存の monolithic セグメントファイルは初回
  オープン時にそのまま最初のセグメントとして登録されます — manifest への
  1書き込みのみで、データ移動はありません。
- **耐久性**: セグメントファイルと manifest は temp ファイル + fsync +
  原子的 rename で書かれ、manifest はカバー対象の状態がすべて durable に
  なった後にのみ公開される WAL checkpoint を保持します —
  [永続化](../../laurus/persistence.md)を参照。
- **読み取りのエラー**: 在るのに読めないセグメントのファイルの読み込みは
  失敗し、部品が無いものとしてセグメントを読み込むことはしません。HNSW の
  グラフのブロックを読めないセグメントは、グラフの無いセグメントとして読み
  込みません。グラフが無いと、検索はすべてのベクトルを走査し、検索のフィル
  ターを使わないためです
  （[#1921](https://github.com/mosuka/laurus/issues/1921)）。ファイルがグラ
  フのブロックの手前で終わる場合だけは、グラフの無いセグメントとして読みます。

### コミット跨ぎの writer 保持（monolithic レイアウトのみ）

writer の保持は **monolithic** レイアウト（`segmented: false`）にのみ
適用されます。segmented な writer は常に空のバッファから始まるため、
保持すべき状態がそもそも存在しません。monolithic レイアウトの HNSW では、
ストアは writer を**コミットを跨いで**キャッシュし続けます（Issue #864）。
コミット直後の writer のメモリ内状態は、たった今書き出したファイルと等価で
あるため、コミット後最初の upsert はストレージから `.hnsw` 全体をリロード
（+ 全 dequantize）する代わりに、その場で writer を拡張します —
コミットの多いインジェストでは、このリロードがサイクルあたり O(インデックス
サイズ) のコストでした。ただし、writer の**裏で**インデックスが書き換えられる
場合 — コミット中の auto-compaction 発火、または明示的な `optimize()` —
はキャッシュを破棄します。どちらも fresh writer 経由でファイルを再構築して
deletion bitmap をクリアするため、stale な保持 writer は回収済みベクトルを
書き戻してしまうからです。また、コミットが削除の永続化に失敗した場合と、
auto-compaction が失敗した場合も、writer とディスクの一致が不明になるため
破棄します。一方、writer が変更の書き出しに失敗したコミットでは、writer を
残します。バッファ中の変更がプロセス内の唯一の写しであり、次のコミットが
それを再試行するためです。vector フィールドが複数あるときに writer を残すのは
失敗したフィールドだけで、コミットできたフィールドは、コミットした内容を
読み直す新しい writer に替わります（Issue #1807）。副次効果として、保留変更のない
保持 writer はインデックス書き出し自体をスキップするため、変更なしの
`commit()` は `.hnsw` への書き込みコストがゼロになります。monolithic の
Flat と IVF は従来のコミット時破棄の挙動を維持しており、同じ不変条件の
監査はまだ済んでいません — 現在この経路に到達するには segmented デフォルトを
明示的にオプトアウトする必要があります。

## コード例

```rust
use std::sync::Arc;
use laurus::{Document, Engine, Schema};
use laurus::lexical::TextOption;
use laurus::vector::HnswOption;
use laurus::vector::core::distance::DistanceMetric;
use laurus::storage::memory::MemoryStorage;

#[tokio::main]
async fn main() -> laurus::Result<()> {
    let storage = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_hnsw_field("embedding", HnswOption {
            dimension: 384,
            distance: DistanceMetric::Cosine,
            m: 16,
            ef_construction: 200,
            ..Default::default()
        })
        .build();

    // With an embedder, text in vector fields is automatically embedded
    let engine = Engine::builder(storage, schema)
        .embedder(my_embedder)
        .build()
        .await?;

    // Add text to the vector field — it will be embedded automatically
    engine.add_document("doc-1", Document::builder()
        .add_text("title", "Rust Programming")
        .add_text("embedding", "Rust is a systems programming language.")
        .build()
    ).await?;

    engine.commit().await?;

    Ok(())
}
```

## 次のステップ

- ベクトルインデックスを検索する: [Vector 検索](../search/vector_search.md)
- Lexical 検索と組み合わせる: [ハイブリッド検索](../search/hybrid_search.md)

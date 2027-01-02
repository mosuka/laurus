# スキーマとフィールド

`Schema` はドキュメントの構造を定義します。どのフィールドが存在し、各フィールドがどのようにインデクシングされるかを指定します。Schema は Engine にとって唯一の情報源です。

> CLI で使用される TOML ファイル形式については、[スキーマフォーマットリファレンス](../laurus-cli/schema_format.md)を参照してください。

## Schema

`Schema` は名前付きフィールドのコレクションです。各フィールドは**Lexical フィールド**（キーワード検索用）または **Vector フィールド**（類似度検索用）のいずれかです。

```rust
use laurus::Schema;
use laurus::lexical::TextOption;
use laurus::lexical::core::field::IntegerOption;
use laurus::vector::HnswOption;

let schema = Schema::builder()
    .add_text_field("title", TextOption::default())
    .add_text_field("body", TextOption::default())
    .add_integer_field("year", IntegerOption::default())
    .add_hnsw_field("embedding", HnswOption::default())
    .add_default_field("body")
    .build();
```

### デフォルトフィールド

`add_default_field()` は、クエリがフィールド名を明示的に指定しない場合に検索対象となるフィールドを指定します。これは [Query DSL](../concepts/query_dsl.md) パーサーで使用されます。

## フィールドタイプ

```mermaid
graph TB
    FO["FieldOption"]

    FO --> T["Text"]
    FO --> I["Integer"]
    FO --> FL["Float"]
    FO --> B["Boolean"]
    FO --> DT["DateTime"]
    FO --> G["Geo"]
    FO --> G3["Geo3d"]
    FO --> BY["Bytes"]

    FO --> FLAT["Flat"]
    FO --> HNSW["HNSW"]
    FO --> IVF["IVF"]
```

### Lexical フィールド

Lexical フィールドは転置インデックス（Inverted Index）を使用してインデクシングされ、キーワードベースのクエリをサポートします。

| タイプ | Rust 型 | SchemaBuilder メソッド | 説明 |
| :--- | :--- | :--- | :--- |
| **Text** | `TextOption` | `add_text_field()` | 全文検索可能。Analyzer によりトークン化される |
| **Integer** | `IntegerOption` | `add_integer_field()` | 64 ビット符号付き整数。範囲クエリをサポート |
| **Float** | `FloatOption` | `add_float_field()` | 64 ビット浮動小数点数。範囲クエリをサポート |
| **Boolean** | `BooleanOption` | `add_boolean_field()` | `true` / `false` |
| **DateTime** | `DateTimeOption` | `add_datetime_field()` | UTC タイムスタンプ。範囲クエリをサポート |
| **Geo** | `GeoOption` | `add_geo_field()` | 緯度/経度のペア。半径・バウンディングボックス・近い順・多角形・折れ線のクエリをサポート |
| **Geo3d** | `Geo3dOption` | `add_geo3d_field()` | 3D ECEF 直交座標ポイント（`x`, `y`, `z`、メートル）。3D 距離検索・バウンディングボックス・k-NN クエリをサポート。詳細は [3D 地理検索](geo3d.md) を参照 |
| **Bytes** | `BytesOption` | `add_bytes_field()` | バイナリデータ |

#### Text フィールドオプション

`TextOption` はテキストのインデクシング方法を制御します。

```rust
use laurus::lexical::TextOption;

// Default: indexed + stored + term vectors + doc values (all true)
let opt = TextOption::default();

// Customize
let opt = TextOption::default()
    .indexed(true)
    .stored(true)
    .multi_valued(false)
    .position_increment_gap(100)
    .term_vectors(true)
    .doc_values(true);
```

| オプション | デフォルト | 説明 |
| :--- | :--- | :--- |
| `indexed` | `true` | フィールドが検索可能かどうか |
| `stored` | `true` | 元の値が取得用に保存されるかどうか |
| `multi_valued` | `false` | 文字列の配列を受け付けるかどうか（Issue #1175）。term クエリは**いずれかの要素**がタームを含めばマッチ。詳細は後述の「多値（multi-valued）フィールド」を参照 |
| `position_increment_gap` | `100` | 多値フィールドの要素間で読み飛ばす位置数（Lucene の `positionIncrementGap`）。slop がこの値に達しない限り、フレーズクエリが 2 つの要素をまたぐことはない。`0` にすると要素を連結したものとして位置を付番する。`multi_valued` が `true` でなければ無視される |
| `term_vectors` | `true` | ターム位置が保存されるかどうか。2 語以上のフレーズクエリとスパンクエリが使用し、`false` のフィールドにこれらを実行する検索はクエリエラーで拒否される。Term クエリ（1 トークンに解析される引用符付きの値を含む）とハイライトは使用しない |
| `doc_values` | `true` | 値を DocValues（[ソート](../laurus/faceting.md)・ファセット・集計が読み取る列指向ストア）にもコピーするかどうか |
| `highlight_offsets` | `false` | ハイライトのためにフィールドのトークンを保存するかどうか。保存すると、検索は hit ごとに本文を解析し直さずにハイライトする。[ハイライトのためのトークンの保存](#ハイライトのためのトークンの保存) を参照 |
| `readings` | `false` | フィールドの語がどう読まれたかを数えるかどうか。数えると、綴りの訂正が語と同じ読みの語を候補にできる。[読みの回数](#読みの回数) を参照 |

`doc_values` は `TextOption` 専用ではありません。`BytesOption` を除く全ての lexical
フィールドオプション（`IntegerOption`, `FloatOption`, `BooleanOption`, `DateTimeOption`,
`GeoOption`, `Geo3dOption`）が同じ設定を持ちます。`BytesOption` にはこの設定がありません
――  `Bytes` の値はソートにもファセットにも使えないため、設定にかかわらず DocValues には
一切書き込まれないからです。実効ルールは次のとおりです: DocValues 列が書き込まれるのは
`stored` と `doc_values` の両方が `true`（かつ値の型が `Bytes` でない）場合のみです。
ソートにもファセットにも使わないフィールドで `doc_values: false` を設定すると、二重目の
コピーを省略できるため、セグメントの使用容量が削減されます。

#### ハイライトのためのトークンの保存

[ハイライト](../laurus/highlighting.md) は、返す hit ごとに、保存された本文の中から
クエリの語を探します。既定では、hit ごと・ハイライトするフィールドごとに、その本文を
フィールドのアナライザに通し直します。長いフィールドでは、この解析が検索の時間の
大半を占めます。

`highlight_offsets: true`（Issue #596）にすると、writer はアナライザが出したトークン
（語、位置の増分と長さ、保存された本文の中の byte の offset）も保存します。検索は、
そのトークンからフィールドをハイライトし、ハイライトの結果は変わりません。保存した
トークンは異なり語を 1 つずつ並べて持つので、フレーズの無いクエリは、トークンごとでは
なく語ごとに 1 回だけ照らします。すべてのトークンを組み立てるのは、その位置が要る
フレーズのときだけです（Issue #1880）。

- このオプションが効くのは、`indexed` かつ `stored` のフィールドだけです。
- トークンはフィールドの本文の量に比例してセグメントの容量を使うので、既定は無効です。
- 有効にすると、保存された値からフィールドを作り直します（再インデックス）。無効にすると
  トークンを読まなくなり、次の merge で消えます。
- 次の hit は、解析し直してハイライトします: セグメントがトークンを持たない（オプションを
  有効にする前に書かれた）、検索が順位を付けた後に削除・置き換えられた、本文が
  `max_analyzed_chars` より長い。
- このオプションは、スキーマのファイル、`TextOption::highlight_offsets`、gRPC の API・
  HTTP ゲートウェイ・MCP の text のオプションの `highlight_offsets`、CLI の
  `create schema` ウィザード（indexed かつ stored のフィールドで問います）、各言語の
  バインディングの `add_text_field` の最後の引数で設定します（Issue #1879）。

#### 読みの回数

読みに対して違う漢字で打った語（機械学習のつもりの機会学習）は、編集距離では、ほかの語と比べて
意図した語に近くなりません。`readings: true`（Issue #2019）にすると、writer はフィールドの語
ごとに、そのトークンが読みごとに何回読まれたかを数え、セグメントの専用の part（`.rdg`）に
保存します。reader は、ある語と同じ読みの語を返します（`LexicalIndexReader::terms_read_as`）。

- 読みはアナライザが出します。トークンの `reading` 属性で、Lindera のトークナイザーの `reading`
  に読む辞書の欄の名前（IPADIC は `reading`、UniDic は `phonological_surface_form`）を書くと
  付きます。組み込みの `japanese` プリセットでもカスタムアナライザでも使えます。読みを出さない
  アナライザのフィールドは何も数えません。
- ある読みで返すのは、トークンの 10% 以上がその読みで読まれ、いずれかのドキュメントが今も持つ
  語だけです。
- マージは読み直すトークンを持たないので、元のセグメントの回数を足し合わせます。削除した
  ドキュメントの分も残ります。フィールドを作り直すと、保存された値から数え直します。
- `indexed` のフィールドでだけ有効で、既定は無効です。有効にすると、保存された値からフィールドを
  作り直します（再インデックス）。無効にすると回数を読まなくなり、次のマージで消えます。
- スキーマのファイル、`TextOption::readings`、gRPC の API・HTTP ゲートウェイ・MCP の text の
  オプションの `readings`、`laurus create index` の wizard、バインディングの `add_text_field`
  （`addTextField`）で設定します。`japanese` プリセットの `reading` も同じ方法で設定でき、WASM では
  `JapaneseAnalyzer.fromBytes` の最後の引数で渡します。

### Vector フィールド

Vector フィールドは近似最近傍（ANN: Approximate Nearest Neighbor）検索のためのベクトルインデックスを使用してインデクシングされます。

| タイプ | Rust 型 | SchemaBuilder メソッド | 説明 |
| :--- | :--- | :--- | :--- |
| **Flat** | `FlatOption` | `add_flat_field()` | ブルートフォース線形スキャン。正確な結果 |
| **HNSW** | `HnswOption` | `add_hnsw_field()` | Hierarchical Navigable Small World グラフ。高速な近似検索 |
| **IVF** | `IvfOption` | `add_ivf_field()` | Inverted File Index。クラスタベースの近似検索 |

#### HNSW フィールドオプション（最も一般的）

```rust
use laurus::vector::HnswOption;
use laurus::vector::core::distance::DistanceMetric;
use laurus::vector::core::quantization::QuantizationMethod;

let opt = HnswOption {
    dimension: 384,                                  // vector dimensions
    distance: DistanceMetric::Cosine,                // distance metric
    m: 16,                                           // max connections per layer
    ef_construction: 200,                            // construction search width
    default_ef_search: Some(100),                    // schema-level ef_search default (issue #644)
    base_weight: 1.0,                                // 他の vector フィールドに対する相対的な優先度（issue #1084）
    quantizer: QuantizationMethod::Scalar8Bit,       // 必須（デフォルト Scalar8Bit）
    embedder: None,                                  // 任意の embedder 名
};
```

#### `default_ef_search`: 検索時の recall 調整パラメータ

`ef_search` はクエリ時の動的候補リストのサイズを制御するパラメータです（`ef_construction` がインデックス**ビルド時**にだけ影響するのとは別物です）。値を大きくするほどグラフ近傍の探索範囲が広がり、レイテンシと引き換えに recall が上がります。

- **スキーマレベルのデフォルト**: `HnswOption.default_ef_search = Some(ef)` でフィールドごとのデフォルトを設定できます。`None` の場合、そのフィールドの検索は `ef_construction.max(50) * 2` を使います。既定の `ef_construction`（`200`）では `400` です。エンジンは HNSW フィールドをセグメントに分けて保存し、セグメントごとにグラフを持つため、フィールド全体の recall を保てるよう、この広めの候補リストで各セグメントを検索します。上の例の `Some(100)` のように、これより小さい値を指定すると探索の幅は狭くなります。
- **クエリごとのオーバーライド**: 検索リクエスト側で [`SearchRequestBuilder::vector_ef_search`](../laurus.md) を指定すると、スキーマデフォルトより優先されます。
- **自動引き上げ**: いずれの経路で `ef_search` を指定した場合でも、サーチャは少なくとも `top_k`（`rerank_factor` 併用時は `top_k * rerank_factor`）まで持ち上げるため、`top_k` 要求に対して候補ヒープが不足することはありません。
- Issue [#644](https://github.com/mosuka/laurus/issues/644) で対応。

パラメータの詳細なガイダンスについては、[Vector インデクシング](indexing/vector_indexing.md)を参照してください。

### MultiVector フィールド

`MultiVector` フィールドは、**文書のトークンベクトルをすべて**保持します。たとえば
ColBERT 型の late interaction モデルが出力するトークンごとの埋め込み（1 パッセージあたり
128 次元のベクトルが 100〜300 本程度）です。ANN 索引は持ちません。ベクトル検索の対象には
ならず、別のクエリ（lexical・vector・hybrid）が見つけた候補を再採点するときにだけ読まれます。

| 型 | Rust 型 | SchemaBuilder メソッド | 説明 |
| :--- | :--- | :--- | :--- |
| **MultiVector** | `MultiVectorOption` | `add_multi_vector_field()` | late interaction の再採点に使う、文書ごとのトークンベクトル。検索対象ではない |

```rust
use laurus::{MultiVectorOption, Schema};
use laurus::vector::core::distance::DistanceMetric;

let schema = Schema::builder()
    .add_multi_vector_field(
        "body_colbert",
        MultiVectorOption::new(128).distance(DistanceMetric::Cosine), // Cosine（既定）または DotProduct
    )
    .build();
```

- **オプション**: `dimension`（各トークンベクトルの長さ）、`distance`、`storage`、
  `pool_factor`、`embedder`。`distance` として受け付けるのは `Cosine`（書き込み時に L2 正規化
  するので、類似度は内積になる。ゼロベクトルはそのまま保存する）と `DotProduct`
  だけで、それ以外はインデックスの作成時に拒否されます。`storage` はトークン
  ベクトルのディスク上での要素形式を選びます — `F32`（デフォルト、厳密）、
  `F16`、`Int8`、`Binary`（要素あたり 1 bit。`Cosine` が必要）のいずれかで、
  精度とインデックスサイズのトレードオフです。サイズと品質の数値は [MultiVector
  ストレージ](indexing/vector_indexing.md#multivector-ストレージ)を参照してください。
  `pool_factor`（デフォルト 1、pooling なし）は、インデックス時に似たトークン
  ベクトルを平均して、各文書のトークンベクトルを約 `1 / pool_factor` に減らします
  （[Token pooling](indexing/vector_indexing.md#token-pooling) を参照）。
  `embedder` には、[`candle_colbert`](../laurus-cli/schema_format.md#エンベダー)
  のようなトークン単位の Embedder の名前を指定します
  （`MultiVectorOption::new(96).embedder("colbert")`）。
- **値**: `DataValue::VectorArray(Vec<Vec<f32>>)`。1 本以上 8,192 本以下で、各ベクトルは
  フィールドの次元を持ち、有限値でなければなりません。JSON では、同じ長さの数値配列の
  配列（`[[0.1, 0.2, ...], [0.3, 0.4, ...]]`）です。トークン単位の Embedder がこの
  フィールドを担当している場合（`embedder` で指定するか、`EngineBuilder::embedder`
  で登録する）は、テキストの値も使えます。テキストは文書のインデックス時にトークン
  ベクトルへ埋め込まれます（Issue #1349）。そのような Embedder がないフィールドに
  テキストを与えた文書は拒否されます。
- **保存しない**: トークンベクトルはベクトル索引にだけ置きます（300 本 × 128 次元の
  `f32` で 1 文書約 150 KB）。そのため `get_documents` や検索結果には含まれません。
- **検索できない**: フィールド指定なしのベクトル検索と prefix のフィールド指定は、この
  フィールドを対象にしません。ベクトル検索や DSL でこのフィールドを指定するとエラーです。
- **スキーマの変更**: 次元・距離・Embedder の変更、他のベクトルフィールド型との
  相互変更は、生きている文書がこのフィールドのトークンベクトルを持つ間は破壊的な
  変更（Destructive）で、持たなければ Reindex 扱いです。どちらでもフィールドは
  空から作り直されます（[#1902](https://github.com/mosuka/laurus/issues/1902)）。
  `storage` の変更は
  **Reindex** 扱いです。保存されている値を展開して再エンコードするため、
  `Engine::update_field(.., UpdateFieldOptions { reindex: true, .. })`
  でフィールドの既存セグメントを新しいディスク上の形式へ再構築します（非可逆な
  形式で失われた精度は戻りません）。pooling の有効化（`pool_factor` を 1 から
  それより大きくする）も Reindex 扱いで、保存済みのトークンベクトルを pooling
  します。使用中の `pool_factor` を変える、または無効にするのも、同じ条件で破壊的な変更です。
  pooling したトークンベクトルは元に戻せないためです。`DotProduct` の `Binary`
  や 0 の `pool_factor` のように、フィールドのインデックスが拒否するオプション
  は、データに触れる前に拒否されます。

## Document

`Document` は名前付きフィールド値のコレクションです。`DocumentBuilder` を使用してドキュメントを構築します。

```rust
use laurus::Document;

let doc = Document::builder()
    .add_text("title", "Introduction to Rust")
    .add_text("body", "Rust is a systems programming language.")
    .add_integer("year", 2024)
    .add_float("rating", 4.8)
    .add_boolean("published", true)
    .build();
```

### ドキュメントのインデクシング

`Engine` はドキュメントを追加するための 2 つのメソッドを提供しており、それぞれ異なるセマンティクスを持ちます。

| メソッド | 動作 | ユースケース |
| :--- | :--- | :--- |
| `put_document(id, doc)` | **Upsert** — 同じ ID のドキュメントが存在する場合、置き換えられる | 標準的なドキュメントインデクシング |
| `add_document(id, doc)` | **Append** — 新しいチャンクとしてドキュメントを追加。同じ ID で複数のチャンクを持てる | チャンク分割されたドキュメント（例: 段落に分割された長い記事） |

```rust
// Upsert: replaces any existing document with id "doc1"
engine.put_document("doc1", doc).await?;

// Append: adds another chunk under the same id "doc1"
engine.add_document("doc1", chunk2).await?;

// Always commit after indexing
engine.commit().await?;
```

### ドキュメントの取得

`get_documents` を使用して、外部 ID でドキュメント（チャンクを含む）を取得します。

```rust
let docs = engine.get_documents("doc1").await?;
for doc in &docs {
    if let Some(title) = doc.get("title") {
        println!("Title: {:?}", title);
    }
}
```

### ドキュメントの削除

外部 ID を共有するすべてのドキュメントとチャンクを削除します。

```rust
engine.delete_documents("doc1").await?;
engine.commit().await?;
```

### ドキュメントのライフサイクル

```mermaid
graph LR
    A["Build Document"] --> B["put/add_document()"]
    B --> C["WAL"]
    C --> D["commit()"]
    D --> E["Searchable"]
    E --> F["get_documents()"]
    E --> G["delete_documents()"]
```

> **重要:** ドキュメントは `commit()` が呼び出されるまで検索可能になりません。

### DocumentBuilder メソッド

| メソッド | 値の型 | 説明 |
| :--- | :--- | :--- |
| `add_text(name, value)` | `String` | テキストフィールドを追加 |
| `add_integer(name, value)` | `i64` | 整数フィールドを追加 |
| `add_float(name, value)` | `f64` | 浮動小数点数フィールドを追加 |
| `add_boolean(name, value)` | `bool` | ブールフィールドを追加 |
| `add_datetime(name, value)` | `DateTime<Utc>` | 日時フィールドを追加 |
| `add_vector(name, value)` | `Vec<f32>` | 事前計算済みベクトルフィールドを追加 |
| `add_geo(name, lat, lon)` | `(f64, f64)` | 2D 地理座標フィールドを追加（WGS84） |
| `add_geo_ecef(name, x, y, z)` | `(f64, f64, f64)` | 3D ECEF 直交座標ポイントを追加（メートル） |
| `add_bytes(name, data)` | `Vec<u8>` | バイナリデータを追加 |
| `add_bytes_array(name, values)` | `Vec<(Vec<u8>, Option<String>)>` | 多値バイナリフィールドを追加。各要素が独自の任意 MIME タイプを持つ |
| `add_vector_array(name, vectors)` | `Vec<Vec<f32>>` | `MultiVector` フィールドのトークンベクトルを追加 |
| `add_field(name, value)` | `DataValue` | 任意の値型を追加 |

## DataValue

`DataValue` は Laurus におけるフィールド値を表す統合列挙型です。

```rust
pub enum DataValue {
    Null,
    Bool(bool),
    Int64(i64),
    Float64(f64),
    Text(String),
    Bytes(Vec<u8>, Option<String>),  // (data, optional MIME type)
    Vector(Vec<f32>),
    DateTime(DateTime<Utc>),
    Geo(GeoPoint),                   // 2D WGS84 ポイント (latitude, longitude)
    GeoEcef(GeoEcefPoint),           // 3D ECEF 直交座標ポイント (x, y, z)、メートル
    Int64Array(Vec<i64>),            // 多値整数フィールド
    Float64Array(Vec<f64>),          // 多値浮動小数点フィールド
    GeoArray(Vec<GeoPoint>),         // 多値 2D 地理フィールド
    GeoEcefArray(Vec<GeoEcefPoint>), // 多値 3D ECEF フィールド
    DateTimeArray(Vec<DateTime<Utc>>), // 多値日時フィールド
    BoolArray(Vec<bool>),            // 多値ブールフィールド
    TextArray(Vec<String>),          // 多値テキストフィールド
    BytesArray(Vec<(Vec<u8>, Option<String>)>), // 多値バイトフィールド（要素ごとに MIME）
    VectorArray(Vec<Vec<f32>>),      // MultiVector フィールドのトークンベクトル
}
```

`DataValue` は一般的な型に対して `From<T>` を実装しているため、`.into()` 変換が使用できます。

```rust
use laurus::DataValue;

let v: DataValue = "hello".into();       // Text
let v: DataValue = 42i64.into();         // Int64
let v: DataValue = 3.14f64.into();       // Float64
let v: DataValue = true.into();          // Bool
let v: DataValue = vec![0.1f32, 0.2].into(); // Vector
```

## 予約フィールド

アンダースコア（`_`）で始まるフィールド名は**すべてエンジンの予約領域**です。
そのような名前のフィールドを宣言すると、インデックス作成時に拒否されます。
`_` で始まるキーを含むドキュメントも投入時にエラーとなるため、
いずれにせよそのフィールドが値を持つことはありません。
言語バインディングではさらに早く、フィールド追加メソッド（`add_*_field` / `add*Field`）が
そのような名前を渡した時点で拒否します。正確なエラー文と、
この検査より前に作成したインデックスの扱いは
[フィールド命名規則](../laurus-cli/schema_format.md#フィールド命名規則)
を参照してください。

唯一許可される `_` プレフィックス名は、次に説明する `_id` システムフィールドです。

フィールド名には `:` も使えません。
レキシカルインデックスは語を `<フィールド>:<語>` の形のキーで持つため、
`a` と `a:b` のようなフィールドは、マージやフィールドの作り直しで互いの語が混ざります。
そのような名前は、インデックス作成時、フィールド追加時、
投入時（動的フィールドのポリシーによらず）、言語バインディングのフィールド追加メソッドで拒否されます。
`_` プレフィックス名と違い、この検査より前に作成したインデックスは開けなくなり、
フィールド名を変えて、元のデータから作り直す必要があります。
`schema.toml` の上でフィールド名を変えても、書き込み済みのデータは直りません
（[フィールド命名規則](../laurus-cli/schema_format.md#フィールド命名規則) を参照）。

### `_id` — 外部ドキュメント ID

`put_document` / `add_document` に渡された外部ドキュメント ID を格納します。空の ID は受け付けません。
`KeywordAnalyzer`（完全一致）でインデクシングされ、自動的に挿入されるため
スキーマに追加する必要はありません。

## 動的スキーマ

Laurus はスキーマに宣言されていないフィールドを含むドキュメントも受け付けます。
挙動は Schema に設定する `DynamicFieldPolicy` で制御します:

| ポリシー | 未宣言フィールドに対する挙動 |
| :--- | :--- |
| `Strict` | わかりやすいエラーメッセージで投入を拒否する |
| `Dynamic`（デフォルト） | 値から型を推論してスキーマへ自動追加する |
| `Ignore` | 未宣言フィールドを静かに破棄し、他のフィールドはインデックスする |

どのポリシーでも、使えない名前（`_id` 以外の `_` で始まる名前と、`:` を含む名前。
[予約フィールド](#予約フィールド) を参照）のフィールドを持つドキュメントは拒否されます。

Builder でポリシーを設定します:

```rust
use laurus::{DynamicFieldPolicy, Schema};

let schema = Schema::builder()
    .dynamic_field_policy(DynamicFieldPolicy::Dynamic)
    .build();
```

ポリシーと、以下で説明する型の変換は、ドキュメントをインデックスに入れる時点のスキーマに対して行います。put は、実行中の `add_field`・`delete_field`・`update_field` の呼び出しを待ち、その呼び出しが残したフィールドに対してドキュメントを確かめて変換します（[#1498](https://github.com/mosuka/laurus/issues/1498)）。

- `Dynamic` では、put はまず未宣言のフィールドを追加し、そのあとで宣言済みのフィールドと同じように値を変換します。別の put や `add_field` の呼び出しが、同じフィールドを別の型で先に追加していれば、値はその型に変換されます。変換できなければ put は失敗します。[スキーマ永続化フック](#共通の注意事項)が新しいフィールドを含むスキーマを保存できないときも、put はドキュメントを書き込む前に失敗します（[#2065](https://github.com/mosuka/laurus/issues/2065)）。
- put が待っている間に、`delete_field` の呼び出しがドキュメントのフィールドを削除したときは、put はそのフィールドを未宣言として扱います。`Strict` はドキュメントを拒否し、`Dynamic` はフィールドを追加し直し、`Ignore` は値を捨てます。

### 型推論ルール（Dynamic ポリシー）

| 投入される値 | 推論されるフィールド型 |
| :--- | :--- |
| `string` | `Text`（転置インデックス、BM25） |
| `integer` | `Integer`（BKD tree） |
| `float` | `Float`（BKD tree） |
| `bool` | `Boolean` |
| 整数の配列（例: `[1, 2, 3]`） | `Integer`（`multi_valued = true`） |
| 浮動小数点を含む数値配列（例: `[1.5, 2.0, 3]`） | `Float`（`multi_valued = true`） |
| 緯度キー（`lat` または `latitude`）と経度キー（`lon`、`lng`、`longitude` のいずれか）を持ち、値が範囲内の object | `Geo` |
| 数値の `x`、`y`、`z` の 3 キーをすべて持つ object（有限値、ECEF メートル単位） | `Geo3d` |
| 地理 object の配列（例: `[{"lat": 35.6, "lon": 139.7}, ...]`） | `Geo`（`multi_valued = true`） |
| `x`/`y`/`z` object の配列 | `Geo3d`（`multi_valued = true`） |
| 全要素が RFC 3339 である文字列の配列（例: `["2024-01-01T00:00:00Z", "2024-06-15T21:00:00+09:00"]`） | `DateTime`（`multi_valued = true`） |
| それ以外の文字列の配列（例: `["rust", "search"]`） | `Text`（`multi_valued = true`） |
| ブール値の配列（例: `[true, false]`） | `Boolean`（`multi_valued = true`） |
| `data` キー（base64 エンコードされた文字列）と任意の `mime` キーを持つ object | `Bytes` 値 |
| 同じ長さの空でない数値配列の配列（例: `[[0.1, 0.2], [0.3, 0.4]]`） | `VectorArray` 値（トークンベクトル） |

ベクトルフィールド（`Hnsw` / `Flat` / `Ivf` / `MultiVector`）は **自動推論の対象外**です。
次元数・距離関数・embedder の設定は値だけからは復元できないため、
スキーマへ明示的に宣言してください。未宣言のフィールドにトークンベクトルが来た場合は
拒否されます。`Bytes` の値は上記の `{data, mime}`
オブジェクト形式から**解析**できるようになりましたが、**未宣言**の
フィールドに `Bytes` の値が来た場合は、ベクトルフィールドと同様に
自動登録されず拒否されます（Bytes フィールドは常に明示的な宣言が
必要です）。なお、同一 object 内で 2D 用キー（`lat` / `lon`）、
3D 用キー（`x` / `y` / `z`）、Bytes 用キー（`data`）のうち複数を
混在させた場合は曖昧と判定してエラーとなります。いずれか一方の
形式のみ使用してください。

### 多値（multi-valued）フィールド

`Integer` と `Float` フィールドは `multi_valued = true` を指定することで、
1 ドキュメントに複数の値を保持できます。範囲クエリは**いずれかの値が条件を満たせばマッチ**
する Lucene 流の挙動で、スコアは constant（マッチ件数による加点なし）です。

`Geo` と `Geo3d` フィールドも同様に `multi_valued = true` を指定できます。
多値地理フィールドの各ポイントは、それぞれ独立したエントリとしてフィールドの
BKD tree（`Geo` は 2 次元、`Geo3d` は 3 次元）に登録されます。そのため距離クエリ・
バウンディングボックスクエリ・nearest クエリは、**いずれかのポイント**が
条件を満たせばドキュメントにマッチします。ドキュメントは 1 回だけ報告され、
スコアは条件を満たすポイントのうち最も近いもの（2D バウンディングボックスクエリでは
ボックス中心に最も近いポイント）で決まります。`Dynamic` ポリシーでは、2D object と
3D object を 1 つの配列に混在させた場合、および数値と object を混在させた場合は
エラーになります。各要素には単一ポイントと同じ範囲検証が適用されます。

`DateTime` フィールドも同様に `multi_valued = true` を指定できます（Issue #1184）。
多値日時フィールドの各時刻（instant）は、それぞれ独立した 1 次元のエントリとして
フィールドの BKD tree に登録されます。そのため `DateTimeRangeQuery`、このフィールドに対する
`NumericRangeQuery`、および `seen_at:[2024-06-01 TO 2024-12-31]` のような DSL の日付範囲は、
**いずれかの時刻**が範囲内にあればドキュメントにマッチします（Lucene 流の "any match"、
スコアは constant でマッチ件数による加点なし）。複数の時刻がマッチしてもドキュメントは
1 回だけ報告され、秒未満の時刻も尊重されます（境界は小数秒としてエンコードされます）。
`Dynamic` ポリシーでは、全要素が RFC 3339 文字列である配列は多値 `DateTime` と推論されます。
ここで日時として認識されるのは RFC 3339 のみで（クエリ DSL が受け付けるオフセットなし・日付のみの形式は
対象外）、RFC 3339 でない要素を含む文字列配列は代わりに多値 `Text` と推論されます（Issue #1175）——
エラーにはなりません。なお非対称性に注意してください:
*単一*の RFC 3339 文字列は従来どおり `Text` と推論されます（既存のテキストフィールドの
挙動を変えないため）が、RFC 3339 文字列の*配列*は多値 `DateTime` と推論されます。
単一値の `DateTime` フィールドが必要な場合はスキーマで明示的に宣言してください。

`Boolean` フィールドも同様に `multi_valued = true` を指定できます（Issue #1180）。
ただし仕組みは他の多値型とは異なり、`Boolean` フィールドは BKD ポイントを持ちません。
多値ブールフィールドの各要素は、それぞれ独立した `"true"` / `"false"` の **term posting**
としてインデックスされます。そのため `TermQuery` や `flags:true` のような DSL の term クエリは、
**いずれかの要素**がクエリの値と等しければドキュメントにマッチします（Lucene 流の "any match"）。
複数の要素が同じ値でも、その term についてドキュメントは 1 回だけ報告されます
（posting はドキュメント・term ごとに集約されます）。`Boolean` フィールドが範囲クエリの対象外である点は
従来どおりです。通常の term posting であるため、要素の重複は Lucene と同じように BM25 スコアに影響します:
`[true, true]` は term frequency 2・フィールド長 2 の posting 1 件になるため、`flags:true` に対して
`[true]` より高くスコアリングされ、`[true, false]` は長さ正規化（length normalization）のため
`[true]` よりわずかに低くスコアリングされます。重複排除は行わず、term クエリの constant スコアリングも
ありません（constant スコアの term クエリは Issue #580 で追跡しています）。
`Dynamic` ポリシーでは、全要素がブール値である JSON 配列（例: `[true, false]`）は多値 `Boolean` と
推論されます。`[true, 1]` のような混在配列は、既存の「配列フィールドは数値のみ」という趣旨のエラーで
拒否されます。スカラーとの非対称性に注意してください: *単一*の `"true"` 文字列は宣言済みの `Boolean`
フィールドに対して `Bool` に変換され、`["true", "false"]` のような文字列*配列*も*宣言済み*の多値 `Boolean`
フィールドに送れば同じ規則で要素ごとにパースされます。しかし*未宣言*のフィールドでは、この配列は `Boolean`
ではなく多値 `Text` と推論されます（Issue #1175）—— ブールとして推論させたい配列には JSON のブール値を使ってください。
既存の `Boolean` フィールドで `multi_valued` を有効にする変更は metadata-only です。無効にする変更はフィールドを作り直し、
保存値の無い文書のデータを捨てるときは **`Destructive`** になります。`stored: false` のフィールドでは、そのフィールドを持つすべての文書がこれに当たります。
どの型の lexical フィールドも、再構築は保存された値だけから作り直すためです（[#1685](https://github.com/mosuka/laurus/issues/1685)、[#1889](https://github.com/mosuka/laurus/issues/1889)。[フィールドの変更](#フィールドの変更)を参照）。

`Text` フィールドも同様に `multi_valued = true` を指定できます（Issue #1175）。あわせて
`position_increment_gap` オプション（デフォルト `100`。Lucene / Elasticsearch と同じ値）が追加されています。
多値テキストフィールドの各要素はフィールドの analyzer でそれぞれ独立に解析され、全要素のトークンは
**1 本の昇順の位置列（position sequence）**に追記されます: 要素 `n + 1` の最初のトークンは、要素 `n` の
最後のトークンから `position_increment_gap` 個後ろの位置に置かれます。gap は要素ごとに加算され、
トークンを 1 つも生成しない要素に対しても加算されます。以下の挙動はすべてこの付番から導かれます:

- `TermQuery`（または `tags:rust` のような DSL の term）は、**いずれかの要素**がタームを含めばドキュメントにマッチします（Lucene 流の "any match"）。
- `PhraseQuery` は、slop が `position_increment_gap` 以上でない限り 2 つの要素をまたぐことができません —— 閾値はちょうど `slop == gap` です。デフォルトの gap では、`["hello world", "foo bar"]` はフレーズ `"world foo"` に slop 0〜99 では**マッチせず**、slop 100 で**マッチします**。スパンクエリ（`SpanNearQuery`）も同じ保護を受けます。
- gap を `0` にすると要素を連結したものとして付番されるため、フレーズは要素境界をまたいでマッチします。gap が「0 から付番し直す」という意味になることはありません。
- 複数の要素にまたがるタームの重複は、他の多値型と同じくヒット数ではなく term frequency（したがって BM25 スコア）を増やします。フィールド長はトークン数ではなく position の数です —— 別のトークンにスタックされたシノニム（`position_increment = 0`）はそのトークンの position を共有し、重ねて数えられません —— そのため gap 自体が BM25 の長さ正規化（length normalization）を膨らませることはありません。
- 2 語以上のフレーズクエリが機能するには位置が保存されている必要があります（`term_vectors: true`。デフォルト）。位置がなければ検索はクエリエラーで拒否され、これは多値・単一値のどちらのフィールドでも同じです。`keyword` フィールドに対する `tags:"lang/rust"` のように 1 トークンに解析される引用符付きの値は Term の一致なので、位置を必要としません。

多値テキストフィールドのハイライトは要素ごとに行われます —— マッチした要素だけがフラグメントを生成し、
フラグメントが 2 つの要素をまたぐことはありません。詳細は [ハイライト](../laurus/highlighting.md) を参照してください。
`Dynamic` ポリシーでは、全要素が文字列である JSON 配列は、全要素が RFC 3339 としてパースできれば多値 `DateTime`、
そうでなければ多値 `Text` と推論されます（例: `["rust", "search"]`）。*単一*の文字列は従来どおり `Text` と推論され、
日時と判定されることはありません。既存の `Text` フィールドで `multi_valued` を有効にする変更は metadata-only です。
無効にする変更はフィールドを作り直し、保存値の無い文書のデータを捨てるときは **`Destructive`** になります。
`stored: false` のフィールドでは、そのフィールドを持つすべての文書がこれに当たります。どの型の lexical フィールドとも同じく、再構築の元になるのは保存された値だけだからです。
`position_increment_gap` の変更は、フィールドが位置を保存している（`term_vectors: true`）場合にフィールドを作り直し、
同じ条件で `Destructive` になります。既存の posting は古い gap で付番されているためです。
`term_vectors` が `false` なら gap は観測できないため、変更は metadata-only です。

`Bytes` フィールドも同様に `multi_valued = true` を指定できます（Issue #1176）。ただし
仕組みは他のどの多値型とも異なり、`Boolean` よりもさらに徹底しています —— `BytesOption` には
`indexed` フラグ自体が存在せず、`Bytes` の値は**そもそもレキシカルインデックスされません**。
そのため BKD ポイントも term posting も存在せず、`multi_valued` には "any match" のクエリ
意味論が一切ありません。単に保存時の形と取り込み時の許容個数を変えるだけです。
`DataValue::BytesArray` は `Vec<(Vec<u8>, Option<String>)>` で、他の `*Array` variant が使う
素の `Vec<T>` とは異なり、各要素がスカラーの `Bytes(Vec<u8>, Option<String>)` と全く同じ形で
独自の MIME タイプを持ちます。`Bytes` の値はスカラーでも配列でも、`Dynamic` ポリシーの下で
**未宣言**のフィールドに対して推論されることは決してありません（前述の
[型推論ルール（Dynamic ポリシー）](#型推論ルールdynamic-ポリシー)を参照）。多値 Bytes
フィールドは常に明示的な宣言が必要です。宣言済みのフィールドでは、単一の `Bytes` 値や
base64 の `Text` 文字列は要素 1 個の配列に自動ラップされ（`Text` 要素はスカラーと同じ規則で
base64 デコードされます）、空の数値配列（`[]`）は空のバイト値リストとして受理されます。
既存の `Bytes` フィールドで `multi_valued` を有効にする変更は metadata-only です。無効にする
変更は再インデックスが必要で、保存された値を作り直します。`Bytes` フィールドは保存された値しか持たないので、
保存値の無い文書には失うものがありません。そのため、変更はフィールドが `stored` かどうかに関わらず `Reindex` です（[#1889](https://github.com/mosuka/laurus/issues/1889)）。

ファセット集計はすべての多値型を要素ごとに展開します（Issue #1187）: 整数・浮動小数点・ブール・
日時・テキストの各要素がそれぞれ独立したファセット値になり（`/` を含むテキスト要素は階層パスになります）、
要素が重複していてもドキュメントごとに 1 回だけ数えられます。地理座標とバイト列の配列はファセットの
対象外で何も寄与しません。要素の文字列形式は [ファセット](../laurus/faceting.md) を参照してください。

多値フィールドに単一値を送った場合は要素 1 個の配列に自動ラップされます。
逆に単一値フィールドに配列を送ると、暗黙の切り捨てではなくエラーになります
（エラーメッセージは `multi_valued = true` でフィールドを宣言するよう案内します）。
多値地理・多値日時・多値ブール・多値テキストフィールドに空配列を送った場合は受理され、
ポイント・時刻・term を持たないフィールドになります（どの空間クエリ・範囲クエリ・term クエリ・フレーズクエリにもマッチしません）。
多値バイトフィールドに空配列を送った場合も同様に受理され、単に空リストとして保存されます ——
`Bytes` フィールドはそもそもクエリの対象にならないため、マッチしないクエリというもの自体が存在しません。

多値地理・多値日時・多値ブール・多値テキスト・多値バイトの値を含むセグメントは新しい stored-field 型タグを使用するため、
これらの機能より前のビルドでは読み込めません。フォーマットのバージョンは上げていないため、
古いリーダーはデータを誤読するのではなく、明示的なエラーで失敗します。
保存される多値日時はマイクロ秒精度（時刻ごとに 1 つの `i64` Unix マイクロ秒。マイクロ秒未満の桁は
切り捨て）で保持され、単一値の `DateTime` は完全な精度を保ちます。
保存される多値ブールは要素ごとに 1 バイト（ビットパックなし）で書き込まれます。
保存される多値テキストは、要素数に続けて各文字列を長さプレフィックス付きで書き込みます
（本体は単一値のテキストと同じ形式です）。保存される多値バイトは、要素数に続けて各要素を
スカラーの `Bytes` 値と同じ（MIME、続けてデータ）の長さプレフィックス付き形式で書き込みます
（空の MIME 文字列は `None` を意味します）。

### 型衝突

**既に宣言されている**フィールドに別の型の値が到着した場合、Laurus は
宣言された型への変換を試みます。`Dynamic` ポリシーがドキュメントのために追加したフィールドも、
ドキュメントをインデックスに入れる時点の型へ、同じように変換します。変換ルールは以下の通りです:

| 宣言型 | 受け取った値 | 結果 |
| :--- | :--- | :--- |
| `Integer` | `Int64` | そのまま格納 |
| `Integer` | `Float64(3.14)` | **`3` へ切り捨て**（情報損失あり — 下の警告を参照） |
| `Integer` | `Text("42")` | `42` としてパース |
| `Integer` | `Text("abc")` | エラー |
| `Integer` | `NaN` または無限大の `Float64` | エラー（切り捨てない） |
| `Float` | `Int64` | `f64` に拡張 |
| `Float` | `Text("3.14")` | パース |
| `Float` | `NaN` または無限大の `Float64`、それにパースされる `Text`（`"nan"`、`"inf"`、`"1e400"`） | エラー |
| `Geo` / `Geo3d` | 座標に `NaN` または無限大を含むポイント | エラー |
| `Boolean` | `Int64(0)` / `Int64(1)` | `false` / `true` |
| `Boolean` | `Text("true"/"false")` | 大文字小文字を無視してパース |
| `Text` | 任意のスカラー値 | 文字列化 |
| `Bytes` | `Text(s)` | base64 としてデコード（`s` が不正な base64 ならエラー） |
| `Geo` / `Geo3d` | 対応 variant 以外 | エラー |
| `Geo` / `Geo3d`（単一値） | `GeoArray` / `GeoEcefArray` | エラー（`multi_valued = true` を宣言する） |
| `Geo` / `Geo3d`（`multi_valued = true`） | `GeoArray` / `GeoEcefArray` | そのまま格納 |
| `Geo` / `Geo3d`（`multi_valued = true`） | 対応する単一ポイント | 要素 1 個の配列にラップ |
| `Geo` / `Geo3d`（`multi_valued = true`） | 空の数値配列（`[]`） | 空のポイントリスト |
| `DateTime`（単一値） | `DateTimeArray` | エラー（`multi_valued = true` を宣言する） |
| `DateTime`（`multi_valued = true`） | `DateTimeArray` | そのまま格納 |
| `DateTime`（`multi_valued = true`） | 単一の `DateTime` または RFC 3339 の `Text` | 要素 1 個の配列にラップ |
| `DateTime`（`multi_valued = true`） | 空の数値配列（`[]`） | 空の時刻リスト |
| `DateTime`（`multi_valued = true`） | 上記以外 | エラー |
| `Boolean`（単一値） | `BoolArray` | エラー（`multi_valued = true` を宣言する） |
| `Boolean`（`multi_valued = true`） | `BoolArray` | そのまま格納 |
| `Boolean`（`multi_valued = true`） | 単一の `Bool`、`Int64(0)` / `Int64(1)`、または `Text("true"/"false")` | 要素 1 個の配列にラップ（スカラーと同じ規則） |
| `Boolean`（`multi_valued = true`） | `Int64Array` | 同じ `0` / `1` の規則で要素ごとに変換（`[0, 1]` → `[false, true]`。`[0, 2]` は「0 と 1 のみ受け付ける」エラー） |
| `Boolean`（`multi_valued = true`） | 空の数値配列（`[]`） | 空のブールリスト（どの term クエリにもマッチしない） |
| `Boolean`（`multi_valued = true`） | 上記以外 | エラー |
| `Integer` / `Float`（`multi_valued = true`） | `BoolArray` | 要素ごとに `0` / `1` へ拡張（単一値の `Integer` / `Float` は `multi_valued = true` を案内するエラーで拒否） |
| `Text`（単一値） | `TextArray` | エラー（`multi_valued = true` を宣言する） |
| `Text`（`multi_valued = true`） | `TextArray` | そのまま格納 |
| `Text`（`multi_valued = true`） | 単一の `Text`、`Int64`、`Float64`、`Bool`、または `DateTime` | 文字列化して要素 1 個の配列にラップ（スカラーと同じ規則） |
| `Text`（`multi_valued = true`） | `Int64Array` / `Float64Array` / `BoolArray` / `DateTimeArray` | 要素ごとに文字列化（日時は RFC 3339） |
| `Text`（`multi_valued = true`） | `Null` または空の数値配列（`[]`） | 空の文字列リスト（どの term クエリ・フレーズクエリにもマッチしない） |
| `Text`（`multi_valued = true`） | 上記以外（地理配列・ベクトル・バイト列） | エラー |
| `Integer` / `Float` / `Boolean` / `DateTime`（`multi_valued = true`） | `TextArray` | スカラーの `Text` と同じ規則で要素ごとにパース（`["1", "2"]` → `[1, 2]`。不正な要素はその要素を示すエラー）。単一値の `Integer` / `Float` / `Boolean` / `DateTime` は `multi_valued = true` を案内するエラーで拒否 |
| `Bytes`（単一値） | `BytesArray` | エラー（`multi_valued = true` を宣言する） |
| `Bytes`（`multi_valued = true`） | `BytesArray` | そのまま格納 |
| `Bytes`（`multi_valued = true`） | 単一の `Bytes` または base64 の `Text` | 要素 1 個の配列にラップ（スカラーと同じ規則） |
| `Bytes`（`multi_valued = true`） | `TextArray` | 各要素を base64 としてデコード（スカラーと同じ規則を要素ごとに適用。MIME は常に `None`） |
| `Bytes`（`multi_valued = true`） | 空の数値配列（`[]`） | 空のバイト値リスト |
| `Bytes`（`multi_valued = true`） | 上記以外 | エラー |
| ベクトル（`Hnsw`/`Flat`/`Ivf`） | `Text` または `Bytes` | フィールドの embedder にそのまま渡す |
| ベクトル（`Hnsw`/`Flat`/`Ivf`） | 数値配列 | 要素ごとに `f32` へキャスト |
| ベクトル（`Hnsw`/`Flat`/`Ivf`） | `VectorArray` | エラー（トークンベクトルには `MultiVector` フィールドが必要） |
| `MultiVector` | フィールドの次元を持つ有限値のベクトル 1〜8,192 本の `VectorArray` | そのまま格納 |
| `MultiVector` | それ以外（単一のベクトル、平坦な数値配列、テキスト） | エラー |

数は有限でなければなりません。`NaN` や無限大の値、およびそれを要素に含む
多値フィールドの値は、ドキュメントが WAL に書かれる前に `InvalidArgument`
で拒否されます。ドキュメントストアはそうした値を読み戻せず、`NaN` は
インデックスできないためです。`Dynamic` ポリシーでの未宣言フィールドも、
スキーマに追加される前に同じ検査を受けます。ベクトルフィールドの `NaN`
や無限大の成分は、ベクトルストアが拒否します。

変換エラーの扱いはポリシーに依存します:

- `Strict`: ただちにエラーを返す
- `Dynamic`: エラーを返す（安全とみなせる変換はこの層ですべて試し切っている）
- `Ignore`: 該当フィールドのみ破棄し、他のフィールドはインデックスする

`Engine` を通さずに使う `LexicalStore` も、スキーマが宣言するフィールドには同じ規則を当て、規則が拒否する値にはエラーを返します（[#1874](https://github.com/mosuka/laurus/issues/1874)）。スキーマが宣言しないフィールドは、`_id` のような予約のフィールドを除いて無視します。スキーマの無い `LexicalStore` は、すべてのフィールドを値そのものの型でインデックスします。

> **⚠️ 警告: 静かな情報損失が発生しうる**
>
> いくつかの変換は、エラーを返さずに情報を失います:
>
> - `Integer` フィールドは受け取った `Float` 値を**切り捨てます**
>   （`3.14` → `3`、`-3.9` → `-3`）。投入は成功します。ただし `NaN` や
>   無限大の値は、切り捨てずに拒否します
> - `Float` フィールドは `f64` 仮数部に収まらない巨大な整数で精度を失う可能性があります
> - `Text` フィールドはスカラーを文字列化して受け入れます（元の型情報は消えます）
> - `Ignore` は非互換なフィールドを静かに捨てます
>
> データの正確性を優先したい場合は、`DynamicFieldPolicy::Strict`
> を使う（あるいは必要なフィールドをすべて事前に宣言する）ことを推奨します。
> `Dynamic` ポリシーは「ドキュメントを投入できる」ことを「入力データを 1 ビットも失わない」ことより優先します。

### Query DSL と未宣言フィールド

スキーマが確定した後、クエリパーサは `field:value` 句で参照されるフィールドが
すべてスキーマに存在することを検証します。`titl:hello`（`title:hello` の打ち間違い）
のような typo は、結果が無言で空になるのではなく、明確なパースエラーとして返ります。

## 動的フィールド管理

稼働中のエンジンに対して、フィールドの追加・削除・変更を動的に行えます。

### フィールドの追加

`Engine::add_field()` を使用すると、稼働中のエンジンにフィールドを動的に追加できます。

#### Lexical フィールドの追加

```rust,ignore
let updated_schema = engine.add_field(
    "category",
    FieldOption::Text(TextOption::default()),
).await?;
```

#### Vector フィールドの追加

```rust,ignore
let updated_schema = engine.add_field(
    "embedding",
    FieldOption::Flat(FlatOption::default().dimension(384)),
).await?;
```

既存のドキュメントには影響がありません（新しいフィールドの値が存在しないだけです）。

`add_field` と、`Dynamic` でフィールドを追加する put は、フィールドを追加する前に、前の `commit()` の後に書いたドキュメントをそのフィールドのストアに commit します。
この commit が I/O エラーなどで失敗すると、呼び出しはそのエラーを返し、何も追加しません。
原因を直してから、インデックスを開き直さずに送り直してください（[#2071](https://github.com/mosuka/laurus/issues/2071)）。

### フィールドの削除

`Engine::delete_field()` を使用すると、稼働中のエンジンからフィールドを動的に削除できます。

```rust,ignore
let updated_schema = engine.delete_field("category").await?;
```

フィールド削除時の動作は以下の通りです。

- スキーマからフィールド定義が削除されます。
- `default_fields` に含まれている場合、そこからも削除されます。
- `pending_reindex` に含まれている場合、そこからも削除されます。`GetSchema` は、そのフィールドをデータを失ったフィールドとして報告しなくなります。[#1548](https://github.com/mosuka/laurus/issues/1548) より前に書かれた `schema.toml` には、削除したフィールドの名前が残っていることがあります。エンジンはインデックスを開くときにその名前を落とすので、次の `add_field`・`delete_field`・`update_field` の後に保存するスキーマには、その名前はありません。`GetSchema` と `laurus get schema` は `schema.toml` を読むので、それまではその名前を表示します。
- フィールドに紐づくアナライザーおよびエンベッダーの登録が解除されます。
- lexical フィールドのデータは捨てられます。すべてのセグメントを、そのフィールドの postings・ポイント・norms・doc values・保存値なしで書き直します（[#1546](https://github.com/mosuka/laurus/issues/1546)）。lexical の `Reindex` と同じく、インデックスの大きさに比例して時間がかかり、その間 put は待ちます。以前のバージョンで削除したフィールドのデータは、セグメントに残っています。
- ベクトルフィールドのファイルは、同じ名前のフィールドを追加し直すまでストレージに残ります（下記）。
- 呼び出しを待っている put がそのフィールドの値を持つときは、呼び出しの後の put と同じく、そのフィールドを未宣言として扱います。`Strict` はドキュメントを拒否し、`Dynamic` はフィールドを追加し直し、`Ignore` は値を捨てます（[#1498](https://github.com/mosuka/laurus/issues/1498)）。

あとで同じ名前のフィールドを追加しても、データは戻らず、フィールドは空の状態から始まります。lexical フィールドのデータは削除のときに捨てられています。エンジンを開いたときのスキーマにあったフィールドも同じで、同じプロセスのうちに追加し直せます（Issue #1546）。ベクトルフィールドでは、`Engine::add_field()` が、削除したフィールドが残したファイルを捨てます（Issue #1535）。削除したフィールドには、その時点から削除が届かなくなるので、古いデータを使うと削除済みのドキュメントが返ります。また、古いデータは別の型・アナライザー・次元・インデックスの種類で書かれている場合があります。削除より前に put したドキュメントは、ドキュメントストアからそのフィールドの古い値を返しますが、検索はその値でドキュメントを見つけません。インデックスに入れるには、ドキュメントを put し直してください。ベクトルフィールドを追加するときは、先に `Engine::commit()` と同じコミットを行います。

### フィールドの変更

`Engine::update_field()` を使用すると、既存フィールドの型・オプションを稼働中のエンジンに対して変更できます。

```rust,ignore
let outcome = engine.update_field(
    "title",
    FieldOption::Text(TextOption::default().analyzer("english")),
    UpdateFieldOptions { reindex: true, ..Default::default() },
).await?;
```

変更内容は次の3種類に分類され、`outcome.classification` で確認できます。

- **`MetadataOnly`**（メタデータのみ）: 既存データへの影響がなく、常に適用されます（例: HNSW の `default_ef_search`）。
- **`Reindex`**（再構築が必要）: 保存済みの元データから再構築が可能です（例: text フィールドの `analyzer` 変更、`term_vectors` が有効な text フィールドの `position_increment_gap` 変更、`indexed: false → true`、`Integer`・`Float`・`DateTime`・`Geo` フィールドの `indexed: true → false`、保存するフィールドの型の変更（`Text` から `Integer` など）、HNSW の `m`/`ef_construction` 変更、ベクトルフィールドの `Hnsw`・`Flat`・`Ivf` の間でのインデックスの種類の変更）。保存値の無いドキュメントがすでに持つデータを残す変更もこれに当たります（例: `stored: false` のフィールドの `doc_values` を有効にする変更）。捨てるデータが見つからない変更もこれに当たります（例: 生きているドキュメントがベクトルを持たないベクトルフィールドの `dimension` の変更）。
- **`Destructive`**（破壊的変更）: 元データから再構築できず、既存データを破棄します（例: 生きているドキュメントがベクトルを持つベクトルフィールドの `dimension`/`embedder`/`distance` の変更や、インデックスの種類の `MultiVector` との間の変更、データを持つ `stored: false` フィールドで、新しいオプションがフィールドを索引する型変更や `multi_valued` を無効にする変更）。lexical フィールドは保存された値だけから作り直すので、`stored: false` の lexical フィールドの作り直しは、そのフィールドを持つドキュメントのデータを捨てます（[#1685](https://github.com/mosuka/laurus/issues/1685)）。ただし、`doc_values` を有効にする変更のように、フィールドを前と同じに索引する変更は捨てません。lexical の作り直しは、生きているドキュメントのデータを捨てるときに `Destructive`、それ以外は `Reindex` で、フィールドが保存されているかどうかは問いません。ただし、`indexed` を有効にする変更に例外が 1 つあります（[#1889](https://github.com/mosuka/laurus/issues/1889)。後述）。ベクトルフィールドを空にする変更と、lexical の型とベクトルの型の間の変更も、同じように分類します。生きているドキュメントがフィールドのデータを持つときは `Destructive`、それ以外は `Reindex` です（[#1902](https://github.com/mosuka/laurus/issues/1902)。後述）。

`Text` から `Flat` のような、lexical の型とベクトルの型の間の変更では、フィールドは新しい型として空から始まります（[#1876](https://github.com/mosuka/laurus/issues/1876)）。生きているドキュメントが古い型でフィールドのデータ（ベクトル、または lexical フィールドのターム、ポイント、保存値）を持つときは `Destructive`、それ以外は `Reindex` です（[#1902](https://github.com/mosuka/laurus/issues/1902)）。ただし、例外が 1 つあります。索引も保存もしない lexical フィールドと、保存しない `Bytes` フィールドは、ドキュメントを書いたときの値を何も残しません。そのため、それらのドキュメントをほかのドキュメントと見分けられず、どれもベクトルを持ちません。こうしたフィールドをベクトルの型に変える変更は、そのフィールドの `indexed` を有効にする変更と同じく `Destructive` です。そちらと同じく、`stored` を後から有効にしたフィールドは対象になりません。保存値を持つドキュメントが無ければ `Reindex` ですが、その前に書いたドキュメントも、やはり値を何も残していません。フィールドを削除したときと同じく、古い型のものは何も残りません。

- lexical の側は、すべてのセグメントを書き直すので、インデックスの大きさに比例して時間がかかります。lexical から出ていくフィールドは、そこでのデータを失います。lexical に入るフィールドは、以前の版がその名前で残したデータも持たずに始まります。
- ベクトルフィールドのファイルは消えます。
- ベクトルフィールドになるフィールドは、lexical のクエリが当たらないので、`default_fields` から外れます。以前の版でこの変更の後に保存したスキーマのように、`default_fields` にベクトルフィールドがあるインデックスを開くと、そのフィールドを警告とともに一覧から外します。

この変更は、まず `Engine::commit()` と同じく commit します。

ベクトルフィールドを空にする変更と、lexical の型とベクトルの型の間の変更は、生きているドキュメントがフィールドのデータを持つかを、フィールドが出ていく store か、作り直される store から読みます。読むのは、ベクトルのセグメント、または lexical のセグメントの norms と保存されたドキュメントです。適用する呼び出しは、commit の後に読みます。dry run と、`reindex` が無くて断る呼び出しは、前の commit の後に書いたドキュメントも読みます。適用する呼び出しは、それらを先に commit するためです。どちらも、データを持つドキュメントが 1 つ見つかった時点で読むのをやめます。読み取りに失敗したときは、変更は `Destructive` のままで、警告をログに出します。

`Reindex` と `Destructive` は、明示的に `UpdateFieldOptions { reindex: true, .. }` を指定しない限り拒否されます（再構築に時間がかかる、あるいはデータを失うため、意図しない実行を防ぐオプトイン方式です）。

lexical フィールドでは、インデックスを閉じている間に `schema.toml` を編集しても、これを避けられません。インデックスは lexical フィールドごとに書いたときの option を記録しており、`Reindex` か `Destructive` の変更で違う option では開けません（[#1873](https://github.com/mosuka/laurus/issues/1873)）。[既存の lexical フィールドを編集する](../laurus-cli/schema_format.md#既存の-lexical-フィールドを編集する)を参照してください。

`update_field` は、書き込み中の put を待ちます。その put は、フィールドの古いオプションのまま終わります。`update_field` を待っている put は、新しいオプションへ変換されます。変換できない値は、[型衝突](#型衝突)で説明する扱いになります（[#1498](https://github.com/mosuka/laurus/issues/1498)）。

lexical の `Reindex` は、各ドキュメントのそのフィールドの保存値を、put と同じ規則（[型衝突](#型衝突)を参照）で新しいオプションへ変換し、変換した値でインデックスを作り直します（[#1683](https://github.com/mosuka/laurus/issues/1683)）。そのため、型を変える前に put したドキュメントも、変えた後に put したドキュメントと同じように、検索・並べ替え・ファセットに使われます。たとえば `Text` から `Integer` に変えると、保存値の `"42"` は整数の `42` になり、範囲検索で見つかります。フィールドを単一値にする（`multi_valued` を無効にする）ときは、1 要素の配列をその値に、空の配列を「値なし」にします。`multi_valued` のフィールドは、値が 1 つでも 1 要素の配列で保存するためです。

新しいオプションが受け付けない保存値があると、`DynamicFieldPolicy` にかかわらず、`update_field` は `InvalidArgument` で失敗します。たとえば、`Integer` にするときの `"abc"`、`Geo` にするときの整数、単一値にするときの 2 つ以上の値を持つ配列です。エラーはそのドキュメントの `_id` と値を示し、スキーマもインデックスも変わりません。そのドキュメントを直すか削除してから、`update_field` を呼び直してください。dry run は値を確かめません。ドキュメントストアは put したときの値を保つので、`get_documents` と検索が返すドキュメントは、変換していない値を示します。

`MetadataOnly` の変更は、インデックスを開き直したり `laurus serve` を再起動したりしなくても、開いているインデックスにすぐ効きます（[#1494](https://github.com/mosuka/laurus/issues/1494)）。ベクトルフィールドの新しい `default_ef_search`・`n_probe`・`base_weight` は、次の検索から使われます。lexical フィールドの新しいオプション（例: `stored`、無効にした `indexed`・`doc_values`）は、変更の後に書いたドキュメントに効きます。変更の前に書いたドキュメントは、書いたときのオプションのままです。

そのため、`stored: false` のフィールドの値は保存されません。`stored` を有効にしても、その前に書いたドキュメントの値は保存されません。後でそのフィールドを作り直すとき、それらのドキュメントには作り直す元の値がありません（[#1872](https://github.com/mosuka/laurus/issues/1872)）。

- **残す:** 新しいオプションがフィールドを前と同じに索引するときは、それらのドキュメントのターム・ポイント・norms を残します。`doc_values` や `highlight_offsets` の変更、`indexed` や `multi_valued` を有効にする変更、`term_vectors` を無効にする変更がこれに当たります。doc values とハイライトのためのトークンは、保存された値だけから作るので、それらのドキュメントはもともと持っていません。
- **捨てる:** それ以外の作り直しは、それらのドキュメントのそのフィールドのデータを捨てます。`analyzer` や型の変更、`term_vectors` を有効にする変更、positions を保存しているときの `position_increment_gap` の変更、`multi_valued` を無効にする変更がこれに当たります。

`update_field` は、lexical の作り直しを、それが何をするかで分類します（[#1889](https://github.com/mosuka/laurus/issues/1889)）。生きているドキュメントのデータを捨てるときは `Destructive` と報告し、フィールドを `pending_reindex` に記録します。それ以外は `Reindex` です。そのため、`stored: false` のフィールドの変更も、すべてのドキュメントのデータを残すときや、フィールドを持つドキュメントが 1 つも無いときは `Reindex` です。フィールドを索引しないオプションへの変更（`Bytes` への型変更など）は、`indexed` を無効にする変更と同じく、すべてのドキュメントのタームとポイントを落とします。これも `Reindex` です。新しいオプションで put したドキュメントも、タームとポイントを持たないためです。

何も捨てないのに `Destructive` になる変更が 1 つあります。`stored: false` のフィールドの `indexed` を有効にする変更です。索引も保存もしない間に書いたドキュメントは、値を何も残していません。インデックスには、それをフィールドを持たないドキュメントと見分ける材料がありません。そのため、この変更は、その前に書いたドキュメントがすべて削除されるか put し直されるまで記録に残ります。`stored` を後から有効にしたフィールドでは、`indexed` を有効にする変更は `Reindex` で、索引も保存もしない間に書いたドキュメントは、やはり見つからないままです。

dry run も同じ分類を返します。捨てる側の変更では、それを確かめるために、インデックスの保存されたドキュメントと、前の commit の後に書いたドキュメントを読みます。捨てるドキュメントが 1 つ見つかった時点で読むのをやめます。それらのドキュメントを残したいときは、変更の前に値を付けて put し直してください。

`Integer`・`Float`・`DateTime`・`Geo` フィールドの `indexed` を無効にする変更は、保存するかどうかにかかわらず、`Reindex` です（[#1868](https://github.com/mosuka/laurus/issues/1868)）。これらのフィールドの範囲検索と geo の検索は、そのフィールドの BKD tree を持たないセグメントでは、保存されたドキュメントを走査します。変更の後に書いたドキュメントにだけ効かせると、BKD tree を持つセグメントと持たないセグメントが混ざり、フィルターを付けた検索や、マージの後の検索が、後者のドキュメントを取りこぼします。再構築は、すべてのセグメントからそのフィールドの BKD tree とタームを消します。保存するフィールドの範囲検索と geo の検索は、その後はすべてのドキュメントを走査します。保存しないフィールドは、はじめから `indexed: false` で作ったときと同じく、どの検索にも当たりません。`Geo3d` フィールドの `indexed` を無効にする変更も、フィールドを作り直します（[#1951](https://github.com/mosuka/laurus/issues/1951)）。`Geo3d` の検索は BKD tree でしか当たりませんが、Boolean クエリでは、より絞り込む句のドキュメントをフィールドの DocValues から確かめることがあり、BKD tree を持つセグメントと持たないセグメントをマージすると、どの BKD tree にも点の無い値を列に書いてしまうためです。

`Reindex` は、前回の `commit()` 以降の削除と更新も保ちます。削除したドキュメントは再構築の後も検索に戻りません（[#1527](https://github.com/mosuka/laurus/issues/1527)）。

`Reindex` は、作り直したセグメントを公開した時点で成功します。その後に再構築の手順が失敗しても、フィールド名付きの警告をログに出すだけで、フィールドは作り直したセグメントを使います（[#1436](https://github.com/mosuka/laurus/issues/1436)、[#1538](https://github.com/mosuka/laurus/issues/1538)）。公開した manifest を永続化するストレージの sync も、その手順に含まれます。sync が失敗したときは、crash で前の manifest が戻る場合に備えて、置き換えられたセグメントのファイルを次にインデックスを開くまで残します（[#1542](https://github.com/mosuka/laurus/issues/1542)）。開くときは、ストレージの sync が成功してからそれらを消します（[#1812](https://github.com/mosuka/laurus/issues/1812)）。

ベクトルフィールドを作り直している間も、検索は動きます。作り直したセグメントがフィールドのセグメントと入れ替わるまで、検索は `Reindex` の前のフィールドを読みます。置き換えられたセグメントのファイルを消すことと、作り直しで落としたドキュメントの削除の印を外すことは、入れ替わった後に行います（[#1543](https://github.com/mosuka/laurus/issues/1543)）。

`Destructive` な変更を適用すると、対象フィールド名がスキーマの `pending_reindex` に記録されます。これは Solr のように「スキーマとインデックスが静かに食い違う」状態を避けるための可視化機構で、`GetSchema` / `laurus get schema` から確認できます。既存データを失ったフィールドが分かるので、必要に応じてドキュメントの再投入で解消してください。

フィールドは、変更の前に書いたドキュメントが残っている間は記録に残ります（[#1890](https://github.com/mosuka/laurus/issues/1890)）。後の `Reindex` では外れません。作り直しは保存された値や元のベクトルからフィールドを作り直しますが、データを失ったドキュメントはそれを持たないためです。変更の前に書いたドキュメントがすべて削除されるか、入れ直されて commit されたとき、またはフィールドを削除したときに外れます。エンジンは、呼び出された `commit`（`CommitPolicy::EveryDocs` による commit も含む）の後、フィールドを作り直す `update_field` の後、エンジンを組み立てるときに確かめます。`CommitPolicy::Interval` の裏の commit では確かめないので、その場合は次のこれらの機会に外れます。

フィールドの記録と、スキーマ永続化フックによるスキーマの保存は、変更がデータを捨てる前に行います（[#1875](https://github.com/mosuka/laurus/issues/1875)）。対象は、生きているドキュメントがフィールドのデータを持つために `Destructive` になる、ベクトルフィールドの変更と lexical と vector の間の変更（[#1902](https://github.com/mosuka/laurus/issues/1902)）、新しいオプションがフィールドを索引し、しかも古いオプションと同じ形では索引しない lexical の作り直しです。そのため、変更の途中でクラッシュしたり保存に失敗したりしても、保存されたスキーマはフィールドを記録しています。このスキーマでは、フィールドのオプションは変更の前のままです。segment を書き直した lexical の変更の後のように、このスキーマではインデックスが開かないとき（[#1873](https://github.com/mosuka/laurus/issues/1873)）は、フィールドを新しいオプションに書き換え、`pending_reindex` の記録は消さずに残してください。この最初の保存に失敗したときは、何も変えずに変更が失敗します。全ドキュメントが保存された値を持つ lexical の作り直しのように、結果として何も捨てなかった変更では、フィールドの記録を元に戻します。データを元のまま残して失敗した手順の後も同じです。何も失っていないフィールドが記録に残ることもあります。変更の途中でクラッシュしたとき、フィールドのデータが消えたかもしれない時点の後でベクトルの作り直しが失敗したとき、終わる前に呼び出しが破棄されたときです。この場合も、ほかのフィールドと同じ条件で外れます。

ベクトルフィールドに登録される embedder は、新しい `embedder` の指定に従います（Issue #1354）。名前を指定すればその embedder が登録され、名前を外せば以前の embedder の登録が解除されて、フィールドは既定の embedder にフォールバックします（既定が `PrecomputedEmbedder` なら、そのフィールドに送ったテキストは拒否されます）。変更の前後どちらでも名前を指定していないフィールドでは、`EngineBuilder::embedder` で直接登録した embedder はそのまま残ります。

`UpdateFieldOptions { dry_run: true, .. }` を指定すると、実際には何も適用せずに分類結果だけを確認できます。

ベクトルフィールドのセグメントの manifest は、ファイルを書いたときの `dimension` と `distance`、セグメントごとのインデックスの種類を記録します。インデックスは、スキーマがフィールドに同じ `dimension` と `distance` を指定し（[#1547](https://github.com/mosuka/laurus/issues/1547)）、種類がセグメントを読めるものであるときだけ開けます。`Hnsw`・`Flat`・`Ivf` は互いのセグメントを読めます。`MultiVector` は自分のセグメントだけを読めます（[#1579](https://github.com/mosuka/laurus/issues/1579)）。これらは、インデックスを開くときのスキーマではなく、`update_field` で変えてください。

- `Hnsw`・`Flat`・`Ivf` の間の変更は `Reindex` です。ほかのベクトルの `Reindex` と同じく、セグメントが持つベクトルから、新しい種類でフィールドを作り直します。ベクトルは、フィールドに `rerank_storage` があればその値、なければ `quantizer` から復元した値です。
- `dimension` か `distance` の変更と、`MultiVector` との間の種類の変更は、新しいオプションでフィールドを空から作り直します。生きているドキュメントがそのフィールドのベクトルを持つ間は `Destructive`、それ以外は `Reindex` です（[#1902](https://github.com/mosuka/laurus/issues/1902)）。

セグメントは、merge かフィールドの作り直しで書き直されるまで、書いたときの種類のままです（quantizer と同じです）。スキーマと違う種類のセグメントは、作り直しとスキーマの保存の間でクラッシュしたときや、インデックスを開くときのスキーマで種類を変えたときに残ります。検索は、そのセグメントを全件走査して正確に調べます。大きなセグメントでは、スキーマが指定するインデックスより遅くなります。laurus は、そうしたフィールドを開くときに警告をログに出します。`schema.toml` で変えてよい項目は、[既存のベクトルフィールドを編集する](../laurus-cli/schema_format.md#既存のベクトルフィールドを編集する)を参照してください。

### 共通の注意事項

`Engine::builder().persist_schema_with(hook)` でスキーマ永続化フックを設定していれば、
`add_field`/`delete_field`/`update_field` と、`Dynamic` でフィールドを追加する put は、返却前に自らそのフックを呼び出してスキーマを永続化します
（`laurus-cli` と `laurus-server` はどちらもこのフックで `schema.toml` を原子的かつ
永続的に置き換えています。[インデックスディレクトリの耐久性](../laurus/persistence.md#インデックスディレクトリの耐久性)を参照）。フックを設定していない場合は、従来どおり返却された `Schema` を
呼び出し側で永続化する必要があります（例: `schema.toml` への書き出し）。

変更したフィールドをフックが保存できないと、呼び出しはそのエラーを返しますが、変更はメモリ上で有効なままです。
変更前に保存したスキーマでインデックスを開くと、変更の後に書いたドキュメントのそのフィールドが失われるか、
インデックスが開けません。そのため、同じエンジンの put・`add_field`・`commit()` は、毎回まずフックを呼び直します。
スキーマを保存できれば処理を続け、できなければ何も書き込まずにフックのエラーを返します
（[#2070](https://github.com/mosuka/laurus/issues/2070)）。その間も、削除と検索、`CommitPolicy` による commit は動きます。
`delete_field` と `update_field` も動き、変更の後にスキーマを保存するので、フックが受け付けないフィールドを削除できます。
ただし、フィールドのデータを捨てうる `update_field` は、変更の前にもスキーマを保存できる必要があります。
`add_field` を送り直すと、スキーマを保存してから、フィールドがすでに存在するというエラーを返します。
`delete_field` の場合は、フィールドが存在しないというエラーです。

フィールドのデータを捨てうる `update_field` は、捨てる前に、フィールドを `pending_reindex` に記録した
スキーマでもう一度フックを呼びます（[フィールドの変更](#フィールドの変更)を参照）。

## スキーマ設計のヒント

1. **Lexical フィールドと Vector フィールドを分離する** — フィールドは Lexical か Vector のいずれかであり、両方にはなりません。ハイブリッド検索には、別々のフィールドを作成してください（例: テキスト用に `body`、ベクトル用に `body_vec`）。

2. **完全一致フィールドには `KeywordAnalyzer` を使用する** — カテゴリ、ステータス、タグフィールドは `PerFieldAnalyzer` 経由で `KeywordAnalyzer` を使用し、トークン化を避けてください。

3. **適切なベクトルインデックスを選択する** — ほとんどの場合は HNSW、小規模データセットには Flat、非常に大規模なデータセットには IVF を使用してください。詳細は [Vector インデクシング](indexing/vector_indexing.md)を参照。

4. **デフォルトフィールドを設定する** — Query DSL を使用する場合、デフォルトフィールドを設定することで、ユーザーは `body:hello` の代わりに `hello` と記述できます。

5. **スキーマジェネレータを使用する** — `laurus create schema` を実行して、手書きの代わりにインタラクティブにスキーマ TOML ファイルを構築できます。詳細は [CLI コマンド](../laurus-cli/commands.md#create-schema)を参照。

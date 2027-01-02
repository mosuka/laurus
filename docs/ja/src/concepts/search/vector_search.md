# Vector 検索

Vector 検索は、意味的類似性によってドキュメントを検索します。キーワードのマッチングではなく、ベクトル空間におけるクエリの意味とドキュメントエンベディングを比較します。

## 基本的な使い方

### Builder API

```rust
use laurus::SearchRequestBuilder;
use laurus::vector::VectorSearchRequestBuilder;

let request = SearchRequestBuilder::new()
    .vector_query(
        VectorSearchRequestBuilder::new()
            .add_text("embedding", "systems programming language")
            .limit(10)
            .build()
    )
    .build();

let results = engine.search(request).await?.results;
```

`add_text()` メソッドはテキストをクエリペイロードとして格納します。検索時に、エンジンが設定されたエンベッダーを使用してテキストをエンベディングし、ベクトルインデックスを検索します。

### Query DSL

```rust
use laurus::vector::VectorQueryParser;

let parser = VectorQueryParser::new(embedder.clone())
    .with_default_field("embedding");

let request = parser.parse(r#"embedding:"systems programming""#).await?;
```

## VectorSearchRequestBuilder

Builder API により、きめ細かな制御が可能です。

```rust
use laurus::vector::VectorSearchRequestBuilder;
use laurus::vector::store::request::QueryVector;

let request = VectorSearchRequestBuilder::new()
    // Text query (will be embedded at search time)
    .add_text("text_vec", "machine learning")

    // Or use a pre-computed vector directly
    .add_vector("embedding", vec![0.1, 0.2, 0.3, /* ... */])

    // Search parameters
    .limit(20)

    .build();
```

### メソッド

| メソッド | 説明 |
| :--- | :--- |
| `add_text(field, text)` | 特定のフィールドに対するテキストクエリを追加（検索時にエンベディング） |
| `add_vector(field, vector)` | 特定のフィールドに対する事前計算済みクエリベクトルを追加（成分はすべて有限で、次元はフィールドと同じ。表の後の説明を参照） |
| `add_vector_with_weight(field, vector, weight)` | 明示的なウェイトを持つ事前計算済みベクトルを追加（ウェイトは有限で `0` 以上。[ウェイト](#ウェイト)を参照。次元はフィールドと同じ） |
| `add_payload(field, payload)` | エンベディング対象の汎用 `DataValue` ペイロードを追加 |
| `add_bytes(field, bytes, mime)` | バイナリペイロードを追加（例: マルチモーダル用の画像バイト） |
| `field(name)` | 検索を特定のフィールドに制限 |
| `fields(names)` | 検索を複数のフィールドに制限 |
| `limit(n)` | 結果の最大件数（デフォルト: 10） |
| `score_mode(VectorScoreMode)` | スコア結合モード（`WeightedSum`、`MaxSim`、`LateInteraction`） |
| `min_score(f32)` | 最小類似度閾値（デフォルト: 0.0）。有限でなければならない（[ウェイト](#ウェイト)を参照） |
| `overfetch(f32)` | オーバーフェッチ係数（デフォルト: 2.0、#675）。各クエリは `ceil(limit × overfetch)` 件の候補を取得し、融合後に `limit` へ切り詰める。`<= 1.0` で無効化 |
| `build()` | `VectorSearchRequest` を構築 |

クエリベクトルの成分は、文書のベクトルと同じく、すべて有限でなければ
なりません。`NaN` や無限大の成分があると、データによらず、フィルタが何も
一致しない場合も、検索は `InvalidArgument`（HTTP 400、gRPC の
`INVALID_ARGUMENT`）で失敗します（Issue #1573）。以前はそのまま検索し、
距離メトリクスによって、結果が 0 件になるか、すべての文書がスコア `0` に
なるか、スコアが大きくなっていました。`QueryPayload` や DSL の句に対して
エンベダーが返したベクトルも、埋め込んだ時点で同じように検査します。HTTP
では、32 ビットの浮動小数点数に収まらない数は無限大になるので、これも
拒否されます。

クエリベクトルは、検索の対象になるすべてのフィールド（クエリベクトルが
指定したフィールドや、リクエストの `fields` が選んだフィールド。
[フィールドルーティング](#フィールドルーティング)を参照）と同じ次元でなければ
なりません。そうでなければ、データによらず、フィールドがベクトルを持たない
場合やフィルタが何も一致しない場合も、検索は `InvalidArgument`（HTTP 400、
gRPC の `INVALID_ARGUMENT`）で失敗します（Issue #1575）。以前は、
フィールドの量子化の方式によって、内部エラー（HTTP 500）になるか、panic
するか、プロセスが落ちていました。エラーにならなかったのは、指定した
フィールドがベクトルを持たないときなど、比べる相手がなかったときだけです。
DSL の句に対してエンベダーが返したベクトルは、DSL を解析した時点で、
フィルタが何も一致しない場合も検査します。`QueryPayload` に対して返した
ベクトルは、埋め込んだ時点で検査します。DSL のクエリと一緒なら DSL を解析
した時点で、そうでなければフィルタの後なので、フィルタが何も一致しない
場合は検査しません。フィールドを指定せず、リクエストにも `fields` がない
クエリベクトルは、同じ次元のフィールドだけを検索するので、検査しません。

## マルチフィールド Vector 検索

単一のリクエストで複数のベクトルフィールドを横断して検索できます。

```rust
let request = VectorSearchRequestBuilder::new()
    .add_text("text_vec", "cute kitten")
    .add_text("image_vec", "fluffy cat")
    .build();
```

各クエリ句はベクトルを生成し、対応するフィールドに対して検索されます。結果は設定されたスコアモードで結合されます。

### スコアモード

| モード | 説明 |
| :--- | :--- |
| `WeightedSum`（デフォルト） | すべてのクエリ句にわたる（類似度 * ウェイト）の合計 |
| `MaxSim` | クエリ句間の最大類似度スコア |
| `LateInteraction` | ベクトルフィールドは 1 文書につき 1 本のベクトルを持つため、現在は `WeightedSum` と同じ。トークン単位（ColBERT 型）の late interaction には [late interaction による再採点](#late-interaction-による再採点rescore)を使う |

### マルチベクトル検索の並列実行

複数のクエリベクトル（複数のフィールドや、スコアモードで結合する複数の
クエリ埋め込みなど）を含むリクエストに対して、Laurus は
[rayon][rayon-crate] を使ってクエリごとの類似度検索を並列に実行します。

動作:

- 並列化は `VectorIndexSearcher::search_batch` トレイトメソッドの
  デフォルト実装内に置かれています。ネイティブビルド（`native` feature が
  デフォルトで有効）では、`queries.len()` が searcher の
  `parallel_threshold`（デフォルト `4`、 searcher 単位で override 可能）
  に達した時点で、HNSW / Flat / IVF のクエリごとの検索が rayon のグローバル
  スレッドプール上で並列実行されます。これを下回るとシリアルループのほうが
  速くなります（rayon のディスパッチオーバーヘッド ~1-2 µs が、単一クエリの
  50-200 µs を上回りやすいため）。
- `wasm32` ターゲットでは rayon が使用できないため、常にシリアルパスを
  通ります。
- 集約（スコアモードによるマージ）と最終ソートはクエリ並列フェーズの後に
  シリアル実行されます。スコアが同点の場合は、距離の近い順、次に `doc_id`
  の昇順で並べるため、rayon のワークスチール順序に依存しない決定的な結果に
  なります。

外部 API（`VectorStore::search`、gRPC の `Search`、REST の
`POST /v1/search`、各言語バインディング）は一切変更されません。並列実行は
完全に内部最適化で、laurus をアップグレードするだけで有効になります。
speedup はホストの利用可能コア数に応じてスケールアップします（4 物理コア /
8 スレッドの HT 有効ラップトップ CPU では、B = 64 クエリ時にスループットが
およそ 2× 向上します。これは物理コア数と HT 共有による上限に近い値です）。

[rayon-crate]: https://docs.rs/rayon

### ブルートフォーススキャンの並列化

Flat と IVF インデックスは、グラフ探索ではなく総当たりの距離スキャンで候補を
ランク付けします。1 つのクエリの候補数が内部しきい値（`2048`）に達すると、
そのスキャンは [rayon][rayon-crate] のグローバルスレッドプールに分散されます。
これを下回るとシリアルループのほうが速くなります（rayon のジョブごとの
ディスパッチ ~1-2 µs が小さなスキャンを上回るため）。

これは上記のクエリ単位の並列化とは直交します。バッチはクエリ間で並列化し、
さらに各大規模クエリは同じプール上で自身のスキャンを並列化します。ワーク
スチールにより全体の並列度はプールサイズに制限されます（OS スレッドの
oversubscription は発生しません）。距離カーネルは副作用を持たないため、結果は
任意の順序で収集された後にソートされ、出力は決定的に保たれます。`wasm32`
（rayon なし）では常にシリアルです。

speedup はホストの物理コア数に応じてスケールし、大きな Flat インデックスや
広い IVF `n_probe` で最大になります。しきい値未満のスキャンは影響を受けません。

### IVF クラスタ選択

距離スキャンの前に、IVF クエリはまず *どの* クラスタをスキャンするかを選びます。
クエリを全セントロイドと照合し、最も近い `n_probe` 個を残します。ベクトルが
入っていないクラスタは除き、`n_probe` に数えません。プローブした
クラスタはこの後にマージされ類似度で再ランク付けされるため、セントロイドの
相対順序は無関係です。したがって最近傍 `n_probe` 個は、`K` 個全体の完全ソート
（`O(K log K)`）ではなく `O(K)` の部分選択（`select_nth_unstable_by`）で取得
します。削減効果はクラスタ数 `K` が大きいほど増え、`K = 2048` ではクエリ
あたりの粗選択ステップを約 18% 短縮しました（Issue #668）。セントロイド
スキャン自体はシリアルのままです。各セントロイドは単一の距離計算であり、
現実的なクラスタ数（`K ≈ √N`）では rayon へのディスパッチが節約分を上回る
ためです。

`n_probe` は、スキャンするクラスタ数の下限です。そのクラスタに検索が求める
件数のドキュメントがなければ、足りるまで次に近いクラスタへ進みます
（Issue #2092）。クラスタにベクトルが 1 件ずつしか入らないような小さい
セグメントでも、求めた件数の結果が返ります。フィルターと削除の数え方は
[filter-aware IVF 検索](#filter-aware-ivf-検索) を参照してください。

### ウェイト

DSL では `^` ブースト構文を使用するか、`QueryVector` の `weight` で各フィールドの寄与度を調整します。

```text
text_vec:"cute kitten"^1.0 image_vec:"fluffy cat"^0.5
```

これは、テキストの類似度が画像の類似度の 2 倍の重みを持つことを意味します。

ウェイトは有限で `0` 以上でなければなりません（`-0.0` は拒否されます）。
それ以外のウェイトでは、データによらず、フィルタが何も一致しない場合も、
検索は `InvalidArgument`（HTTP 400、gRPC の `INVALID_ARGUMENT`）で失敗
します（Issue #1552）。ウェイト `0` のベクトルの hit は、スコアが `0` に
なります。ハイブリッド検索では、それでも融合に加わります。RRF は順位を
付け、`WeightedSum` はスコアがすべて等しいリストを `1.0` に正規化します。
負のウェイトで、あるベクトルから遠い結果を探すことはできません。各クエリ
ベクトルの候補は最も近い文書なので、負のウェイトはその並びを逆にするだけ
です。DSL では、32 ビットの浮動小数点数に収まらない `^` は、どの句も
埋め込む前に拒否されます。gRPC と HTTP では、ウェイト `0` と `-0` は未設定
の意味になり、`1.0` で検索します。proto3 では両者を区別できず、HTTP
ゲートウェイは 32 ビットの浮動小数点数で表せないほど小さい負の数を `-0`
にするためです。上限はありません。非常に大きいウェイトによって、32 ビット
の浮動小数点数の最大値（約 3.4e38）を超えるスコアは、その最大値になります。

vector の `min_score` は、ウェイトを掛ける前の類似度と比べます。メトリクス
ごとの類似度は、[距離メトリクス](#距離メトリクスdistance-metrics)の表のとおり
です。類似度は負にならないので、負の `min_score` は `0` と同じです。有限で
ない `min_score` は `InvalidArgument` で拒否されます。

vector フィールドのスキーマレベルの `base_weight`（Issue #1084）も同様に
機能しますが、クエリ単位の上書きではなくフィールド単位のデフォルト値
である点が異なります。上記のクエリ重みに乗算されるため、`base_weight`
と `^`/`weight` は組み合わさります。どちらも vector 側自体のスコアリング
にしか影響しないため、ハイブリッド検索の lexical-vs-vector のバランス
を変えることはできません。`FusionAlgorithm::RRF` はランクのみを見て元の
スコアを完全に無視しますし、`FusionAlgorithm::WeightedSum` は
`lexical_weight`/`vector_weight` を適用する前に各側を min-max 正規化
するため、フィールド単位の一様なスカラー倍は打ち消されます。両方の
重み付け機構が実際に影響するのは、1 回のクエリで複数の vector フィール
ドを対象にしたときの、フィールド間の相対的な優先度です。

このフィールド単位の加算が行われるのは、クエリが対象フィールドを明示
した場合のみです。フィールド未指定のクエリには参照すべき単一フィール
ドが無いため `base_weight` を適用できず（Issue #1084）、同一次元を持つ
複数フィールドに文書がマッチした場合は、加算ではなくその文書の最も
良くマッチしたフィールドを採用します（Issue #1343。後述の
[フィールドルーティング](#フィールドルーティング) を参照）。

### フィールドルーティング

マルチフィールドスキーマでは、各 vector フィールドが独自の HNSW graph を
持ちます。デフォルトではクエリは全 vector フィールドを検索しますが、指定し
たフィールドのみに限定すると、それ以外のフィールドの graph 探索を完全に
省略できます。

2 つのルーティング入力が、以下の優先順位で尊重されます。

1. **per-query** — `QueryVector.fields`。DSL パーサがクエリ句の指定する
   フィールドからこれを設定するため、`image_vec:"fluffy cat"` は
   `image_vec` のみを検索します。
2. **request-level** — `VectorSearchParams.fields`（セレクタのリスト）:
   - `Exact("image_vec")` — フィールド名の完全一致。
   - `Prefix("image_")` — 指定 prefix で始まる全フィールドに一致
     （インデックスのフィールド名から解決）。

どちらも未指定の場合は、クエリベクトルと同じ次元の全フィールドを検索します
（デフォルト）。フィールドにルーティングされたクエリは、そのフィールドに
vector を持たないドキュメントを返しません。

どちらの入力でルーティングされたフィールドも、クエリベクトルと同じ次元で
なければならず、そうでなければ、データによらず検索は `InvalidArgument` で
失敗します（Issue #1575）。そのため `Prefix` は、ルーティングするクエリ
ベクトルと次元の違うフィールドを選んではいけません。

検索対象の複数フィールドに vector を持つ文書も、返るのは 1 回だけです。
フィールド未指定のクエリの fan-out は、その文書の最も良くマッチした
フィールドに畳み込まれるため（Issue #1343）、`limit`/`top_k` は
`(文書, フィールド)` のペアではなく文書を数えます。これは、フィールドを
明示した複数フィールドクエリ（`fields: [Exact("a"), Exact("b")]`）が
各フィールドのスコアを加算するのとは異なります。詳しくは前述の
[ウェイト](#ウェイト) を参照してください。

## フィルター付き Vector 検索

Lexical フィルターを適用して Vector 検索の結果を絞り込むことができます。

```rust
use laurus::SearchRequestBuilder;
use laurus::lexical::TermQuery;
use laurus::vector::VectorSearchRequestBuilder;

// Vector search with a category filter
let request = SearchRequestBuilder::new()
    .vector_query(
        VectorSearchRequestBuilder::new()
            .add_text("embedding", "machine learning")
            .build()
    )
    .filter_query(Box::new(TermQuery::new("category", "tutorial")))
    .limit(10)
    .build();

let results = engine.search(request).await?.results;
```

フィルタークエリはまず Lexical インデックス上で実行されて許可されるドキュメント ID のセットを特定し、その後 Vector 検索がそれらの ID に制限されます。

### フィルターとセグメント

ベクトルインデックスはドキュメントをセグメントに分けて持ちます。フィルターで残る割合は、
セグメントごとに違うのが普通です。たとえば、日付や新しく追加したドキュメントで絞り込むと、
ほとんどのセグメントには 1 件も残らないことがあります。そこで、フィルターの適用のしかたは
セグメントごとに決めます。判断に使うのは、そのセグメントの最小と最大のドキュメント ID の
間にある、許可されたドキュメントの件数です（Issue #2123）。

- 1 件も無いセグメントは検索しません。
- それ以外の HNSW と IVF のセグメントは、許可セット全体の大きさではなくその件数を、
  graph やクラスタを調べるコストと比べます。件数が少なければ、許可された
  ドキュメントを直接採点します。条件は以下の節で説明します。

### filter-aware HNSW トラバーサル

HNSW フィールドでは、許可 ID セットは検索後に適用するだけでなく、graph 探索
そのものに渡されます。探索中、フロンティアは**すべての**近傍（非マッチの
近傍も含む）を経由して展開されるため、graph 上の非マッチ領域を横断して
マッチに到達できますが、結果セットに入るのはマッチするドキュメントのみです。

これは選択的フィルターで重要になります。単純な post-filter は最近傍の固定
`ef_search` ウィンドウだけを見てマッチしたものを残すため、マッチが希少だと
ウィンドウの外に完全に外れてしまい、到達可能なマッチが存在しても結果が実際
より大幅に少なく（時にはゼロに）なります。filter-aware トラバーサルは、マッチが
`ef_search` 件集まり、それより近い未訪問のノードが無くなるまで探索を続けます。
そのため、フィルター付きの検索も、同じ `ef_search` のフィルターなしの検索と
同じくらい確実に、最も近いマッチを見つけます。

フィルターなしの経路は不変です（フィルターがなければ従来どおりの挙動）。
Flat / IVF フィールドは許可セットを*インライン*で適用します。ドキュメント ID が
セットに含まれない候補は距離カーネルの実行前にスキップされるため、選択的フィルター
では post-filter が払う無駄な距離計算を回避できます。Flat のスキャンはいずれにせよ
網羅的なので recall は変わりません。許可されたドキュメントがセグメントの半分以下なら、
1 件ずつ許可セットに照らす代わりに、許可されたドキュメントだけを順に調べます。IVF の動きは
[filter-aware IVF 検索](#filter-aware-ivf-検索) で説明します。store 側の post-filter は
冗長な安全網として後段で引き続き実行されます。

許可されたドキュメントを直接採点するコストが graph 探索を超えないセグメントでは、
graph 探索を完全にスキップして直接採点します（Issue #2123）。直接スキャンは **exact** なので、
選択的なフィルターでは、近似ではなく真の最近傍マッチが返ります。2 つのコストは、
セグメントのドキュメント数 `N` と、そのうち許可された件数 `A` から見積もります。

- 直接スキャンは、`A` 件のベクトルを読みます。
- graph 探索は、最も近い `ef_search` 件のマッチを見つけるまでに、約
  `2 × ef_search × N / A × (A / ef_search)^(1/4)` 個（最大で `N` 個）のノードを
  訪れます。1 個ごとに、ベクトルを読むほかに、graph のリンクと候補の一覧を扱うのに
  384 バイトを読むのと同じくらいの時間がかかります。
- graph 探索は見積もりより長くなることがあり、そのときは直接スキャンの時間も
  加わります（後述）。そのため、訪れるノードの数を、許可された文書が 4 分の 1 以下なら
  2 倍、4 分の 3 以上なら 1 倍、その間なら `2.5 - 2 × A / N` 倍して比べます。

したがって、許可されたドキュメントが `ef_search` 件以下のセグメントは必ず直接採点になり、
それより多くても直接採点になることがよくあります。たとえば、128 次元のベクトルを 8 ビットで
保存した 10 万件のセグメントでは、上限は `ef_search` が 400 のとき約 41,000 件、50 のとき
約 19,000 件です。許可されたドキュメントがそれより多いセグメントでは、上記の filter-aware
トラバーサルを使います。

許可されたドキュメントがクエリから遠い場合などは、graph 探索が見積もりよりずっと長く
なることがあります。そこで、訪れるノードの数に上限を設けています。上限は、直接スキャンと
同じコストになる数で、少なくとも `16 × ef_search` 個です。上限に達しても、途中の結果は
返しません。続けて、まだ訪れていない許可されたドキュメントを直接採点するので、結果は
exact になります（Issue #2138）。大きなセグメントでは、この場合の時間は、最悪でも、
はじめから直接スキャンしたときの約 2 倍です。product quantization では、圧縮する前の
大きさでベクトルのコストを見積もるので、3 倍以上になることもあります。

そのため大きなセグメントでは、中くらいの割合を許可するフィルターを付けた検索は、
フィルターなしの検索より時間がかかります。128 次元のベクトル 100 万件の 1 セグメントで、
`ef_search` を 400 にして上位 10 件を検索すると、フィルターなしで 0.6 ミリ秒、無作為に選んだ
10〜50% を許可すると 1〜3 ミリ秒、互いに似た 20% を許可すると 5 ミリ秒かかりました。
時間は、セグメントの中で許可されたドキュメントの件数とともに延びます。短くするには、
`ef_search` を下げるか、[時間の上限](../../laurus/engine.md#時間の上限と取り消し)を
設定してください。

#### deletion-aware HNSW トラバーサル

論理削除されたドキュメントはコンパクションまで HNSW graph に残るため
（[削除とコンパクション](../../laurus/deletions.md) を参照）、トラバーサルは
フィルター除外と同じ方法で削除ノードをスキップする必要があります。graph 探索は
単一の admission ルールを適用します。ノードが結果集合に入るのは、フィルターに
マッチし（フィルターがある場合）**かつ** 削除されていない場合のみで、frontier は
連結性を保つために削除ノードも通過します。

これにより削除が蓄積しても recall が正しく保たれます。削除ノードを result heap に
入れてしまうと、固定の `ef_search` スロットを占有して生存ネイバーを押し出し、
最悪の場合は `ef_search` ウィンドウが削除ドキュメントだけで埋まって何も返らなく
なります。トラバーサル中にスキップすれば同じスロットが生存結果で埋まるため、
最近傍のドキュメントを削除しても 10 件のページは満杯のままです。上記の、許可された
ドキュメントの exact スキャンや Flat / IVF のインライン経路も同じ削除チェックを
適用します。

インデックスに削除があれば、上記の見積もりと上限は、フィルターなしの検索にも使います
（Issue #2138）。このときの `A` は、セグメントの中の、削除されていないドキュメントの件数です。
フィルターがあるときも、`A` がこの件数を超えることはありません。そのため、すべての
ドキュメントを登録し直した後のように、ほとんどが削除されているセグメントでは、graph 探索を
行いません。フィルターなしの探索が上限に達するのは、クエリの近くがほとんど削除されている
場合だけです。

セグメントのドキュメント ID に隙間がある場合は、`A` を一部のドキュメントから推定します。
隙間は、merge が削除済みのドキュメントを取り除いたときや、ベクトルフィールドを持たない
ドキュメントがあるときにできます。

高速経路は維持されます。フィルターも削除も無い検索では、トラバーサルは従来の
ループをそのまま実行し、ネイバーごとの admission 用ブックキーピングのコストを
一切払いません。

#### filter-aware IVF 検索

IVF の検索は、返せるドキュメント（フィルターにマッチし、削除されていないもの）だけを
数えます。セグメントでスキャンしたクラスタにあるその数が、求める件数に足りない間は、
次に近いクラスタへ進みます（Issue #2092）。

フィルターが許可するドキュメントが少ないほど、多くのクラスタを調べることになります。
そのため次の 2 つの場合は、クラスタを使わずに、そのセグメントの許可されたドキュメントを
直接採点します。この場合の結果は **exact** です。

- セグメントの中で許可されたドキュメントの件数が、検索が求める候補の件数以下で、
  セグメントのベクトル数以下でもあるとき
- 近い方から `n_probe` 個のクラスタより先で調べたベクトルの数が、セグメントの中で
  許可されたドキュメントの件数の 4 倍か、インデックス全体で許可された件数の、
  少ない方に達したとき

したがって、先へ進むコストは、許可されたドキュメントがすべてクエリから遠い場合でも、
セグメントの大きさではなく、その中で許可されたドキュメントの件数で決まります。

#### 許可セットの表現（Allow-Set Representation）

許可セットは Roaring ビットマップです。ID の範囲に入る件数も、1 件ずつ調べずに数えられます。
lexical 側がマッチ集合を同じ形のビットマップとして既に構築している
（lexical の [フィルタ結果キャッシュ](lexical_search.md#フィルタ結果キャッシュfilter-result-cache)
参照）ため、それを vector 側に**そのまま**渡します。これにより集合はクエリ全体で一度だけ
実体化され、両側で再構築されません。

### 数値範囲によるフィルター

```rust
use laurus::lexical::NumericRangeQuery;
use laurus::lexical::core::field::NumericType;

let request = SearchRequestBuilder::new()
    .vector_query(
        VectorSearchRequestBuilder::new()
            .add_text("embedding", "type systems")
            .build()
    )
    .filter_query(Box::new(NumericRangeQuery::new(
        "year", NumericType::Integer,
        Some(2020.0), Some(2024.0), true, true
    )))
    .limit(10)
    .build();
```

## Late Interaction による再採点（Rescore）

late interaction による再採点（Issue #1345）は、lexical・vector・ハイブリッドの
どの検索でも、上位の候補を ColBERT 型の late interaction で並べ替えます。
各文書は [MultiVector フィールド](../schema_and_fields.md#multivector-フィールド)
にトークンごとのベクトルを持ち、クエリも同じくトークンベクトルの集合です。
文書のスコアは、クエリの各ベクトルについて文書のベクトルの中で最もよく合う
ものとの類似度を求め、それを合計した値（MaxSim）です。

```text
score(q, d) = Σ_i max_j (q_i · d_j)
```

トークン単位で照合するため、文書全体を 1 本の埋め込みにすると平均化されて
失われる細部を拾えます。一方で 1 段目の検索が速度を保ちます。再採点するのは
上位の候補だけなので、MultiVector フィールドに ANN 索引は要りません。

```text
クエリ ─→ 1 段目: lexical / vector / ハイブリッド（通常の検索）
              │ 上位 window_size 件（既定 100）
              ▼
          再採点: MultiVector フィールドに対する MaxSim
              ▼
          offset / limit → 文書を取得
```

MultiVector フィールドにトークン単位の Embedder（[`candle_colbert`](../../laurus-cli/schema_format.md#エンベダー)
など。[CandleColbertEmbedder](../embedding.md#candlecolbertembedder) を参照）が
あれば、文書をテキストのまま取り込め、クエリもテキストで渡せます。

```rust
use laurus::{RescoreOptions, SearchRequestBuilder};

let request = SearchRequestBuilder::new()
    .query_dsl("body:lifetimes body_vec:\"how do lifetimes work\"")
    .rescore(
        RescoreOptions::late_interaction_text("body_colbert", "how do lifetimes work")
            .window_size(100),
    )
    .limit(10)
    .build();
let results = engine.search(request).await?.results;
```

Embedder がない場合は、文書のトークンベクトルを作ったのと同じモデルで、
クエリのトークンベクトルを計算して渡します。

```rust
use laurus::RescoreOptions;
use laurus::vector::Vector;

let query_tokens: Vec<Vector> = colbert_query_vectors("how do lifetimes work");
let rescore = RescoreOptions::late_interaction("body_colbert", query_tokens);
```

再採点は、Rust API のほか、[gRPC](../../laurus-server/grpc_api.md#rescoreparams)、
[HTTP gateway](../../laurus-server/http_gateway.md)、
[MCP の `search` ツール](../../laurus-mcp/tools.md#再採点の例)、
[`laurus search`](../../laurus-cli/commands.md#search)、
[Python](../../laurus-python/api_reference.md#lateinteractionrescore)・
[Ruby](../../laurus-ruby/api_reference.md#lateinteractionrescore)・
[PHP](../../laurus-php/api_reference.md#lateinteractionrescore)・
[Node.js](../../laurus-nodejs/api_reference.md#late-interaction-による再採点rescore)・
[WASM](../../laurus-wasm/api_reference.md#late-interaction-による再採点) の各バインディングでも使えます。

### オプション

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `window_size` | `usize` | `100` | 再採点する 1 段目の上位候補の件数。`1..=10,000` |
| `rescorer` | `Rescorer` | — | `Rescorer::LateInteraction { field, query }`: 対象の MultiVector フィールドとクエリ。クエリはトークンベクトル（`LateInteractionQuery::Vectors`）かテキスト（`LateInteractionQuery::Text`） |

テキストのクエリは、1 段目の検索の前に、フィールドのトークン単位の Embedder が
クエリとして埋め込みます。
[`EngineBuilder::embedding_cache_capacity`](../../laurus/engine.md#クエリembeddingキャッシュ)
を設定していれば、同じクエリ（次のページなど）はキャッシュから返ります。

クエリのベクトルは 1〜1,024 本で、どれもフィールドの次元と一致し、有限値で
なければなりません。オプションが不正な場合、対象が MultiVector フィールドで
ない場合、テキストのクエリが空かフィールドにトークン単位の Embedder がない場合、
フィールドか距離によるソート（`SortField::Score` 以外の `sort_by`）を同時に指定した
場合は、検索を始める前に `LaurusError::InvalidArgument` で失敗します。これらの
ソートはスコアで並べないため、再採点する対象がないからです。

### 並び順とスコア

1. window（1 段目の上位 `window_size` 件）を MaxSim の降順に並べます。
   同点は内部の文書 ID の順にするため、並び順は決定的です。
2. フィールドにトークンベクトルを持たない window 内の候補を、1 段目の順で
   続けます。
3. window の外の候補を、元の順のまま最後に続けます。

再採点した結果の `score` は MaxSim の値になり、それ以外の結果は 1 段目の
スコアのままです。2 種類のスコアは比較できないため、グループはスコアでは
なく位置で並べます。

1 段目は `max(window_size, offset + limit)` 件の候補を取得するため、どの
ページも同じ再採点済みの順位から切り出されます。ページを 1 つずつ取得して
つなげると、1 回で大きなページを取得したときと同じ順位になります。ページが
window の外に及ぶ場合も同じです。window を広げると 1 段目で下位だった文書を
引き上げられますが、コストは window に比例して増えます。1 段目で取得されな
かった文書は、再採点でも拾えません。

### 類似度

クエリのベクトルと文書のベクトルの類似度は内積です。
`DistanceMetric::Cosine`（デフォルト）のフィールドでは、文書のベクトルを
書き込み時に、クエリのベクトルを検索時に L2 正規化するため、各ペアはコサイン
類似度になり、スコアはクエリのベクトルの本数を超えません（圧縮した形式では
丸めの範囲で）。`DistanceMetric::DotProduct` ではベクトルをそのまま使います。

フィールドに保存されたベクトルは圧縮されている場合もあります。
[`storage` オプション](../indexing/vector_indexing.md#multivector-ストレージ)
は、既定の厳密な `F32` の代わりに `F16`、`Int8`、`Binary` でトークン
ベクトルを符号化でき、インデックスを小さくする代わりにスコアの精度を
犠牲にします — `F16` は要素あたり約 2⁻¹¹ の相対誤差、`Int8` の誤差は
ベクトルごとのスケール（`max(abs(vector)) / 127`）で上界が決まり、
`Binary` はフィールドが学習した中心に対して要素あたり 1 bit を保ち、
nDCG@10 が測れるほど下がります。クエリのベクトルは圧縮しません。

### コスト

再採点の計算量は `window_size × クエリのベクトル数 × 文書のベクトル数` 回の
内積です。フィールドの
[`pool_factor`](../indexing/vector_indexing.md#token-pooling) は、これを約
1/factor にします。ネイティブビルドでは候補を [rayon][rayon-crate] のグローバル
スレッドプールで並列に採点し、`wasm32` では 1 件ずつ採点します。目安として、
128 次元のベクトルを 300 本持つ候補 100 件を 32 本のクエリで再採点すると
（約 1 億 2,300 万回の積和）、Apple M4 で 1 回の検索あたり約 1.4 ms、1 スレッド
では約 5.5 ms でした。

64、96、128 次元のベクトル（よく使われる ColBERT 系のモデルの次元）は、
その次元専用の MaxSim のループで採点します。それ以外の次元は、クエリの
ベクトル 1 本に対して文書のベクトル 4 本を 1 パスで採点するループを通り
ます。1 組あたりの命令数は専用のループより多いものの、文書のベクトルを
1 本ずつ採点する場合より 31〜36% 少なくなります。Apple M4 の 1 スレッド
で測ると、1 組あたり 64、96、128 次元で約 54、73、100 命令、100 次元で
約 114 命令でした。スコアはどのループでも同じです。

`Binary` のフィールドは、bit 列から直接採点します。検索はまず、クエリの
ベクトルごとに、行の 1 バイトあたり 256 エントリの表を作ります。表には、
そのバイトの bit パターンごとに、内積へのそのバイトの寄与を入れます。
クエリのベクトル 1 本と文書のベクトル 1 本の組は、展開と `dimension` 回の
積和の代わりに、`ceil(dimension / 8)` 回の表引きで採点できます。表は
クエリのベクトル 1 本あたり `ceil(dimension / 8)` KiB（96 次元のベクトル
32 本で 384 KiB）で、検索ごとに 1 回作ります。表が 4 MiB を超えるクエリは、
`Binary` の候補を展開して採点します。`answerai-colbert-small-v1` で作った
SciFact と NFCorpus のトークンベクトル（96 次元、Apple M4）では、1 組あたり
約 50 命令で、`F32` の約 74 命令、行を先に展開する場合の約 224 命令より
少なくなりました。

## 距離メトリクス（Distance Metrics）

距離メトリクスはスキーマでフィールドごとに設定されます（[Vector インデキシング](../indexing/vector_indexing.md) を参照）。

| メトリクス | 距離 `d`（小さいほど類似） | 類似度スコア（大きいほど類似） |
| :--- | :--- | :--- |
| **Cosine** | 1 - コサイン類似度 | コサイン類似度。負なら `0` |
| **Euclidean** | L2 距離 | `1 / (1 + d)` |
| **Manhattan** | L1 距離 | `1 / (1 + d)` |
| **DotProduct** | 負の内積 | 内積。負なら `0`。上限なし |
| **Angular** | 角度距離 | `1 - d / pi` |

スコアが同じ結果は、距離の近い順に並びます。[Vector スコアリング](../../laurus/scoring.md#vector-スコアリング)を参照してください。

## コード例: 完全な Vector 検索

```rust
use std::sync::Arc;
use laurus::{Document, Engine, Schema, SearchRequestBuilder, PerFieldEmbedder};
use laurus::lexical::TextOption;
use laurus::vector::HnswOption;
use laurus::vector::VectorSearchRequestBuilder;
use laurus::storage::memory::MemoryStorage;

#[tokio::main]
async fn main() -> laurus::Result<()> {
    let storage = Arc::new(MemoryStorage::new(Default::default()));

    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_hnsw_field("text_vec", HnswOption {
            dimension: 384,
            ..Default::default()
        })
        .build();

    // Set up per-field embedder
    let embedder = Arc::new(my_embedder);
    let pfe = PerFieldEmbedder::new(embedder.clone());
    pfe.add_embedder("text_vec", embedder.clone());

    let engine = Engine::builder(storage, schema)
        .embedder(Arc::new(pfe))
        .build()
        .await?;

    // Index documents (text in vector field is auto-embedded)
    engine.add_document("doc-1", Document::builder()
        .add_text("title", "Rust Programming")
        .add_text("text_vec", "Rust is a systems programming language.")
        .build()
    ).await?;
    engine.commit().await?;

    // Search by semantic similarity
    let results = engine.search(
        SearchRequestBuilder::new()
            .vector_query(
                VectorSearchRequestBuilder::new()
                    .add_text("text_vec", "systems language")
                    .build()
            )
            .limit(5)
            .build()
    ).await?.results;

    for r in &results {
        println!("{}: score={:.4}", r.id, r.score);
    }

    Ok(())
}
```

## 次のステップ

- キーワード検索と組み合わせる: [ハイブリッド検索](hybrid_search.md)
- chunk に分けた文書を 1 回ずつ返す: [検索結果のグループ化](result_grouping.md)
- Vector クエリの DSL 構文: [Query DSL](../query_dsl.md)

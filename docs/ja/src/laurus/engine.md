# Engine

`Engine` はLaurusの中心的な型です。Lexicalインデックス、Vectorインデックス、およびドキュメントログを単一の非同期APIで統合します。

## Engine構造体

```rust
pub struct Engine {
    schema: Schema,
    lexical: LexicalStore,
    vector: VectorStore,
    log: Arc<DocumentLog>,
}
```

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `schema` | `Schema` | フィールド定義とルーティングルール |
| `lexical` | `LexicalStore` | キーワード検索用の転置インデックス（Inverted Index） |
| `vector` | `VectorStore` | 類似度検索用のベクトルインデックス |
| `log` | `Arc<DocumentLog>` | クラッシュリカバリとドキュメント保存のためのWrite-Ahead Log |

## EngineBuilder

`EngineBuilder` を使用してEngineを設定・構築します。

```rust
use std::sync::Arc;
use laurus::{Engine, Schema};
use laurus::lexical::TextOption;
use laurus::storage::memory::MemoryStorage;

let storage = Arc::new(MemoryStorage::new(Default::default()));
let schema = Schema::builder()
    .add_text_field("title", TextOption::default())
    .add_text_field("body", TextOption::default())
    .add_default_field("body")
    .build();

let engine = Engine::builder(storage, schema)
    .analyzer(my_analyzer)            // オプション: カスタムテキストAnalyzer
    .embedder(my_embedder)            // オプション: ベクトルEmbedder
    .embedding_cache_capacity(1024)   // オプション: クエリEmbeddingをキャッシュ
    .build()
    .await?;
```

### Builderメソッド

| メソッド | パラメータ | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `analyzer()` | `Arc<dyn Analyzer>` | `StandardAnalyzer` | Lexicalフィールド用のテキスト解析パイプライン |
| `embedder()` | `Arc<dyn Embedder>` | None | Vectorフィールド用のEmbeddingモデル |
| `embedding_cache_capacity()` | `usize` | None（無効） | 最大 N 件のクエリEmbeddingをLRUキャッシュする |
| `wal_sync_policy()` | `WalSyncPolicy` | `PerRecord` | WAL fsync の耐久性（per-record か group commit か） |
| `commit_policy()` | `CommitPolicy` | `Manual` | 自動コミットのタイミング — 例: `EveryDocs(n)` は `n` 件ごとにコミット |
| `query_limits()` | `QueryLimits` | 節 1024、入れ子 30、token 1000、collation の試し 100 | 1 つの検索・suggest の要求の形の上限（[クエリの上限](#クエリの上限) を参照） |
| `query_cache_limits()` | `QueryCacheLimits` | 語 512 MiB、filter 128 MiB | 検索が共有するキャッシュのメモリの上限（[クエリのキャッシュの上限](#クエリのキャッシュの上限) を参照） |
| `build()` | -- | -- | Engineを構築（非同期） |

### クエリEmbeddingキャッシュ

`embedding_cache_capacity(n)` は **クエリ時** のEmbeddingに対するLRU
キャッシュを有効化します（ドキュメント取り込み時のEmbeddingは対象外）。
Vector / hybrid 検索でクエリペイロードをEmbeddingする際、結果を
`(field, embedder 名, payload ハッシュ)` をキーにキャッシュし、以降の同一
クエリで再利用します。DSL パス（例: `content:"cute kitten"`）と事前
Embedding 済みの `Payloads` パスは同じキャッシュを共有します。

これにより、繰り返しクエリのワークロード（オートコンプリート、ダッシュ
ボード更新、A/B 評価など）で、ローカル Embedder のモデル推論やリモート
Embedder のネットワークラウンドトリップを回避できます。デフォルトでは
無効です。識別可能なクエリの working set に応じてメモリを抑える容量を
指定してください。

1 つのクエリ内では、その全 payload を 1 回の `Embedder::embed_batch`
呼び出しでEmbedding します（キャッシュミスのみ、`PerFieldEmbedder` では
field ごとにグルーピング）。これにより、バッチ対応 Embedder ではマルチ
ベクトルクエリでも payload ごとではなく 1 往復で済みます（Issue #671）。

late interaction による再採点のテキストのクエリから作ったトークンベクトルも、
同じ容量の別の LRU にキャッシュします。キーはフィールド、フィールドの
Embedder、役割（クエリか文書か）、クエリのテキストです。別にしているのは、
大きなトークンのエントリが 1 本のベクトルのエントリを追い出さないためです
（Issue #1349）。ベクトルフィールドを追加・削除・作り直すと、フィールド名の
裏の Embedder が変わりうるため、両方のキャッシュを空にします。

### クエリの上限

`query_limits(limits)` は、1 つの検索・suggest の要求の形の上限 `QueryLimits` を
設定します（Issue #1965）。`Engine::search` と `Engine::suggest` は仕事を始める前に
これを確かめ、上限を超えた要求を、`the query has 1500 clauses, more than
max_clause_count (1024)` のように上限を名指す `LaurusError::InvalidArgument` で
断ります。デフォルトは Lucene と Elasticsearch に合わせてあるので、server・CLI・
バインディングは設定しなくても縛られます。server は
[`[index.query_limits]`](../laurus-server/configuration.md#indexquery_limits-セクション)
から設定します。

| フィールド | デフォルト | 縛るもの |
| :--- | :--- | :--- |
| `max_clause_count` | 1024 | 検索の節を合わせた数。語のクエリと filter の葉の節（組み立てた後の数で、2 つのデフォルトフィールドに展開された語は 2、fuzzy・wildcard・prefix の語は 1、span のクエリはその語ごとに 1）と、vector の節・クエリのベクトル 1 つずつ。DSL の vector の節は、埋め込みの前に数えます |
| `max_nested_depth` | 30 | 組み立てた後の、クエリ・filter の合成のクエリの入れ子の深さ。Boolean・`ConstantScoreQuery`（`^=`）・filter を持つ `AdvancedQuery`・ほかの span を持つ span のクエリが、それぞれ 1 段です。クエリ文字列のグループも解析の前に数えます。phrase と range の値の中の `(` は数えず、geo の形の括弧はさらに 2 段まで、`QueryLimits::MAX_NESTED_DEPTH_CEILING`（256、パーサーが安全に再帰できる深さ）を超えることはありません |
| `max_suggest_tokens` | 1000 | suggest の要求のテキストを解析した token の数と、検索のスペル修正が調べる単語の数。suggest の解析は上限の 1 つ先で止めます |
| `max_collation_tries` | 100 | 検索のスペル修正が求められる collation の試しの数（`SpellCorrection::max_collation_tries`）。試しはそれぞれ 1 回の検索になりえます。Solr と Elasticsearch にこの上限はありません |

どのフィールドも `NonZeroUsize` です。

```rust
use std::num::NonZeroUsize;
use laurus::{Engine, QueryLimits};

let engine = Engine::builder(storage, schema)
    .query_limits(QueryLimits {
        max_clause_count: NonZeroUsize::new(4096).unwrap(),
        ..QueryLimits::default()
    })
    .build()
    .await?;
```

fuzzy の語の編集距離も 2 までです。`term~3` や `FuzzyQuery::max_edits(3)` は、
Lucene・Elasticsearch・Solr と同じく断られます。

### クエリのキャッシュの上限

検索は、読んだものと計算したものを残し、次の検索で使い回します。`query_cache_limits(limits)` は、
そのためのメモリの上限 `QueryCacheLimits` を設定します（Issue #2105）。

| フィールド | デフォルト | 縛るもの |
| :--- | :--- | :--- |
| `max_cache_memory` | 512 MiB（536870912） | 検索した語の posting list と統計。[Posting キャッシュ](../concepts/search/lexical_search.md#posting-キャッシュposting-cache)と [Term-info キャッシュ](../concepts/search/lexical_search.md#term-info-キャッシュterm-info-cache) |
| `max_filter_cache_memory` | 128 MiB（134217728） | filter がマッチしたドキュメント。[フィルタ結果キャッシュ](../concepts/search/lexical_search.md#フィルタ結果キャッシュfilter-result-cache) |

どちらもバイト数で、インデックスのセグメントがいくつあっても、インデックス全体の上限です。メモリを
先に確保することはありません。キャッシュは検索のたびに大きくなり、上限に達すると、最後に使われてから
最も長く経ったものから捨てます。`0` にするとキャッシュを使いません。検索で見つかるドキュメントは
同じですが、毎回すべてを読み、計算し直します。

```rust
use laurus::{Engine, QueryCacheLimits};

let engine = Engine::builder(storage, schema)
    .query_cache_limits(QueryCacheLimits {
        max_cache_memory: 1024 * 1024 * 1024,
        ..QueryCacheLimits::default()
    })
    .build()
    .await?;
```

上限は、インデックスではなく Engine の設定です。Engine を開いている間は、commit やスキーマの変更の
後も有効で、インデックスには保存されません。今の値は `engine.query_cache_limits()` で取れます。
サーバーは [`[index.query_cache]`](../laurus-server/configuration.md#indexquery_cache-セクション) で、
`laurus serve` と [`laurus repl`](../laurus-cli/commands.md#repl) はオプションで設定します。

### Buildライフサイクル

`build()` が呼び出されると、以下の処理が実行されます。

```mermaid
sequenceDiagram
    participant User
    participant EngineBuilder
    participant Engine

    User->>EngineBuilder: .build().await
    EngineBuilder->>EngineBuilder: split_schema()
    Note over EngineBuilder: Separate fields into<br/>LexicalIndexConfig<br/>+ VectorIndexConfig
    EngineBuilder->>Engine: Create PrefixedStorage (lexical/, vector/, documents/)
    EngineBuilder->>Engine: Create LexicalStore
    EngineBuilder->>Engine: Create VectorStore
    EngineBuilder->>Engine: Create DocumentLog
    EngineBuilder->>Engine: Recover from WAL
    EngineBuilder-->>User: Engine ready
```

1. **スキーマの分割** -- Lexicalフィールド（Text、Integer、Floatなど）は `LexicalIndexConfig` に、Vectorフィールド（HNSW、Flat、IVF）は `VectorIndexConfig` に分割されます
2. **プレフィックス付きストレージの作成** -- 各コンポーネントに独立した名前空間が割り当てられます（`lexical/`、`vector/`、`documents/`）
3. **ストアの初期化** -- `LexicalStore` と `VectorStore` がそれぞれの設定で作成されます
4. **WALからのリカバリ** -- 前回のセッションでコミットされなかった操作がリプレイされます

## スキーマの分割

Schemaにはlexicalフィールドとvectorフィールドの両方が含まれています。ビルド時に `split_schema()` がこれらを分離します。

```mermaid
graph LR
    S["Schema<br/>title: Text<br/>body: Text<br/>page: Integer<br/>content_vec: HNSW"]

    S --> LC["LexicalIndexConfig<br/>title: TextOption<br/>body: TextOption<br/>page: IntegerOption<br/>_id: KeywordAnalyzer"]

    S --> VC["VectorIndexConfig<br/>content_vec: HnswOption<br/>(dim=384, m=16, ef=200)"]
```

予約フィールド `_id` は、完全一致検索のために `KeywordAnalyzer` を用いて常にLexical設定に追加されます。

putは、`LexicalStore` にはドキュメントのlexicalフィールドと `_id` だけを、`VectorStore` にはvectorフィールドを渡します。スキーマにlexicalフィールドが無いときも同じです（Issue #1634）。`LexicalStore` は、宣言されたフィールドが1つも無い間は受け取ったフィールドをすべて索引付けして格納します。そのためこの変更の前は、スキーマにlexicalフィールドが無いとき（vectorフィールドだけのスキーマや、`delete_field` で最後のlexicalフィールドを削除したスキーマ）、単一ベクトルの値の写しを格納値として持っていました。その頃に書かれたインデックスは、この写しを持ち続けます。検索結果のドキュメントはドキュメントログから取り出すので、この写しを読む処理はありません。写しは、そのドキュメントを置き換えるか削除し、写しを持つセグメントがマージされたときに消えます。

## フィールドごとのディスパッチ

### PerFieldAnalyzer

`PerFieldAnalyzer` が指定された場合、テキスト解析はフィールドごとのAnalyzerにディスパッチされます。

```mermaid
graph LR
    PFA["PerFieldAnalyzer"]
    PFA -->|"title"| KA["KeywordAnalyzer"]
    PFA -->|"body"| SA["StandardAnalyzer"]
    PFA -->|"description"| JA["JapaneseAnalyzer"]
    PFA -->|"_id"| KA2["KeywordAnalyzer<br/>(always)"]
    PFA -->|other fields| DEF["Default Analyzer"]
```

### PerFieldEmbedder

同様に、`PerFieldEmbedder` はフィールドごとのEmbedderにEmbedding処理をルーティングします。

```mermaid
graph LR
    PFE["PerFieldEmbedder"]
    PFE -->|"text_vec"| BERT["CandleBertEmbedder<br/>(384 dim)"]
    PFE -->|"image_vec"| CLIP["CandleClipEmbedder<br/>(512 dim)"]
    PFE -->|other fields| DEF["Default Embedder"]
```

## Engineメソッド

### ドキュメント操作

| メソッド | 説明 |
| :--- | :--- |
| `put_document(id, doc)` | Upsert -- 同じIDのドキュメントが既存の場合は置き換え |
| `add_document(id, doc)` | 追加 -- 新しいチャンクとして追加（複数のチャンクが同一IDを共有可能） |
| `put_documents(docs)` | バッチ Upsert -- `(id, doc)` ペアを順序どおり適用し、WAL fsync はバッチごとに 1 回。ドキュメントの解析は、呼び出したスレッドと、[rayon](https://docs.rs/rayon) のグローバルスレッドプールの最大半分で、先に並列に済ませる |
| `add_documents(docs)` | バッチ追加 -- `put_documents` と同様だが既存チャンクを削除しない |
| `get_documents(id)` | 外部IDによるすべてのドキュメント/チャンクの取得 |
| `delete_documents(id)` | 外部IDによるすべてのドキュメント/チャンクの削除 |
| `commit()` | 保留中の変更をストレージにフラッシュ（ドキュメントが検索可能になる） |
| `recover()` | クラッシュ後にWALをリプレイして未コミット状態を復元 |
| `add_field(name, field_option)` | 稼働中のエンジンにフィールドを動的に追加し、更新後の `Schema` を返す |
| `delete_field(name)` | 稼働中のエンジンからフィールドを動的に削除し、更新後の `Schema` を返す |
| `schema()` | 現在の `Schema` への参照を返す |

### 検索

| メソッド | 説明 |
| :--- | :--- |
| `search(request)` | 統一検索の実行（Lexical、Vector、またはハイブリッド） |
| `search_with(request, &interrupt)` | 時間の上限か取り消しの旗で止まる `search`（[時間の上限と取り消し](#時間の上限と取り消し) を参照） |
| `search_batch(requests)` / `search_batch_with(requests, &interrupt)` | 複数の検索を、埋め込みが済んだ順に 1 つずつ走らせる。`_with` の形は 1 つの interrupt で全部を止める |
| `suggest(request)` / `suggest_with(request, &interrupt)` | field の語からの綴りの候補。`_with` の形は interrupt で止まる |

`search()` メソッドは `SearchRequest` を受け取ります。SearchRequestにはLexicalクエリ、Vectorクエリ、またはその両方を含めることができます。両方が指定された場合、結果は指定された `FusionAlgorithm` で統合されます。

```rust
use laurus::{SearchRequestBuilder, FusionAlgorithm};
use laurus::lexical::TermQuery;
use laurus::lexical::search::searcher::LexicalSearchQuery;

// Lexicalのみの検索
let request = SearchRequestBuilder::new()
    .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new("body", "rust"))))
    .limit(10)
    .build();

// RRFフュージョンによるハイブリッド検索
let request = SearchRequestBuilder::new()
    .lexical_query(lexical_query)
    .vector_query(vector_query)
    .fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 })
    .limit(10)
    .build();

let results = engine.search(request).await?.results;
```

### 時間の上限と取り消し

`search_with`・`search_batch_with`・`suggest_with` は、要求とは別に `Interrupt`
を受け取ります（Issue #1965）。時間の上限、`CancelFlag`、その両方、またはどちらも無し
（`Interrupt::never()`。`search`・`search_batch`・`suggest` はこれを渡す）です。上限に
達するか旗が立つと、仕事は次の確かめで止まり、上限を名指す `LaurusError::DeadlineExceeded`
か、`LaurusError::OperationCancelled` で失敗します。旗を先に見ます。

確かめる場所は、始め、await する埋め込みの後ごと、filter の文書を読む間、field の語を
たどる間（wildcard・prefix・regexp・fuzzy の展開と、綴りの候補）、postings やベクトルを
走査する間（数千の文書・語ごと、数百のベクトルごと）、group の検索の round ごと、再採点する候補ごと、
ページの文書を読む前、highlight する hit ごと、suggest の token ごとです。await している
間の埋め込みは止まりません。止めるには future を drop します。engine が読む時計が進まない
`wasm32` では、時間の上限は 0 のときにだけ届きます。

```rust
use std::time::Duration;
use laurus::{CancelFlag, Interrupt};

let flag = CancelFlag::new();
let interrupt = Interrupt::after(Duration::from_secs(5), "the caller's limit of 5 s")
    .cancelled_by(&flag);
let results = engine.search_with(request, &interrupt).await?.results;
// ほかの場所から止めるには: flag.raise();
```

`laurus serve` は、検索と suggest の呼び出しをすべてこの形で、`server.search_timeout_ms`
の下で走らせます（[サーバー設定](../laurus-server/configuration.md) を参照）。

#### 部分の結果

要求が `allow_partial_results` を設定した検索は、時間の上限に達すると、失敗する代わりに
それまでに集めた hit を返します（Issue #1980）。応答には印が付きます。`partial` が
`true` になり、`partial_reason` が上限と切れた段を名指します（例:
`the request ran past the lexical timeout_ms of 50 ms while scanning postings`）。hit が
切れたときは、`total_hits` は数えた分の `AtLeast` です。旗が立ったときは、これまでどおり
`OperationCancelled` で失敗します。

各段は、調べた範囲での正しい答えか、何も返さないかのどちらかです。

| 切れた段 | 応答が持つもの |
| :--- | :--- |
| 始め、埋め込み、filter | hit なし。`total_hits` は、求めていれば `AtLeast(0)` |
| 語の展開（wildcard・prefix・regexp・fuzzy）、並列の Boolean の問い、点を足し合わせる複数の query vector（1 つの query vector を複数の field で探す場合を含む） | その側の hit なし（途中までの仕事では hit や点が誤るため）。hybrid の検索は、もう一方の側の hit を残す |
| lexical の走査、ベクトルの検索 | 届いた範囲から集めた hit |
| group の検索 | 最後に終えた round の group。最初の round が切れたときは、その round の hit からの group |
| 再採点 | 再採点しない一段目の並びと点 |
| highlight | 切れ目より後の hit には highlight が無い。`total_hits` は変わらない |
| 綴りの訂正 | 検索の hit。検索か候補が切れたときは訂正なし。切れる前に見つかった collation を残し、試しが切れた collation は文書を見つけていたときだけ残す。切れた後は次の試しを始めない |

ページの文書は、上限を過ぎても読みます（ページは `offset + limit` で限られるため）。
`search_batch_with` では、各検索が自分の `allow_partial_results` を読み、自分の印を
持ちます。部分の結果を許さない検索が切れたときは、batch 全体がこれまでどおり失敗します。

### ウォームアップ

`engine.warmup()`（Issue #677）は Vector searcher を事前に準備し、**初回**の
Vector / ハイブリッドクエリが one-time のセットアップコストを払わないようにします。
Engine 構築後、トラフィック処理を始める前に一度呼び出します:

```rust,ignore
let engine = builder.build()?;
engine.warmup()?;   // オプション: 初回クエリの latency を起動時に移す
```

Vector searcher を先行構築・キャッシュし（reader をロード — `InMemory` は
ファイル→メモリ、`Mmap` は参照表のみで、ベクトルの行はマップしたファイルからその場で読む）、
HNSW・Flat・IVF フィールドの `Mmap` モードでは、全セグメントがその場で読む次のデータを
OS page cache に pre-fault します。

- 行（既定の `Scalar8Bit` と `Float16`。HNSW の PQ の符号はメモリに読み込まれる）
- `rerank_storage` を持つフィールドの f32 の rerank sidecar

sidecar は行より先に読みます。page cache に両方が収まらないとき、先に追い出されるのは
最も長く使われていないページなので、それが行ではなく sidecar のページになるようにするためです。
行はどのクエリも読みますが、sidecar は rerank の候補の分しか読みません。
HNSW グラフと IVF の centroid は常に eager にロードされるため、warming が必要なのは
Vector のデータのみです。`warmup()` は複数回呼んでも安全で、lexical のみのワークロードでは
no-op です。

## SearchRequest

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `query` | `SearchQuery` | `Dsl("")` | 検索クエリ仕様（Dsl / Lexical / Vector / Hybrid） |
| `limit` | `usize` | 10 | 返却する最大結果数 |
| `offset` | `usize` | 0 | ページネーションのオフセット |
| `fusion_algorithm` | `Option<FusionAlgorithm>` | None（ハイブリッド時はRRF k=60） | LexicalとVectorの結果を統合する方法 |
| `filter_query` | `Option<Box<dyn Query>>` | None | 両方の検索タイプに適用されるフィルタ |
| `lexical_options` | `LexicalSearchOptions` | デフォルト | Lexical検索の動作パラメータ（ブースト、タイムアウト等） |
| `vector_options` | `VectorSearchOptions` | デフォルト | Vector検索の動作パラメータ（スコアモード等） |
| `rescore` | `Option<RescoreOptions>` | None | 1段目の上位候補を並べ替える再採点（[late interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore)） |
| `group_by` | `Option<GroupBy>` | None | 順位付けした hit のフィールド値によるグループ化。指定すると `limit` と `offset` はグループの数を数える（[検索結果のグループ化](../concepts/search/result_grouping.md)） |
| `distance` | `Option<DistanceFrom>` | None | 各 hit の、ある点からの距離をメートルで返す。どの種類の検索でも使える。`None` なら、距離で並べる `sort_by` の距離を返す（[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)参照） |
| `track_total_hits` | `TrackTotalHits` | `Disabled` | `SearchResponse::total_hits` のために一致をいくつまで数えるか。`Disabled`（数えない）、`UpTo(n)`、`Exact`（[総ヒット数](#総ヒット数)参照） |
| `allow_partial_results` | `bool` | `false` | 時間の上限に達したとき、失敗する代わりに集めた hit を `partial` の印付きで返す（[部分の結果](#部分の結果)参照） |

### 総ヒット数

`Engine::search` は `SearchResponse` を返します。`SearchResponse` は、結果のページ `results` と、リクエストが求めたときは `total_hits` を持ちます。`total_hits` は `TotalHits` で、値 `value` と、`Exact`（正確）か `AtLeast`（下限）かを表す `relation` を持ちます（Issue #1472）。Lucene・Elasticsearch と同じく、数えることにはコストがあります。数えた件数が上限に届くまで、検索は block-max の打ち切りが読み飛ばす文書を読み飛ばせません。そのため、既定では数えません。

| `track_total_hits` | `total_hits` |
| :--- | :--- |
| `Disabled`（既定） | `None` |
| `UpTo(n)` | `n` より少なければ `Exact(件数)`、`n` 以上なら `AtLeast(n)`。`n` は 1 以上で、`UpTo(0)` は `InvalidArgument` で断る |
| `Exact` | `Exact(件数)`。すべての一致を読む |

何を数えるかは検索の種類で決まります。

| 検索 | `total_hits` |
| :--- | :--- |
| lexical | クエリ（と filter）に一致し、lexical の `min_score` 以上の文書。上の規則で数える |
| ベクトル | 検索が順位を付けた hit の数の `AtLeast`。近似の検索には数えるべき一致の集合がない |
| ハイブリッド、`Union` | lexical の総数の値と、合わせた候補の数の大きい方の `AtLeast` |
| ハイブリッド、`Intersection` | 合わせた候補の数の `AtLeast`。ここでは lexical の件数は上限にしかならない |
| `group_by` あり | グループの数ではなく、グループを作る元の検索の文書の数。`limit` が 0 のグループ化でも数える |
| 何にも一致しない filter | `Exact(0)` |
| hit が切れた[部分の結果](#部分の結果)の応答 | 数えた分の `AtLeast`。hit を集める前に切れたときは `AtLeast(0)` |

```rust
use laurus::{SearchRequestBuilder, TotalHitsRelation, TrackTotalHits};

let response = engine
    .search(
        SearchRequestBuilder::new()
            .query_dsl("body:rust")
            .limit(10)
            .track_total_hits(TrackTotalHits::UpTo(10_000))
            .build(),
    )
    .await?;
if let Some(total) = response.total_hits {
    let prefix = if total.relation == TotalHitsRelation::AtLeast { "at least " } else { "" };
    println!("{prefix}{} matches, showing {}", total.value, response.results.len());
}
```

`Engine::search_batch` は、リクエストごとに 1 つの `SearchResponse` を返します。

### LexicalSearchOptions

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field_boosts` | `HashMap<String, f32>` | 空 | フィールドごとのスコア倍率。各倍率は有限で `0` 以上（`-0.0` は拒否）。`0` では一致した文書が lexical スコア `0` で残る（`CombinedFields` のマルチフィールドクエリは今どおり `0` を拒否する） |
| `min_score` | `f32` | 0.0 | 最小スコアしきい値。有限でなければならない。検索は負のブーストを拒否するので、lexical スコアは負にならず、負のしきい値は `0.0` と同じ |
| `timeout_ms` | `Option<u64>` | None | lexical の検索の時間の上限（ミリ秒）。超えると `DeadlineExceeded` で失敗する。部分の結果を求めた検索は、集めたものを返す（[部分の結果](#部分の結果) を参照）。multi-term のクエリを展開する、field の語をたどる繰り返しにも効く |
| `parallel` | `bool` | false | セグメント検索を並列実行するか |
| `sort_by` | `SortField` | `Score` | Lexical結果のソート順。`Score`、フィールドの値（`Field`）、距離（`Distance`）のどれか（[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)参照）。無いフィールド、保存しないフィールド、点やベクトルのフィールドは `InvalidArgument` で失敗する。Vector の部分がある検索はスコアの順なので、`Score` 以外は `InvalidArgument` で失敗する |
| `highlight` | `Option<HighlightOptions>` | None | 検索結果ハイライトの対象フィールドと設定。`None` の場合、各ヒットの `SearchResult::highlights` は空のまま。`SearchRequestBuilder::highlight` / `.highlight_config` で設定する（[ハイライト](./highlighting.md)参照）。Vector-onlyのリクエストでは無視される |

## FusionAlgorithm

| バリアント | 説明 |
| :--- | :--- |
| `RRF { k: f64 }` | Reciprocal Rank Fusion -- ランクベースの結合。スコア = sum(1 / (k + rank))（`rank` は 1 始まり）。比較不可能なスコアの大きさを処理します。`k` は有限で 0 以上でなければなりません。 |
| `WeightedSum { lexical_weight, vector_weight }` | min-maxスコア正規化を用いた加重結合。各重みは [0.0, 1.0] の範囲で、少なくとも一方が 0 より大きくなければなりません。 |

`Engine::search` は、これらの範囲外のブースト、lexical の `min_score`、Fusion のパラメータを、要求がそれを使わない場合でも `InvalidArgument` で拒否します（Issue #1540）。以前は重みを [0.0, 1.0] にクランプしていました。クエリ自体やその中のクエリのブースト（リクエストの field boost を掛けた後の値）が、有限でないか負である場合も、データによらず、フィルタが何も一致しない場合も拒否します（Issue #1550。[ブースト](../concepts/query_dsl.md#ブースト)を参照）。同じく、クエリベクトル、ペイロード、DSL のベクトルの句（`^`）の重みが有限でないか負である場合と、vector の `min_score` が有限でない場合も、データによらず、クエリのベクトルを埋め込む前に拒否します（Issue #1552。[ウェイト](../concepts/search/vector_search.md#ウェイト)を参照）。`NaN` や無限大の成分を持つクエリベクトルもデータによらず拒否し、ペイロードや DSL のベクトルの句に対してエンベダーがそのようなベクトルを返した場合も、埋め込んだ時点で拒否します（Issue #1573。[VectorSearchRequestBuilder](../concepts/search/vector_search.md#vectorsearchrequestbuilder)を参照）。検索の対象のフィールドと次元が違うクエリベクトルも拒否します。リクエストが渡したものと、DSL のベクトルの句を埋め込んだものはデータによらず、ペイロードを埋め込んだものは埋め込んだ時点で拒否します（Issue #1575。[フィールドルーティング](../concepts/search/vector_search.md#フィールドルーティング)を参照）。`tie_breaker` が [0, 1] の外にあるか `NaN` の `MultiFieldQuery` もデータによらず拒否し、32 ビットの符号なし整数に収まらない DSL のフレーズの slop やファジーの最大編集距離も拒否します（Issue #1570。[フレーズクエリ](../concepts/query_dsl.md#フレーズクエリ)と[スコアリング](scoring.md)を参照）。

関連項目: [アーキテクチャ](../architecture.md) -- 高レベルのデータフロー図

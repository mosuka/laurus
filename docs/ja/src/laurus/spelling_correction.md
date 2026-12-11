# スペル修正

Laurus は、インデックスが持つタームから、スペルの修正候補を提案します。`DirectSpellChecker` は 1 つの単語の修正候補を提案します。`Engine::suggest` は、Elasticsearch の term suggester と同じく、文字列の単語ごとに修正候補を提案します。検索は、要求が求めたとき（`SearchRequest::spell_correction`）、クエリの単語を修正して、修正したクエリで検索します。

## インデックスのタームからの修正候補

`DirectSpellChecker` は、Apache Lucene の `DirectSpellChecker` と同じく、インデックスのフィールドが持つタームから、単語の修正候補を提案します。独自の辞書を持たないので、作り直すものはありません。ドキュメントの単語はコミットの後に提案され、削除したドキュメントの単語は、Lucene と同じく、マージで消えるまで数えられます。設定とそのデフォルト、候補のスコア、修正候補の順は、[Lucene との違い](#lucene-との違い)に挙げた点を除いて、Lucene 10.6.0 と同じです。Elasticsearch の term suggester と Solr の `DirectSolrSpellChecker` は Lucene のものの上に作られており、公開している設定のデフォルトも同じです。

```rust
use std::sync::Arc;

use laurus::Document;
use laurus::lexical::store::LexicalStore;
use laurus::lexical::store::config::LexicalIndexConfig;
use laurus::spelling::{DirectSpellChecker, SuggestMode};
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};

let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
let store = LexicalStore::new(storage, LexicalIndexConfig::default())?;
for (id, title) in [(1, "search engine"), (2, "search index")] {
    store.upsert_document(id, Document::builder().add_text("title", title).build())?;
}
store.commit()?;

let checker = DirectSpellChecker::default();
let suggestions =
    store.suggest_similar(&checker, "title", "serch", 5, SuggestMode::WhenNotInIndex)?;
assert_eq!(suggestions[0].string, "search");
assert_eq!(suggestions[0].freq, 2);
```

`LexicalStore::suggest_similar` は検索と同じスナップショットを読むので、ドキュメントの単語はコミットの後に提案されます。`DirectSpellChecker::suggest_similar` は、代わりに任意の `LexicalIndexReader` を受け取ります。単語は、フィールドのインデックスに入った形のタームと比べます。そのため、フィールドと同じ解析を通した単語を渡してください。デフォルトでは、修正器が単語を小文字にします。

### 提案のモード

| モード | 提案する場合 | Lucene | Elasticsearch の `suggest_mode` |
| :--- | :--- | :--- | :--- |
| `WhenNotInIndex`（デフォルト） | フィールドのどのドキュメントも持たない単語にだけ提案する | `SUGGEST_WHEN_NOT_IN_INDEX` | `missing` |
| `MorePopular` | その単語より多くのドキュメントが持つ単語だけを提案する | `SUGGEST_MORE_POPULAR` | `popular` |
| `Always` | ドキュメントが単語を持つかどうかによらず提案する | `SUGGEST_ALWAYS` | `always` |

同じ誤りを含むドキュメントがあると、誤った綴りそのものがインデックスのタームになります。`WhenNotInIndex` は、そうした単語を修正しません。`MorePopular` は、それに近く、より多くのドキュメントが持つ単語を提案します。

### 設定

| メソッド | デフォルト | Lucene | Elasticsearch | 説明 |
| :--- | :--- | :--- | :--- | :--- |
| `with_max_edits` | `2` | `maxEdits` | `max_edits` | 修正候補と単語の編集距離の上限（1 か 2） |
| `with_min_prefix` | `1` | `minPrefix` | `prefix_length` | 修正候補が単語と共有する、先頭のコードポイントの数 |
| `with_max_inspections` | `5` | `maxInspections` | `max_inspections` | 求める修正候補 1 つあたりに残す候補の数 |
| `with_accuracy` | `0.5` | `accuracy` | `accuracy` | 修正候補のスコアの下限 |
| `with_threshold_frequency` | `0` | `thresholdFrequency` | `min_doc_freq` | 1 以上なら、修正候補を持つドキュメントの数が超えるべき整数。1 未満なら、その数が達するべきドキュメントの割合（切り捨て） |
| `with_min_query_length` | `4` | `minQueryLength` | `min_word_length` | 修正候補を提案する単語の、コードポイントで数えた最短の長さ |
| `with_max_query_length` | 上限なし | `maxQueryLength` | — | 修正候補を提案する単語の、コードポイントで数えた最長の長さ |
| `with_max_query_frequency` | `0.01` | `maxQueryFrequency` | `max_term_freq` | 修正候補を提案する単語を持てるドキュメントの数の上限。1 以上なら整数のドキュメントの数、1 未満ならドキュメントの割合（切り上げ） |
| `with_lower_case_terms` | `true` | `lowerCaseTerms` | 常に `false` | 単語を先に小文字にするか |
| `with_comparator` | `NoisyChannel` | `comparator` | `sort` | 修正候補の順。Lucene と Elasticsearch の既定は `Score` |

### 修正候補の選び方

1. 長さの範囲の外の単語には、修正候補を提案しません。`max_query_frequency` が許すより多くのドキュメントが持つ単語と、`WhenNotInIndex` でいずれかのドキュメントが持つ単語にも、提案しません。
2. 候補は、単語から編集距離 1 以内で、先頭の `min_prefix` 個のコードポイント（code point）が単語と同じ、フィールドのタームです。そのうち残る候補が `num_sug × max_inspections` 個より少なければ、編集距離 `max_edits` 以内で、先頭の `max(min_prefix, max_edits − 1)` 個のコードポイントが同じタームを加えます。1 回の編集は、コードポイント 1 つの挿入、削除、置換か、隣り合う 2 つの入れ替えです。
3. 候補のスコアは `1 − 編集距離 ÷ 長さ` で、長さは 2 つの単語のうち短い方のコードポイントの数です。単語そのもの、スコアが `accuracy` 未満の候補、文書頻度が `threshold_frequency` に届かない候補は除きます。`MorePopular` では、文書頻度が単語自身のもの以下の候補も除きます。残りのうち、近いものから `num_sug × max_inspections` 個を残します。
4. 残った候補を並べ、`num_sug` 個に切ります。既定の `NoisyChannel` は、`ln(頻度 + 1) + 編集距離 × ln 0.003` の高いものを先に並べます。文書頻度を単語のありやすさ、編集 1 回ごとの確率 0.003 を誤りのありやすさとみなす並べ方です（「並べ方の比較」を参照）。編集が 1 回少ない単語は、もう一方の文書頻度に 1 を足した値が、自分のものの 1 ÷ 0.003（およそ 333）倍を超えない限り、先に来ます。近い単語を 1 つのドキュメントが持つなら、もう一方には 666 のドキュメントが要ります。`Score` は、スコア、文書頻度の順に、どちらも高いものを先に並べます。`Frequency` は、文書頻度、スコアの順に並べます。`NoisyChannel` で等しい単語は、`Score` と同じ順に並べます。スコアと文書頻度がどちらも等しい単語は、Java が文字列を比べるのと同じく、UTF-16 の符号単位（code unit）の順に並べます。

文書頻度は、セグメントをまたいで合計します。Lucene の `docFreq` と同じく、削除したドキュメントも、マージで消えるまで数えます。

### Lucene との違い

- Lucene は、Levenshtein オートマトンとタームの辞書の共通部分を、オートマトンが受け入れうる次の文字列へ seek して取ります。Laurus は、固定した先頭を共有するタームを順に Levenshtein オートマトンで調べ、オートマトンが拒む接頭辞のタームは、seek せずに前置き圧縮の長さで越えます。固定した先頭の後が 128 文字を超える語は、代わりに動的計画法で調べます。得られる候補は同じです。
- Lucene の `FuzzyTermsEnum` は、残した候補のスコアがどれも、ある編集距離のタームのスコアの上限を超えた時点で、その編集距離のタームを列挙しなくなります。そうしたタームは、残した候補の最低のスコアとの比較で、どのみち除かれます。そのため、これは処理を省くだけの最適化であり、Laurus には入れていません。修正候補が変わらないことは、Lucene のソースを読んで推論したもので、Lucene を動かして確かめてはいません。
- Lucene は、まず編集距離 1 以内のタームを列挙し、残る候補が足りないときだけ `max_edits` 以内を列挙します。どのドキュメントも持たない単語では、たいてい 2 回目の列挙も走ります。そこで Laurus は、そうした単語について、2 つの列挙が同じ先頭を固定し（`min_prefix` が `max_edits − 1` 以上のときで、既定の設定もこれに当たります）、単語が 2^24 バイトより短いとき、`max_edits` 以内で 1 回だけ列挙します。編集距離 1 以内のタームは、それより遠いタームよりスコアが高いか、2 コードポイントの単語では同じスコアでタームの順が先になります。そのため、得られる候補は同じです。
- 既定の順は、Lucene に無い `NoisyChannel` です。Lucene の既定は `Score` です。下の比較で選びました（Issue #1944）。
- 移植したのは、Lucene の内部の編集距離だけです。Elasticsearch の `string_distance` が選ぶ、Lucene のほかの `StringDistance` は移植していません。修正候補の順の比較は、Lucene は任意のものを受け取りますが、Laurus にあるのは、Lucene の組み込みの 2 つと `NoisyChannel` だけです。
- `num_sug` か `max_inspections` が 0 のときは、修正候補を返しません。Lucene はこのとき例外で止まります。

### 並べ方の比較

`laurus/examples/spelling_ranking_eval.rs`（Issue #1944）は、並べ方が正しい綴りを先頭に置く割合を、2 つの誤りの集まりで測ります。Wikipedia の綴りの誤りの一覧と、Webis Query Spelling Corpus 2017（`./scripts/fetch-spelling-eval.sh`）です。索引は MS MARCO の passage の先頭 100 万件です（`./scripts/fetch-msmarco.sh`）。どの並べ方も、既定の設定の修正候補 25 個までという同じ候補を並べます。`Score` と `Frequency` のほかに、Elasticsearch の phrase suggester の 1 語のときのスコア（スコア × `(頻度 + 1) / (文書の数 + 1)`）と、noisy channel のスコア（`ln((頻度 + 1) / (文書の数 + 1)) + 編集距離 × ln p`）も測ります。

正しい綴りを先頭に置いた割合です。評価用の半分（Wikipedia 2,081 組、Webis 1,802 組）のうち、正しい綴りを索引が持つ組について数え、`p` は 0.003 です。

| 集まり | モード | `Score` | `Frequency` | Elasticsearch のスコア | noisy channel |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Wikipedia | `WhenNotInIndex` | 56.6% | 40.4% | 41.9% | 59.1% |
| Wikipedia | `MorePopular` | 82.6% | 60.5% | 62.6% | 85.6% |
| Webis | `WhenNotInIndex` | 22.8% | 14.7% | 15.4% | 24.0% |
| Webis | `MorePopular` | 45.8% | 29.4% | 31.2% | 48.0% |

noisy channel のスコアは、4 つのどれでも `Score` より 1.2〜3.1 ポイント多く、正しい綴りを先頭に置きました。差の 95% の bootstrap の区間は、どれも 0 より上です。この並べ方が、既定の `NoisyChannel` です。利用者が既定の順で 5 個の修正候補を受け取るときは、候補の待ち行列は 25 個になり（比較では 125 個の待ち行列から残した 25 個を並べ替えました）、正しい綴りを先頭に置く割合は 59.2%、85.7%、24.0%、48.1% で、表との差は 0.1 ポイント以内です。`Frequency` や Elasticsearch の 1 語のときのスコアのように頻度で重み付けすると、先頭に置く割合は下がりました。`WhenNotInIndex` では、Webis の組のうち正しい綴りが候補に入るのは 32% だけです。MS MARCO がその誤りの 64% を持ち、このモードは索引にある単語には修正候補を出さないためです。

## 文字列の修正候補

`Engine::suggest` は、Elasticsearch の term suggester と同じく、文字列の単語ごとに、Text フィールドのタームから修正候補を提案します。文字列はフィールドのアナライザー（analyzer）で解析し、トークンごとに `DirectSpellChecker` の修正候補を出します。すべてのトークンを、検索が見るのと同じ、インデックスの 1 つのスナップショット（snapshot）で調べます。サーバーは gRPC の [`Suggest`](../laurus-server/grpc_api.md#suggest) と HTTP ゲートウェイの [`POST /v1/suggest`](../laurus-server/http_gateway.md#スペル修正の候補) で、CLI は [`laurus suggest`](../laurus-cli/commands.md#suggest) で、MCP は [`suggest`](../laurus-mcp/tools.md#suggest) ツールで、[Python](../laurus-python/api_reference.md#スペル修正の候補)・[Node.js](../laurus-nodejs/api_reference.md#スペル修正の候補)・[Ruby](../laurus-ruby/api_reference.md#スペル修正の候補)・[PHP](../laurus-php/api_reference.md#スペル修正の候補)・[WASM](../laurus-wasm/api_reference.md#suggestfield-text-options) のバインディングは索引の `suggest` で、それぞれ下の設定とともに提供します。

```rust
use laurus::storage::memory::MemoryStorageConfig;
use laurus::{
    Document, Engine, FieldOption, Schema, StorageConfig, StorageFactory, SuggestRequest,
    TextOption,
};

let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
let schema = Schema::builder()
    .add_field("title", FieldOption::Text(TextOption::default()))
    .build();
let engine = Engine::new(storage, schema).await?;
for (id, title) in [("1", "search engine"), ("2", "search index")] {
    let doc = Document::builder().add_text("title", title).build();
    engine.put_document(id, doc).await?;
}
engine.commit().await?;

let response = engine.suggest(SuggestRequest::new("title", "serch engne"))?;
let serch = &response.tokens[0];
assert_eq!(
    (serch.token.as_str(), serch.start_offset, serch.end_offset),
    ("serch", 0, 5)
);
assert_eq!(serch.words[0].string, "search");
assert_eq!(response.tokens[1].words[0].string, "engine");
```

### 要求

`SuggestRequest::new(field, text)` にフィールドと文字列を渡します。ほかの設定には、同じ名前の setter があります。

| `SuggestRequest` のフィールド | 既定値 | Elasticsearch | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | — | `field` | タームを修正候補にし、文字列の解析にアナライザーを使う Text フィールド |
| `text` | — | `text` | 修正する文字列 |
| `num_sug` | `5` | `size` | トークンごとの修正候補の最大数。1 以上 |
| `suggest_mode` | `WhenNotInIndex` | `suggest_mode` | トークンが修正候補を受けるとき（[提案のモード](#提案のモード)） |
| `max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`comparator` | `DirectSpellChecker` と同じ | [設定](#設定)を参照 | 同じ名前と既定値の、`DirectSpellChecker` の設定 |

`max_query_length` は `Option` です。既定の `None` は上限を設けず、`.max_query_length(n)` で上限を設けます。設定は `DirectSpellChecker` の setter が確かめます。そのほか、`num_sug` と `max_inspections` は 1 以上、`accuracy`、`threshold_frequency`、`max_query_frequency` は有限でなければなりません。トークンはフィールドのアナライザーで解析済みなので、Elasticsearch と同じく、改めて小文字にはしません。

### 応答

`SuggestResponse::tokens` は、トークンごとに 1 つの `TermSuggestions` を、アナライザーが出した順に持ちます。

| `TermSuggestions` のフィールド | 説明 |
| :--- | :--- |
| `field` | フィールド |
| `token` | 解析後のトークン |
| `start_offset`、`end_offset` | 文字列の中のトークンの位置。UTF-8 のバイトで数え、アナライザーが出した値をそのまま返す。文字列の長さを変える char filter を通ると、文字の境目に落ちるとは限らない |
| `words` | 修正候補。良いものから順に、単語（`string`）、スコア、文書頻度（`freq`）を持つ。修正候補が無いトークンでは空 |

Elasticsearch と同じく、アナライザーが出したトークンは、修正候補が無いものも含めてすべて並べます。同じ位置に積まれたトークンと、ストップワード（stop word）のフィルターが印を付けて残したトークン（`StopFilter::remove_stopped(false)`）も並べます。インデックスがこれらをタームとして持つためです。トークンそのものが修正候補になることはありません。空の文字列や、アナライザーがトークンを出さない文字列では、何も並びません。

### エラー

`Engine::suggest` は、次の場合に `InvalidArgument` を返します。

- スキーマに無いフィールド
- `_id`。タームは文書の ID です
- Text ではないフィールド。タームが解析した単語ではない（数値、日時、点、バイト列）か、タームを持ちません（ベクトルのフィールド）
- `indexed: false` の Text フィールド。タームを持ちません
- `num_sug` か `max_inspections` が 0 の要求、`DirectSpellChecker` が断る設定、有限でない設定

## 検索の中のスペル修正

検索は、要求が `SearchRequest::spell_correction` でスペル修正を求め、見つかったドキュメントが少ないとき、クエリのスペルを修正します。手順は Solr の spell-check コンポーネントと collation に沿っています。

1. 書かれたとおりのクエリで検索します。判定のために、`track_total_hits` の指定によらず、修正のしきい値が求めるところまで一致を正確に数えます。応答には、`track_total_hits` が求める件数を返します。
2. 件数が `suggest_below`（デフォルトでは 10）未満なら、クエリ文字列の各単語をクエリパーサーと同じく解析し、`DirectSpellChecker` が各トークンの修正候補を、そのフィールドのタームから、インデックスの 1 つの snapshot で提案します。
3. 各トークンを最もよい修正候補で置き換え、クエリ文字列から collation を 1 つ作ります。
4. collation で 1 回検索し、ドキュメントが見つかったときだけ残します。書かれたとおりのクエリで見つかったドキュメントが `replace_below`（デフォルトは 0 で、置き換えない）未満なら、応答の検索結果と件数を collation のものにします。そうでなければ、Solr や Elasticsearch と同じくクエリ自身の検索結果を返し、collation を「もしかして」の提案にします。

```rust
use laurus::storage::memory::MemoryStorageConfig;
use laurus::{
    Document, Engine, FieldOption, Schema, SearchRequestBuilder, SpellCorrection,
    StorageConfig, StorageFactory, TextOption,
};

let storage = StorageFactory::create(StorageConfig::Memory(MemoryStorageConfig::default()))?;
let schema = Schema::builder()
    .add_field("title", FieldOption::Text(TextOption::default()))
    .add_default_field("title")
    .build();
let engine = Engine::new(storage, schema).await?;
for (id, title) in [("1", "search engine"), ("2", "search index")] {
    let doc = Document::builder().add_text("title", title).build();
    engine.put_document(id, doc).await?;
}
engine.commit().await?;

let request = SearchRequestBuilder::new()
    .query_dsl("serch engne")
    .spell_correction(SpellCorrection::new().replace_below(1))
    .build();
let response = engine.search(request).await?;
let correction = response.spell_correction.unwrap();
assert_eq!(correction.collation.as_deref(), Some("search engine"));
assert!(correction.replaced);
assert_eq!(response.results.len(), 2);
```

クエリはクエリ文字列でなければなりません。[Query DSL](../concepts/query_dsl.md) の文字列（`SearchQuery::Dsl`、またはベクトルを添えた `DslWithVectors`）か、lexical の `LexicalSearchQuery::Dsl`（単独でも、hybrid のクエリの中でもよい）です。単語はクエリ文字列そのものを lexical の文法で読んで取るので、バイトのオフセットはその文字列のものです。クエリの単純なタームとフレーズを、それぞれのフィールドで調べ、フィールドの無いタームは `field`、それが無ければスキーマの最初のデフォルトのフィールドで調べます。`-` や `NOT` の下のターム、ファジー、ワイルドカード、範囲、地理の値、エスケープを含むタームとフレーズ、索引つきの Text でないフィールドの単語（ベクトルの句など）は調べません。単語の代わりに置くと文法が別の意味に読む修正候補（単純なタームの中の `:` を含むものなど）は、collation に入れません。hybrid のクエリの collation は、ベクトルをそのまま残します。

修正候補の提案と collation の検索は、検索の時間の上限と取り消し（`Engine::search_with` を参照）で止まり、検索は `DeadlineExceeded` か `OperationCancelled` で失敗します。パーサーが読めない collation と、ほかの理由で検索に失敗した collation は、捨ててログに残します。

サーバーは、gRPC の [`Search`](../laurus-server/grpc_api.md#spellcorrectionparams) と `SearchBatch`、HTTP ゲートウェイの [`POST /v1/search`](../laurus-server/http_gateway.md#スペル修正付き検索) と `/v1/search/batch` の `spell_correction` でこの option を受けます。ストリーミングの検索は、修正で見つかったものを返す場所が無いので受けません。MCP は [`search`](../laurus-mcp/tools.md#スペル修正の例) と `search_batch` ツールの `spell_correction` で、CLI は [`laurus search --spell-correction`](../laurus-cli/commands.md#スペル修正) で、[Python](../laurus-python/api_reference.md#スペル修正)、[Node.js](../laurus-nodejs/api_reference.md#スペル修正)、[Ruby](../laurus-ruby/api_reference.md#スペル修正)、[PHP](../laurus-php/api_reference.md#スペル修正)、[WASM](../laurus-wasm/api_reference.md#スペル修正) のバインディングは検索の option で受けます。Node.js と WASM では、キーは camelCase です。どれも下の設定を、同じ名前と既定値で受けます。

### 検索の設定

| `SpellCorrection` のフィールド | デフォルト | Solr | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `None` | スペルチェッカーの `field` | フィールドの無い単語を調べるフィールド。索引つきの Text フィールドでなければならない。`None` ではスキーマの最初のデフォルトのフィールドを使う |
| `suggest_below` | `10` | `spellcheck.maxResultsForSuggest` | 検索の件数がこれ未満のとき、単語が修正候補を得る。hybrid の検索の件数はベクトルの一致も数えるので、ベクトルの部分で十分なドキュメントが見つかった hybrid の検索は修正候補を得ない。Solr は、見つかったドキュメントが `maxResultsForSuggest` 以下のときに求め、設定が無ければ常に求める |
| `replace_below` | `0` | — | 検索の件数がこれ未満で、collation でドキュメントが見つかったとき、応答の検索結果と件数を collation のものにする |
| `num_sug` | `1` | `spellcheck.count` | 単語ごとに返す修正候補の数の上限（1 以上）。collation には最もよいものを使う。`Always` では、インデックスにある単語が、これらの修正候補の前に最初に来る |
| `suggest_mode` | `WhenNotInIndex` | `spellcheck.onlyMorePopular`、`spellcheck.alternativeTermCount` | 単語が修正候補を得る場合。`Always` では、Solr と同じく、インデックスにある単語はそれ自身を最初の修正候補にするので、正しい綴りの単語はそのまま残る |
| `max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`comparator` | `DirectSpellChecker` のもの | スペルチェッカーの設定 | スペルチェッカーの[設定](#設定)。`Engine::suggest` の[要求](#要求)と同じく確かめる。トークンは解析済みなので、小文字への変換は切る |

次の場合、検索は何も検索する前に `InvalidArgument` で失敗します。

- クエリがクエリ文字列でない（クエリのオブジェクト `LexicalSearchQuery::Obj` か、ベクトルのクエリ）。
- `field` が索引つきの Text フィールドでない（[エラー](#エラー)と同じ）。
- `num_sug` か `max_inspections` が 0、またはスペルチェッカーが拒む設定か、有限でない設定。

調べる単語が `QueryLimits::max_suggest_tokens`（デフォルトは 1,000）より多いときも、`InvalidArgument` で失敗します。

### 結果

`SearchResponse::spell_correction` は、要求がスペル修正を求めたときは `SpellCorrectionResult`、そうでなければ `None` です。

| `SpellCorrectionResult` のフィールド | 説明 |
| :--- | :--- |
| `suggestions` | 調べた各単語について、クエリの中の順に、フィールド、解析した形のトークン、クエリ文字列の中のバイトのオフセット、修正候補。検索で十分なドキュメントが見つかり、修正候補を求めなかったときは空 |
| `collation` | 各単語を最もよい修正候補で置き換えたクエリ文字列。文字列が変わり、collation でドキュメントが見つかったときだけ |
| `collation_total_hits` | collation の件数。`track_total_hits` の求めるとおりに数える。求めないときと、collation が無いときは `None`。検索結果を置き換えないときは、collation を 1 件の頁で検索するので、頁の合わせた候補を数える hybrid の検索では、collation そのものの検索が返す件数の下限になる |
| `replaced` | 応答の検索結果と件数が collation のものか |

### Solr との違い

- Laurus は、クエリパーサーの文法そのものでクエリの単語を見つけます。Solr の `SpellingQueryConverter` は正規表現を使います。`-` や `NOT` の下のタームは調べません。クエリが除く単語を修正しても、見つかるドキュメントは増えないためです。
- collation は 1 つだけで、1 回だけ検索して確かめます（Solr の `spellcheck.maxCollations` 1 と `spellcheck.maxCollationTries` 1）。Solr のデフォルトの `spellcheck.maxCollationTries` 0 では、collation を検索せずに返します。
- `replace_below` を設定すると、Laurus は collation の検索結果を返します。Solr は collation を返すだけです。

## 次のステップ

- [Lexical検索](../concepts/search/lexical_search.md) -- クエリタイプを使用した全文検索
- [Query DSL](../concepts/query_dsl.md) -- 人間が読みやすいクエリ構文

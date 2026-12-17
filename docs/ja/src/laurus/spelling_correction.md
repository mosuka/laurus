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
| `with_string_distance` | `Internal` | `distance`（`setDistance`） | `string_distance` | 候補にスコアを付ける距離。`Internal`・`DamerauLevenshtein`・`Levenshtein`・`JaroWinkler`・`NGram` のどれか（「文字列の距離」を参照） |

### 修正候補の選び方

1. 長さの範囲の外の単語には、修正候補を提案しません。`max_query_frequency` が許すより多くのドキュメントが持つ単語と、`WhenNotInIndex` でいずれかのドキュメントが持つ単語にも、提案しません。
2. 候補は、単語から編集距離 1 以内で、先頭の `min_prefix` 個のコードポイント（code point）が単語と同じ、フィールドのタームです。そのうち残る候補が `num_sug × max_inspections` 個より少なければ、編集距離 `max_edits` 以内で、先頭の `max(min_prefix, max_edits − 1)` 個のコードポイントが同じタームを加えます。1 回の編集は、コードポイント 1 つの挿入、削除、置換か、隣り合う 2 つの入れ替えです。
3. 候補のスコアは `string_distance` の距離のものです。既定では `1 − 編集距離 ÷ 長さ` で、長さは 2 つの単語のうち短い方のコードポイントの数です。単語そのもの、スコアが `accuracy` 未満の候補、文書頻度が `threshold_frequency` に届かない候補は除きます。`MorePopular` では、文書頻度が単語自身のもの以下の候補も除きます。残りのうち、スコアの高いものから `num_sug × max_inspections` 個を残します。
4. 残った候補を並べ、`num_sug` 個に切ります。既定の `NoisyChannel` は、`ln(頻度 + 1) + 編集距離 × ln 0.003` の高いものを先に並べます。文書頻度を単語のありやすさ、編集 1 回ごとの確率 0.003 を誤りのありやすさとみなす並べ方です（「並べ方の比較」を参照）。編集が 1 回少ない単語は、もう一方の文書頻度に 1 を足した値が、自分のものの 1 ÷ 0.003（およそ 333）倍を超えない限り、先に来ます。近い単語を 1 つのドキュメントが持つなら、もう一方には 666 のドキュメントが要ります。`Score` は、スコア、文書頻度の順に、どちらも高いものを先に並べます。`Frequency` は、文書頻度、スコアの順に並べます。`NoisyChannel` で等しい単語は、`Score` と同じ順に並べます。スコアと文書頻度がどちらも等しい単語は、Java が文字列を比べるのと同じく、UTF-16 の符号単位（code unit）の順に並べます。

文書頻度は、セグメントをまたいで合計します。Lucene の `docFreq` と同じく、削除したドキュメントも、マージで消えるまで数えます。

### 文字列の距離

`with_string_distance` は、候補にスコアを付ける距離を選びます（Issue #1994）。選べるのは、Lucene の `StringDistance` のうち Elasticsearch の `string_distance` が選ぶもので、名前も同じです。候補そのものは同じで、`max_edits` 以内のタームです。距離が決めるのは各候補のスコアで、`accuracy` との比較、残す候補の選び、`Score` の順はこのスコアに従います。`NoisyChannel` は編集距離で並べるので、距離が変えるのは、残る候補と、等しい単語の順です。

| 距離 | Elasticsearch | Lucene | スコア |
| :--- | :--- | :--- | :--- |
| `Internal`（既定） | `internal` | `DirectSpellChecker.INTERNAL_LEVENSHTEIN` | `1 − 編集距離 ÷ 短い方の長さ`。コードポイントで数え、隣り合う 2 つの入れ替えは 1 回の編集 |
| `DamerauLevenshtein` | `damerau_levenshtein` | `LuceneLevenshteinDistance` | `Internal` と同じ値で、チェッカーは `Internal` のスコアで採点する。Lucene の値が違うのは空のタームに対してだけ |
| `Levenshtein` | `levenshtein` | `LevenshteinDistance` | `1 − 編集距離 ÷ 長い方の長さ`。UTF-16 の符号単位で数え、入れ替えは 2 回の編集 |
| `JaroWinkler` | `jaro_winkler` | `JaroWinklerDistance` | Jaro-Winkler。UTF-16 の符号単位で、一致する単位とその順を見て、類似度 0.7 から共通の接頭辞で上げる |
| `NGram` | `ngram` | `NGramDistance` | Kondrak の位置つきの bigram の距離。UTF-16 の符号単位 |

どれも Lucene と同じく `f32` で計算するので、スコアは Elasticsearch のものと同じです。`Levenshtein`・`JaroWinkler`・`NGram` は、Java の文字列と同じく UTF-16 の符号単位で数えます。絵文字のような基本多言語面（BMP）の外の文字は 2 つと数え、先頭の単位が同じそうした文字 2 つは、2 つの単位のうち 1 つが違います。Jaro-Winkler の閾値 0.7 と n-gram の n の 2 は、Elasticsearch と同じく固定です。それぞれの定義の全体は `StringDistance` の doc にあります。

### Lucene との違い

- Lucene は、Levenshtein オートマトンとタームの辞書の共通部分を、オートマトンが受け入れうる次の文字列へ seek して取ります。Laurus は、固定した先頭を共有するタームを順に Levenshtein オートマトンで調べ、オートマトンが拒む接頭辞のタームは、seek せずに前置き圧縮の長さで越えます。固定した先頭の後が 128 文字を超える語は、代わりに動的計画法で調べます。得られる候補は同じです。
- Lucene の `FuzzyTermsEnum` は、残した候補のスコアがどれも、ある編集距離のタームのスコアの上限を超えた時点で、その編集距離のタームを列挙しなくなります。そうしたタームは、残した候補の最低のスコアとの比較で、どのみち除かれます。そのため、これは処理を省くだけの最適化であり、Laurus には入れていません。修正候補が変わらないことは、Lucene のソースを読んで推論したもので、Lucene を動かして確かめてはいません。
- Lucene は、まず編集距離 1 以内のタームを列挙し、残る候補が足りないときだけ `max_edits` 以内を列挙します。どのドキュメントも持たない単語では、たいてい 2 回目の列挙も走ります。そこで Laurus は、そうした単語について、2 つの列挙が同じ先頭を固定し（`min_prefix` が `max_edits − 1` 以上のときで、既定の設定もこれに当たります）、単語が 2^24 バイトより短いとき、`max_edits` 以内で 1 回だけ列挙します。編集距離 1 以内のタームは、それより遠いタームよりスコアが高いか、2 コードポイントの単語では同じスコアでタームの順が先になります。そのため、得られる候補は同じです。
- 既定の順は、Lucene に無い `NoisyChannel` です。Lucene の既定は `Score` です。下の比較で選びました（Issue #1944）。
- Lucene の `StringDistance` のうち、Laurus にあるのは Elasticsearch の `string_distance` が選ぶものです（「文字列の距離」を参照）。内部のもの以外の距離では、Lucene は、内部のスコアが、残している候補のその距離のスコアの最低以下の候補を読み飛ばします。`DamerauLevenshtein` 以外のどの距離も、候補に内部のスコアより高いスコアを付けうるので（`Levenshtein` は長い方の長さで割るので、挿入や削除の候補で）、Lucene はこのとき、タームの順と `max_inspections` によっては、残した候補よりスコアの高い候補を取りこぼします。たとえば "abcdefgh" に対して "abcdefgg" と "abcdefhg" があり、候補を 1 つ残し、Jaro-Winkler で、"abcdefgg" が先に来るとき、Lucene は "abcdefhg"（0.983）より "abcdefgg"（0.975）を残します。これは Lucene のソースを読んで推論したもので、Lucene を動かして確かめてはいません。Laurus は距離のスコアどうしを比べるので、タームの順によらず、スコアの高い候補を残します。また、上の 1 回の列挙は内部のスコアに頼るので、`Internal` と `DamerauLevenshtein` 以外の距離では、Lucene と同じく 2 回列挙します（Issue #1994）。
- 修正候補の順の比較は、Lucene は任意のものを受け取りますが、Laurus にあるのは、Lucene の組み込みの 2 つと `NoisyChannel` だけです。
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

### 距離の比較

同じ道具に `--distance` を付けると、ほかの[文字列の距離](#文字列の距離)で候補にスコアを付け、呼び出し側が受け取る 5 つの修正候補を、同じ組について内部の距離のものと比べます（Issue #1994）。評価用の半分で、索引が修正を持つ組のうち、修正が先頭に来た割合と、`Internal` との差（ポイント、95% の bootstrap の区間）は次のとおりです。

| データ | モード | 並べ方 | `Internal` | `Levenshtein` | `JaroWinkler` | `NGram` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Wikipedia | `WhenNotInIndex` | `Score` | 56.6% | −3.1 [−4.4, −1.8] | −15.1 [−17.0, −13.2] | −11.6 [−13.0, −9.9] |
| Wikipedia | `MorePopular` | `Score` | 82.6% | −4.4 [−6.0, −2.8] | −21.3 [−23.5, −19.1] | −17.0 [−18.9, −15.3] |
| Webis | `WhenNotInIndex` | `Score` | 22.9% | −1.0 [−2.4, +0.3] | −6.7 [−8.3, −5.2] | −8.5 [−9.8, −7.1] |
| Webis | `MorePopular` | `Score` | 45.9% | +0.0 [−1.9, +1.7] | −7.9 [−10.3, −5.9] | −14.0 [−16.0, −12.1] |
| Wikipedia | `WhenNotInIndex` | `NoisyChannel` | 59.2% | −0.2 [−0.4, −0.0] | +0.0 [−0.1, +0.1] | −0.2 [−0.5, −0.0] |
| Wikipedia | `MorePopular` | `NoisyChannel` | 85.7% | −0.2 [−0.4, −0.0] | +0.0 [−0.1, +0.1] | −0.2 [−0.5, −0.0] |
| Webis | `WhenNotInIndex` | `NoisyChannel` | 24.0% | −0.1 [−0.3, +0.2] | −0.2 [−0.5, +0.1] | −0.1 [−0.3, +0.1] |
| Webis | `MorePopular` | `NoisyChannel` | 48.1% | +0.0 [−0.2, +0.3] | −0.1 [−0.4, +0.2] | −0.2 [−0.5, +0.1] |

`DamerauLevenshtein` は、どの行でも `Internal` と同じ修正候補を返しました。`Score` で並べると、Jaro-Winkler と n-gram は内部の距離より修正を先頭に置くことが少なく、7〜21 ポイント下がります。この 2 つは、2 つの単語の間の編集の数ではなく、共有する文字（Jaro-Winkler では共通の接頭辞も）で採点します。`Levenshtein` は Wikipedia で 3〜4 ポイント下がり、Webis では区間が 0 と区別できる差はありません。`NoisyChannel` は編集の数と文書頻度で並べるので、距離が変えるのは残る候補と等しい単語の順だけで、どの距離も 0.2 ポイントを超えては動きません。既定は `Internal` のままです。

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
| `max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`comparator`、`string_distance` | `DirectSpellChecker` と同じ | [設定](#設定)を参照 | 同じ名前と既定値の、`DirectSpellChecker` の設定 |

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

## 句の修正候補

`Engine::suggest_phrase` は、Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を提案します（Issue #2004）。単語ごとの候補は、[`Engine::suggest`](#文字列の修正候補) と同じくフィールドのタームから取ります。そのうえで、候補の組み合わせのすべてに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、距離の同じ 2 つの候補のうち、次の単語に合うほうが選ばれます。「atomc bomb」には「atomic bomb」を返します。単語だけを見れば、頻度の高い「atoms」が選ばれるところです。サーバーは gRPC の [`SuggestPhrase`](../laurus-server/grpc_api.md#suggestphrase) と HTTP ゲートウェイの [`POST /v1/suggest_phrase`](../laurus-server/http_gateway.md#句の修正候補) で、CLI は [`laurus suggest-phrase`](../laurus-cli/commands.md#suggest-phrase) で、MCP は [`suggest_phrase`](../laurus-mcp/tools.md#suggest_phrase) ツールで、[Python](../laurus-python/api_reference.md#句の修正候補)・[Node.js](../laurus-nodejs/api_reference.md#句の修正候補)・[Ruby](../laurus-ruby/api_reference.md#句の修正候補)・[PHP](../laurus-php/api_reference.md#句の修正候補)・[WASM](../laurus-wasm/api_reference.md#suggestphrasefield-text-options) のバインディングは索引の `suggest_phrase`（Node.js・PHP・WASM では `suggestPhrase`）で、それぞれ[句の要求](#句の要求)の設定とともに提供します。

フィールドは、unigram も出す [`shingle`](../laurus-cli/schema_format.md#トークンフィルタ) フィルターで解析します。こうすると、フィールドのタームが、単語と、2〜3 語の並びを、その頻度とともに持ちます。laurus には `copy_to` が無いので、同じ文字列をこのフィールドにもう一度入れます。

```toml
[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "shingle", min_shingle_size = 2, max_shingle_size = 3 },
]

[fields.title.Text]

[fields.title_shingles.Text]
analyzer = "shingles"
```

```rust
use laurus::{PhraseSuggestRequest, SuggestMode};

let request = PhraseSuggestRequest::new("title_shingles", "noble prize")
    .suggest_mode(SuggestMode::Always)
    .highlight("<em>", "</em>");
let response = engine.suggest_phrase(request)?;
assert_eq!(response.suggestions[0].text, "nobel prize");
assert_eq!(
    response.suggestions[0].highlighted.as_deref(),
    Some("<em>nobel</em> prize")
);
```

### 句の点の付け方

文字列はフィールドのアナライザーで解析します。shingle のトークンと、ほかのトークンに積まれたトークンは除き、1 つの位置に 1 つの単語を置きます。単語の候補は、その単語自身と、`DirectSpellChecker` が出す修正候補です。ただし、`separator` を含む修正候補（フィールドの shingle）は除きます。修正候補は、Elasticsearch と同じく、類似度とフィールドの中の候補の割合の積が大きい順に `max(size, 5)` 個まで残します。位置ごとに 1 つずつ候補を選んだ組み合わせの点は `exp(Σ log10(channel × P))` です。

- **channel:** 元の単語を残すと `real_word_error_likelihood`、候補に変えると単語との類似度（`DirectSpellChecker` の `string_distance`）。
- **言語モデル（language model）:** `P` は、前の位置で選んだ単語の後に候補が続く確率で、フィールドのタームの出現の総数から出します。最初の位置か gram size が 1 なら unigram、2 番目の位置か gram size が 2 なら bigram、それ以外は trigram の確率です。unigram の確率は `(1 + f(w)) / (V + N)` です。`V` はフィールドのタームの出現の総数、`N` はタームの種類の数で、laurus は segment ごとに保存します（Issue #2004）。segment が複数あるときは、Elasticsearch と同じく、`N` に文書の数を使います。タームの種類の数は segment をまたいで足し合わせられないためです。そのため、同じ修正候補でも、merge の前と後で点が変わります。
- **平滑化（smoothing）:** stupid backoff（既定、discount 0.4）は、フィールドにある bigram にはその頻度を先頭の単語の頻度で割った値を、trigram には後ろの 2 語の頻度で割った値を（Elasticsearch と同じ）、無い n-gram には 1 つ下の次数の確率の 0.4 倍を与えます。Laplace（alpha 0.5）は、すべての頻度に alpha を足します。trigram は、ここでも後ろの 2 語の頻度で割ります。linear interpolation は、和が 1 の lambda で 3 つの次数を重み付けします。

変える単語が `max_errors` 個までの組み合わせをすべて調べ、元の文字列の点の `confidence` 倍を上回るものを、点の高い順に返します。Elasticsearch と同じく、探索が 10,000,000 手を超えるとエラーで止め、`max_errors` か `token_limit` を下げるよう求めます。

### 句の要求

| `PhraseSuggestRequest` のフィールド | 既定値 | Elasticsearch | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | — | `field` | shingle の Text フィールド。タームが候補と n-gram になる |
| `text` | — | `text` | 修正する文字列 |
| `size` | `5` | `size` | 修正候補の最大数。1〜100 |
| `gram_size` | フィールドの shingle フィルターの `max_shingle_size`。無ければ `1` | `gram_size` | 点を付ける n-gram の最大の長さ。laurus はスキーマのフィールドのアナライザーから読む |
| `real_word_error_likelihood` | `0.95` | `real_word_error_likelihood` | 元の単語を残したときの channel の点。0 より大きい |
| `confidence` | `1.0` | `confidence` | 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。`0` なら点にかかわらず良いものを返す |
| `max_errors` | `0.5` | `max_errors` | 変える単語の最大数。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1。Elasticsearch の docs は 1.0、コードは 0.5 |
| `separator` | `" "` | `separator` | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。laurus はスキーマから読まない |
| `token_limit` | `10` | `token_limit` | 単語がこの数以上の文字列には修正候補を返さない。1〜1000 |
| `smoothing` | stupid backoff、0.4 | `smoothing` | `Smoothing::StupidBackoff { discount }`、`Laplace { alpha }`、`LinearInterpolation { trigram_lambda, bigram_lambda, unigram_lambda }` |
| `highlight` | なし | `highlight` | `.highlight(pre_tag, post_tag)` で、変えた単語の連なりごとに囲む |
| `num_sug` | `5` | direct generator の `size` | 単語ごとの候補の最大数 |
| `suggest_mode` | `WhenNotInIndex` | `suggest_mode`（`missing`） | 単語が候補を受けるとき。`WhenNotInIndex` では、フィールドにある単語は候補を受けないので、実在する単語の誤り（「nobel」のつもりの「noble」）を直すには `Always` が要る |
| `comparator` | `Score` | `sort`（`score`） | 有望な候補を残す前の、単語の候補の並べ方 |
| `readings` | `false` | — | 各単語に、その単語と同じ読みのフィールドの語も候補に出す（[読みの候補](#読みの候補)）。フィールドが読みを記録していなければならない |
| `max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`string_distance` | `DirectSpellChecker` と同じ | direct generator の設定 | [設定](#設定)を参照。`min_query_length` は Elasticsearch の `min_word_length`、`threshold_frequency` は `min_doc_freq`、`max_query_frequency` は `max_term_freq` |

### 句の応答

`PhraseSuggestResponse::suggestions` は、修正候補を良いものから順に持ちます。点が同じなら、文字列が前に並ぶものが先です。`PhraseSuggestion` は、`text`（解析した単語を空白でつないだもの）、`highlighted`（要求したとき）、`score` を持ちます。単語の無い文字列、単語が `token_limit` 以上の文字列、タームの無いフィールドでは、何も返しません。

`Engine::suggest_phrase` は、次の場合に `InvalidArgument` を返します。`Engine::suggest` が断るフィールド（[エラー](#エラー)）、`size` が 1〜100 の外、`num_sug`・`gram_size` が 0、`token_limit` が 1〜1000 の外、`real_word_error_likelihood` か `max_errors` が有限で 0 より大きい値でない、`confidence` が有限で 0 以上の値でない、空の `separator`、平滑化か `DirectSpellChecker` が断る設定、読みを記録していないフィールドでの `readings`、エンジンの `max_suggest_tokens` より多い単語、10,000,000 手を超える探索です。

### Elasticsearch との違い

- 候補を作るのは 1 つで、修正候補を出すフィールドそのものから作ります。`direct_generator` の並び、`pre_filter`、`post_filter` はありません。アナライザーが積んだ同義語は除きます。Elasticsearch は候補に加えます。
- `separator` を含むターム（shingle）は、単語の候補にしません。単語は 1 つの位置だからです。Elasticsearch の候補の生成は、shingle も含めて、フィールドのすべてのタームから取ります。
- `collate` はありません。[検索の中のスペル修正](#検索の中のスペル修正)が、修正した文字列ですでに検索します。
- 同じ読みの語を出す `readings`（[読みの候補](#読みの候補)）は laurus 独自のものです。Elasticsearch にはありません。
- `MorePopular` の候補は、[提案のモード](#提案のモード)のとおり、単語より多くの文書が持つものです。単語の文書頻度とともに大きくなる Elasticsearch の追加のしきい値はありません。
- linear interpolation は、trigram を文字列の順で引きます。Elasticsearch は逆の順でつなぐので、shingle のフィールドにはまず見つかりません。
- shard はありません。統計はインデックス全体のもので、shard ごとの修正候補を統合する処理もありません。

### 修正の見つかる割合

`spelling_ranking_eval --phrase` は、Webis のクエリのうち、2 単語以上で、修正後の単語の数が同じもの（各単語を置き換えるか残す）を使います（アナライザーを通して 4,983 件）。MS MARCO の先頭 100 万件の文章を、2〜3 語の shingle で解析した 1 つのフィールドに入れ、先頭の修正候補が正解と一致する割合を、検索のスペル修正が最初に試す collation（単語ごとの最良の修正候補）と比べます。collation は、同じ文章を standard アナライザーで解析したフィールドから取ります。括弧の中は 95% の区間です。

| クエリ | 最初の collation | `suggest_phrase`、`WhenNotInIndex` | `suggest_phrase`、`Always` |
| :--- | ---: | ---: | ---: |
| すべて（4,983 件） | 16.3% [15.3, 17.4] | 17.2% [16.1, 18.2] | 30.6% [29.3, 31.8] |
| 直せるもの（4,584 件） | 17.7% [16.6, 18.8] | 18.6% [17.5, 19.7] | 33.1% [31.8, 34.4] |

直せるクエリとは、正解のどれかの単語をすべて shingle のフィールドが持つものです。`Always` の phrase suggester は、最初の collation より 14.3 ポイント多く正解を見つけました（95% の区間は [12.9, 15.7]）。これらの誤りの多くは実在する単語で、次の単語で見分けられます。`WhenNotInIndex` では 0.9 ポイント多く見つけました（[0.3, 1.5]）。1 回の呼び出しは、`WhenNotInIndex` で 20 µs（中央値）、`Always` で 30 ms（90 パーセンタイルは 56 ms、最大 129 ms）でした。evo-x2（AMD Ryzen AI Max+ 395）の 1 スレッドで 2 回測り、中央値と 90 パーセンタイルの 2 回の差は 1 ms 以内でした。load average は 2.2〜4.7 で、ほかのビルドは動いていません。文章を 2 万件にすると、phrase suggester は最初の collation より低くなりました（`WhenNotInIndex` で 21.5%、`Always` で 14.1%、最初の collation は 25.3%）。n-gram が疎すぎるためです。

shingle のフィールドは大きくなります。100 万件の文章では、このフィールドを加えたインデックスは 5.7 倍の大きさ（0.7 GB に対して 4.2 GB）で、作るのに 10.6 倍の時間がかかりました（Issue #2004 の Phase 0）。2 語の shingle のフィールドや、文書の一部だけを入れたフィールドなら、費用は小さくなります。

## 検索の中のスペル修正

検索は、要求が `SearchRequest::spell_correction` でスペル修正を求め、見つかったドキュメントが少ないとき、クエリのスペルを修正します。手順は Solr の spell-check コンポーネントと collation に沿っています。

1. 書かれたとおりのクエリで検索します。判定のために、`track_total_hits` の指定によらず、修正のしきい値が求めるところまで一致を正確に数えます。応答には、`track_total_hits` が求める件数を返します。
2. 件数が `suggest_below`（デフォルトでは 10）未満なら、クエリ文字列の各単語をクエリパーサーと同じく解析し、`DirectSpellChecker` が各トークンの修正候補を、そのフィールドのタームから、インデックスの 1 つの snapshot で提案します。
3. トークンを修正候補で置き換え、クエリ文字列から collation を作ります。まず各トークンの最もよい修正候補で、次に修正候補のほかの組み合わせで、よい順に作ります（[試す collation](#試す-collation) を参照）。
4. collation をその順に、`max_collation_tries` 個まで検索し、`max_collations` 個がドキュメントを見つけたところで止めます。ドキュメントが見つからない collation は捨てます。書かれたとおりのクエリで見つかったドキュメントが `replace_below`（デフォルトは 0 で、置き換えない）未満なら、応答の検索結果と件数を、最初に見つかった collation のものにします。そうでなければ、Solr や Elasticsearch と同じくクエリ自身の検索結果を返し、collation を「もしかして」の提案にします。

デフォルトの `max_collations` 1 と `max_collation_tries` 1 では、各トークンの最もよい修正候補で作った collation を 1 つだけ、1 回検索します。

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
assert_eq!(correction.collations[0].query, "search engine");
assert!(correction.replaced);
assert_eq!(response.results.len(), 2);
```

クエリはクエリ文字列でなければなりません。[Query DSL](../concepts/query_dsl.md) の文字列（`SearchQuery::Dsl`、またはベクトルを添えた `DslWithVectors`）か、lexical の `LexicalSearchQuery::Dsl`（単独でも、hybrid のクエリの中でもよい）です。単語はクエリ文字列そのものを lexical の文法で読んで取るので、バイトのオフセットはその文字列のものです。クエリの単純なタームとフレーズを、それぞれのフィールドで調べ、フィールドの無いタームは `field`、それが無ければスキーマの最初のデフォルトのフィールドで調べます。`-` や `NOT` の下のターム、ファジー、ワイルドカード、範囲、地理の値、エスケープを含むタームとフレーズ、索引つきの Text でないフィールドの単語（ベクトルの句など）は調べません。単語の代わりに置くと文法が別の意味に読む修正候補（単純なタームの中の `:` を含むものなど）は、単語の代わりに置かず、その単語の次の修正候補を置きます。hybrid のクエリの collation は、ベクトルをそのまま残します。

修正候補の提案と collation の試しは、検索の時間の上限と取り消し（`Engine::search_with` を参照）で止まり、検索は `DeadlineExceeded` か `OperationCancelled` で失敗します。部分の結果を許す検索は、代わりに見つけたものを残し、切れた後は次の collation を試しません（[部分の結果](engine.md#部分の結果) を参照）。パーサーが読めない collation と、ほかの理由で検索に失敗した collation は、捨ててログに残し、試しを 1 回使います。

### 試す collation

collation は、各トークンについて、その場所に置ける修正候補のうち、`comparator` の順に並んだものから 1 つを選びます。`Always` では、インデックスにある単語はそれ自身を最初の修正候補にするので、それを選ぶとその単語が残ります。組み合わせの順位は、Solr と同じく、選んだ修正候補のその並びの中の位置（最もよいものを 0 とする）の和です。各トークンの最もよい修正候補の組み合わせが 0、1 つのトークンだけを 2 番目の修正候補にした組み合わせが 1 です。順位が同じ 2 つの組み合わせでは、前のトークンがよりよい修正候補を保つほうが先です。組み合わせはよい順に取り出し、残りを数え上げないので、考える組み合わせの数に上限は要りません。

取り出した組み合わせは、どれも `max_collation_tries` の試しを 1 回使います。クエリ文字列を変えない組み合わせ（`Always` では、各トークンがそれ自身を選んだもの）と、前に取り出したものと同じ文字列になる組み合わせ（間に空白の無い隣り合うトークンは、1 つの文字列を 2 通りに綴りうる）は、検索しません。ほかの組み合わせは 1 件だけを求めて検索し、一致を `track_total_hits` の求めるとおりに、ただし少なくとも 1 件まで数えます。要求がどのページを求めても、ドキュメントを見つけた collation を残すためです。検索結果をまだ置き換えうる間は、代わりに要求の設定で検索し、最初に見つかった collation の検索がそのまま検索結果になるようにします。`max_collations` 個の collation がドキュメントを見つけたところで、試しを止めます。

2 つの部分の結果を合わせる hybrid のクエリ（`HybridMode::Union`、デフォルト）の collation は、単語の部分（lexical の部分）だけで試します。ベクトルの部分は、単語によらずドキュメントを見つけるためです。単語でドキュメントが見つからない collation は捨て、collation の件数は単語の部分の件数です。試しでは何も埋め込みません。最初に見つかった collation は、検索結果を置き換えうるとき、hybrid のクエリとしてもう 1 回検索し、ベクトルの句をもう一度埋め込みます。その検索でもドキュメントが見つかったときだけ検索結果を置き換えます。見つからないのは、その検索が切れたときだけです。2 つの部分の両方が見つけたものだけを返す hybrid のクエリ（`HybridMode::Intersection`。クエリ文字列のベクトルの句の前の `+` でこうなる）は、単語が見つけるドキュメントしか見つけないので、その collation は hybrid のクエリとして試し、試しごとにベクトルの句を埋め込みます。

組み合わせを増やすには、トークンに 2 つ以上の修正候補が要ります。`Always` でなく `num_sug` が 1 なら、組み合わせは 1 つです。試しはそれぞれ 1 回の検索なので、エンジンは要求が求められる試しの数を `QueryLimits::max_collation_tries`（デフォルトは 100。[クエリの上限](engine.md#クエリの上限) を参照）で抑えます。

サーバーは、gRPC の [`Search`](../laurus-server/grpc_api.md#spellcorrectionparams) と `SearchBatch`、HTTP ゲートウェイの [`POST /v1/search`](../laurus-server/http_gateway.md#スペル修正付き検索) と `/v1/search/batch` の `spell_correction` でこの option を受けます。ストリーミングの検索は、修正で見つかったものを返す場所が無いので受けません。MCP は [`search`](../laurus-mcp/tools.md#スペル修正の例) と `search_batch` ツールの `spell_correction` で、CLI は [`laurus search --spell-correction`](../laurus-cli/commands.md#スペル修正) で、[Python](../laurus-python/api_reference.md#スペル修正)、[Node.js](../laurus-nodejs/api_reference.md#スペル修正)、[Ruby](../laurus-ruby/api_reference.md#スペル修正)、[PHP](../laurus-php/api_reference.md#スペル修正)、[WASM](../laurus-wasm/api_reference.md#スペル修正) のバインディングは検索の option で受けます。Node.js と WASM では、キーは camelCase です。どれも下の設定を、`language_model`（[言語モデルの順](#言語モデルの順)）も含めて、同じ名前と既定値で受けます。

### 語の分割と結合

`break_words` と `combine_words`（Issue #1998）は、2 語を 1 語に書いた誤りと、1 語を 2 語に書いた誤りも直します。Solr の `WordBreakSolrSpellChecker` を、ふつうのチェッカーと並べて `breakWords` と `combineWords` で使うのと同じです。どちらも既定では無効です。gRPC、HTTP ゲートウェイ、MCP、CLI と、Python・Ruby・PHP のバインディングはこの名前で、Node.js と WASM のバインディングは `breakWords` と `combineWords` で受けます。

- **分割:** 2 つの部分がどちらもフィールドのタームになる位置でトークンを分けます（"icecream" を "ice cream" に）。分割は、Solr が 2 つの辞書を交互に並べるのと同じく、チェッカーの修正候補の 1 つずつの後に、`num_sug` まで並べます。頻度は部分の頻度の大きいほうで、点はトークンと、部分を空白でつないだものとの、チェッカーの `string_distance` です。
- **結合:** 隣り合う 2 つのトークンを、つないだ語がフィールドのタームのときにつなぎます（"ice cream" を "icecream" に）。結合は、`suggestions` の中で、トークンのものの後に 1 件ずつ並びます。トークンは 2 つを空白でつないだもの、オフセットは 2 つにまたがる範囲、修正候補はつないだ語 1 つです。Solr の `spellcheck.count` と同じく、クエリ全体で `num_sug` 件までです。
- **つなぐ語:** 1 つのタームか 1 つの句の中で、間に文字も数字も無い 2 つのトークン（`ice-cream`、`"ice cream"`）か、同じフィールド名と `+` で書かれ、間が空白だけで、2 つ目の後に boost が無いプレーンなターム 2 つ（`ice cream`、`title:ice title:cream`、`+ice +cream`）です。間に演算子・括弧・引用符・boost がある 2 語（`ice AND cream`、`(ice) cream`、`ice^2 cream`）、2 つ目の後に boost がある 2 語（`ice cream^2`）、前置きの違う 2 語（`ice title:cream`、`+ice cream`）、解析が落とした stop word を挟む 2 語（`"choco the late"`）はつなぎません。
- **設定は Lucene の既定値で固定です:** 語は 2 つに分け、2 語をつなぎます（Lucene の `maxChanges` 1）。部分は 1 コードポイント以上、つないだ語は 20 コードポイント以下です。部分とつないだ語は、どれも 1 つ以上のドキュメントにあること。1 語について調べる分割の位置は 1,000 までです。分割は、部分の頻度の大きいほうの順に、同じなら左の部分が短い順に並べます。`suggest_mode` は Lucene と同じく効きます。`WhenNotInIndex` では、フィールドにある語は分割せず、2 語のどちらかがフィールドに無いときだけつなぎます。`MorePopular` では、各部分かつないだ語が、元の語（つなぐときは 2 語の頻度の大きいほう）以上のドキュメントにあることが要ります。

collation では、プレーンなタームに入れる分割を句として書き、節のフィールド・`+`・boost を残します。`title:icecream` は `title:"ice cream"` に、`icecream^2` は `"ice cream"^2` になります。句の中では空白を入れるだけです。タームの全体でないトークン（`x-icecream` の 2 つのうちの 1 つ）の分割は入れません。結合は 2 つのトークンをまとめて置き換え、`title:ice title:cream` は `title:icecream` になります。分割の `Correction` は、トークンと部分（`icecream` を `ice cream` に）を、結合の `Correction` は、2 つのトークンとつないだ語（`ice cream` を `icecream` に）を示します。Solr の `misspellingsAndCorrections` と同じ形です。

順位は Solr と同じです。結合と、そのトークンの修正候補を 1 つの collation で一緒には使いません。互いに重ならない結合の組ごとに、残りのトークンの組み合わせを上と同じく順位付けし（結合は 0 と数えます）、すべての組の組み合わせを、順位、次に組の順に取ります。組の順は、空の組が先で、次に結合の位置の順、組を伸ばしたものより元の組が先です。そのため、同じ順位では、Solr と同じく結合を使わない collation が先になります。どのトークンも変えられないとき（どれにも修正候補が無いか、`Always` でどれも自身しか選べないとき）は、空の組は組み合わせを作りません。何も変えないクエリのために、結合が後回しにならないようにするためです。試す回数は組にも効きます。`max_collation_tries` が 1 なら、すべての中で最もよい組み合わせだけを試します。

`laurus::spelling::WordBreakSpellChecker` は、読み手のタームから語の分割と結合を作ります。単語を自分で直す呼び出し側のためのものです。

**修正が見つかる割合.** `spelling_ranking_eval --word-breaks` は、[並べ方の比較](#並べ方の比較)の 2 つのデータのうち、分割か結合だけで直る組（空白のほかは何も変えない組）で、`WordBreakSpellChecker` を測ります。索引は MS MARCO の先頭 100 万件、`num_sug` は 5 です。Webis の 3 語以上への修正 30 件は除きます。Wikipedia の一覧の分割 28 件のうち、解析の後に残るのは 10 件です（"alot" の "a" のような部分は stop word です）。

| データ | 種類 | 組 | 直せる組 | 誤りが索引にある組 | `WhenNotInIndex` 上位 1 件 | `Always` 上位 1 件 | `Always` 上位 5 件 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wikipedia | 分割 | 10 | 10 | 4 | 60.0% [30.0, 90.0] | 100% | 100% |
| Webis | 分割 | 286 | 281 | 156 | 43.4% [37.7, 49.1] | 94.3% [91.5, 96.8] | 100% |
| Webis | 結合 | 664 | 534 | 651 | 0.7% [0.2, 1.5] | 100% | 100% |

直せる組は、索引が部分（結合ではつないだ語）を持つ組で、割合はその組についての値と 95% の区間です。`WhenNotInIndex` では、索引にある語は分割せず、2 語とも索引にあるときはつなぎません。結合の 664 組のうち 651 組がそうです。誤って分けて書いた語は、たいていそれぞれが語として成り立つためです（"pickup" に対する "pick up"）。そのため、既定のモードでは結合はほとんど出ません。`Always` では、索引がつないだ語（ただ 1 つの候補）を持てば、結合は必ず見つかります。

### 言語モデルの順

`language_model`（Issue #2004）は、試す collation を、Solr の順位の代わりに、shingle のフィールドの n-gram の言語モデルの点の順に並べます。点の付け方は[句の修正候補](#句の修正候補)と同じです。単語の 2 つの修正候補のうち、次の単語に合うほうを先に試します。デフォルトの `None` では Solr の順のままです。gRPC、HTTP ゲートウェイ、MCP、CLI と、Python・Ruby・PHP のバインディングはスペル修正の `language_model` として、Node.js と WASM のバインディングは `languageModel` として、下の表のフィールドを持つオブジェクトで受けます（Node.js と WASM ではキーは camelCase です）。

```rust
use laurus::{CollationLanguageModel, SearchRequestBuilder, SpellCorrection};

// The index holds "ball game" once and "bell tower" three times, in `body`,
// the default field, and in `body_shingles`, a field of shingles. "bell" is
// more frequent, so the checker suggests it first for "bxll".
let correction = SpellCorrection::new()
    .num_sug(2)
    .max_collations(2)
    .max_collation_tries(2)
    .language_model(CollationLanguageModel::new("body_shingles"));
let request = SearchRequestBuilder::new()
    .query_dsl("bxll game")
    .spell_correction(correction)
    .build();
let response = engine.search(request).await?;
let collations = response.spell_correction.unwrap().collations;
assert_eq!(collations[0].query, "ball game");
assert_eq!(collations[1].query, "bell game");
```

- **句:** クエリのトークンを、クエリ文字列の中の順に、フィールドにかかわらず 1 つの句とします。ほかのトークンに積まれたトークン（同義語）は除きます。トークンの選択肢は、その場所に置ける修正候補と、書いたままのトークンです。書いたままのトークンは常に選択肢に入ります。修正候補の無いトークンはそのまま残します。分割は句の 2 語、結合は 2 つのトークンの代わりの 1 語です。
- **点:** 各位置は、channel の点（修正候補の `score`、つまりトークンとの文字列の類似度（`string_distance`）か、書いたままのトークンでは `real_word_error_likelihood`）と、前の単語の後にその位置の単語が続く確率を掛けます。確率は、言語モデルの `field` の n-gram の出現の総数から、[句の点の付け方](#句の点の付け方)のとおりに出します。組み合わせの点は `exp(Σ log10(channel × P))` です。
- **調べる組み合わせ:** 変える単語が `max_errors` 個まで（デフォルトでは数の制限なし）で、少なくとも 1 つの単語を変える組み合わせです。スペル修正は、書いたままのクエリの見つけたドキュメントが少ないから動くので、書いたままのクエリは順位に入れず、試しの回数も使いません。モデルの `confidence` があるときは、書いたままのクエリの点にそれを掛けた値を超える組み合わせだけを残します（[読みの候補](#読みの候補)）。結合は 1 つの変更と数えます。組み合わせは点の高い順に取り出し、点が同じなら Solr の順位、結合の組、選択肢の順に並べるので、順はいつも同じです。順位では、書いたままのトークンを最後の修正候補と数えます（`Always` でインデックスにある単語では最初）。取り出した組み合わせはそれぞれ `max_collation_tries` の 1 回を使い、前に取り出したものと同じ文字列になる組み合わせは、上と同じく検索しません。
- **上限:** `max_collation_tries` 個の組み合わせを持った後は、残りの各単語で最もよい channel の点を取っても、持っているものの最も弱いものに届かない枝は、たどりません。unigram も出す shingle のフィールドでは、どの n-gram の確率も 1 を超えないので、これで失うものはありません。点を付けるのは 10,000,000 位置（`laurus::spelling::phrase::MAX_STEPS`）までです。超えたら、検索を失敗させず、点を付けたものの中でよいものを試し、警告をログに出します。検索できない collation を捨ててログに出すのと同じ扱いです。`max_errors` を設定しないと、修正候補の多い単語が並ぶ長いクエリでは上限に届くことがあります。`max_errors` で組み合わせを抑えられます。
- **フィールド:** `field` は、unigram も出す shingle フィルターで解析する、索引つきの Text フィールドでなければなりません。単語がクエリのフィールドと同じになるよう、トークナイザーとフィルターをクエリのフィールドと揃えます。タームの無いフィールドでは Solr の順のままです。`gram_size` のデフォルトは shingle フィルターの `max_shingle_size` で、`separator` はその `token_separator` に合わせます。

| `CollationLanguageModel` のフィールド | デフォルト | Elasticsearch の phrase suggester | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | — | `field` | n-gram を数える shingle の Text フィールド |
| `smoothing` | stupid backoff、0.4 | `smoothing` | [句の要求](#句の要求)と同じ |
| `real_word_error_likelihood` | `0.95` | `real_word_error_likelihood` | 書いたままのトークンの channel の点。0 より大きい |
| `max_errors` | `None`（すべての単語） | `max_errors`（`0.5`） | collation が変える単語の最大数。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1。Elasticsearch の 0.5 では、誤った単語が 2 つのクエリで 1 つしか直せない |
| `gram_size` | フィールドの shingle フィルターの `max_shingle_size`。無ければ `1` | `gram_size` | 点を付ける n-gram の最大の長さ。1 以上 |
| `separator` | `" "` | `separator` | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。laurus はスキーマから読まない |
| `confidence` | `None`: 制限なし。`readings` のときは `1` | `confidence`（`1.0`） | 書いたままのクエリの点にこれを掛けた値を超える collation だけを試す。[句の要求](#句の要求)と同じ。`0` は点に関わらずよいものを試す |

**修正の見つかる割合:** `spelling_ranking_eval --phrase` は、[修正の見つかる割合](#修正の見つかる割合)と同じクエリと文章で、言語モデルで最初に試す collation も測ります。単語ごとに、standard アナライザーのフィールドから取った上位 5 つの修正候補と書いたままの単語を、shingle のフィールドの trigram のモデル（デフォルトの設定）で並べます。文法のために修正候補を除くことはしないので、エンジンの順の近似です。最初の collation が正解と一致する割合で、括弧の中は 95% の区間です。

| クエリ | Solr の順 | 言語モデル、`WhenNotInIndex` | 言語モデル、`Always` |
| :--- | ---: | ---: | ---: |
| すべて（4,983 件） | 16.3% [15.3, 17.4] | 16.4% [15.3, 17.3] | 26.9% [25.7, 28.2] |
| 直せるもの（4,584 件） | 17.7% [16.6, 18.8] | 17.7% [16.6, 18.7] | 29.1% [27.8, 30.4] |

`Always` では、言語モデルの最初の collation は、Solr の順より 10.6 ポイント多く正解と一致しました（95% の区間は [9.2, 11.9]）。shingle のフィールドから修正候補を取る `suggest_phrase` の先頭の修正候補よりは、3.7 ポイント少なくなりました。インデックスにある単語に修正候補が出ない `WhenNotInIndex` では、同じ割合でした（+0.0 ポイント [−0.6, +0.7]）。修正候補を取って並べる時間は、`Always` で 0.9 ms（中央値。90 パーセンタイルは 1.6 ms、最大 128 ms）、`WhenNotInIndex` で 24 µs（90 パーセンタイルは 0.29 ms、最大 1.1 ms）でした。evo-x2 の 1 スレッドで 2 回測りました。load average は 2.2〜3.9 で、ほかのビルドは動いていません。文章を 2 万件にすると、Solr の順より低くなりました（`WhenNotInIndex` で 20.5%、`Always` で 12.5%、Solr の順は 25.3%）。phrase suggester と同じく、小さいフィールドの n-gram は疎すぎて、順を決められません。

### 読みの候補

読みに対して違う漢字で打った語（機械学習のつもりの機会学習）は実在する語で、編集距離では、ほかの語と比べて意図した語に近くなりません。そのため、どちらの修正候補の出し方でも、それだけでは直せません。`readings`（Issue #2019）にすると、各単語に、フィールドの[読みの回数](../concepts/schema_and_fields.md#読みの回数)から引いた同じ読みの語も候補に出します。

- **フィールド:** 読みを出すアナライザ（`reading` を設定した Lindera のトークナイザー。IPADIC は `reading`、UniDic は `phonological_surface_form`）で、読みを記録します（`readings: true`）。unigram も出す shingle のフィールドは unigram に読みを残すので、言語モデルのフィールドに読みを記録できます。
- **単語の読み:** 文字列やクエリのトークンにアナライザが付けた読みです。読みの無い単語には読みの候補は出ません。語は、その語のトークンの 10% 以上がその読みで読まれたときに、その読みで引けます。
- **候補:** `suggest_mode` に関わらず、フィールドにある単語にも出し、`size` や `num_sug` で切らずに全部を出します。どの候補も、書いたままの単語と同じ channel の点 `real_word_error_likelihood` を持つので、単語と同じ読みの語のどちらにするかは、言語モデルだけが決めます。
- **正しい単語を残す:** このような誤りの多くはフィールドにある語なので、書いたままの単語と競わせます。`suggest_phrase` は、書いたままの点に `confidence`（デフォルト 1）を掛けた値を超えるものだけを返します。`readings` の検索のスペル修正は、書いたままのクエリの点にモデルの `confidence`（設定しなければ 1）を掛けた値を超える collation だけを試します。点の和は 10 を底とする対数で、Elasticsearch と同じく `ln(confidence)` を足して比べるので、`confidence` が c のとき、確率の比はおよそ c の 2.3 乗が要ります（2 で 4.9、5 で 40.7、10 で 200）。
- **検索の修正候補** は、これまでどおり、見つけたドキュメントが `suggest_below` より少ないときだけ動きます。実在する語の誤りのあるクエリは多くのドキュメントを見つけることが多いので、`suggest_below` を上げて使います。

gRPC・HTTP ゲートウェイ・MCP・CLI と、Python・Ruby・PHP のバインディングは、検索のスペル修正と句の要求の `readings`（CLI の `suggest-phrase` では `--readings`）と、言語モデルの `confidence` を、この名前で受け付けます。Node.js と WASM のバインディングも、camelCase で同じく受け付けます。

**修正の見つかる割合.** `reading_correction_eval`（`./scripts/fetch-japanese-reading-eval.sh`）は、日本語の Wikipedia と、Japanese Wikipedia Typo Dataset のうち誤った語と意図した語が 1 トークンずつ違う組で測ります。各組を、打った語とその前後のトークンの句にし、既定の checker と bigram のモデルの `PhraseCorrector` で、`readings` の有無を比べて直します。1 位は打った語の最もよい修正が意図した語である組の割合、誤修正は正しい句の中で意図した語が変えられた組の割合です:

| `confidence` | 編集距離だけ: 1 位 | `readings`: 1 位 | `readings`: 誤修正 |
| ---: | ---: | ---: | ---: |
| 1 | 0.0% | 76.3% [75.0, 77.6] | 20.4% [19.2, 21.7] |
| 2 | 0.0% | 64.6% [63.1, 66.0] | 8.8% [7.9, 9.7] |
| 5 | 0.0% | 44.8% [43.3, 46.3] | 1.8% [1.4, 2.2] |
| 10 | 0.0% | 29.7% [28.3, 31.1] | 0.6% [0.4, 0.9] |

組は、JWTD v1 の `kanji-conversion` と v2 の `kanji-conversion_a`（同じ読み）のうち、意図した語がフィールドにある 4,168 組です。Hugging Face の `wikimedia/wikipedia` の `20231101.ja`（1,389,467 記事）を IPADIC（`reading`）で読み、95% 区間を添えています。編集距離だけでは 1 組しか直らず、正しい語も変えません。デフォルトの `WhenNotInIndex` では、フィールドにある打った語には候補が出ないためです。`readings` では、デフォルトの `confidence` 1 で 4 組のうち 3 組の最もよい修正が意図した語になり、5 組のうち 1 組で正しい語を変えます。`confidence` を上げると、修正の一部と引き換えに誤修正が減ります。打った語の読みが意図した語と近いが同じではない v2 の `kanji-conversion_b` の 126 組では、`readings` は 1 組も直さず、正しい語を変えるのは `confidence` 1 で 4.8%、5 からは 0 組です。

### 検索の設定

| `SpellCorrection` のフィールド | デフォルト | Solr | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `None` | スペルチェッカーの `field` | フィールドの無い単語を調べるフィールド。索引つきの Text フィールドでなければならない。`None` ではスキーマの最初のデフォルトのフィールドを使う |
| `suggest_below` | `10` | `spellcheck.maxResultsForSuggest` | 検索の件数がこれ未満のとき、単語が修正候補を得る。hybrid の検索の件数はベクトルの一致も数えるので、ベクトルの部分で十分なドキュメントが見つかった hybrid の検索は修正候補を得ない。Solr は、見つかったドキュメントが `maxResultsForSuggest` 以下のときに求め、設定が無ければ常に求める |
| `replace_below` | `0` | — | 検索の件数がこれ未満で、collation でドキュメントが見つかったとき、応答の検索結果と件数を、最初に見つかった collation のものにする |
| `max_collations` | `1` | `spellcheck.maxCollations` | 返す collation の数の上限（1 以上）。どれもドキュメントを見つけたもの |
| `max_collation_tries` | `1` | `spellcheck.maxCollationTries` | 修正候補の組み合わせを、よい順にいくつ取り出すか。1 以上で、エンジンの `QueryLimits::max_collation_tries` 以下。クエリ文字列を変える組み合わせはそれぞれ検索する（[試す collation](#試す-collation) を参照） |
| `num_sug` | `1` | `spellcheck.count` | 単語ごとに返す修正候補の数の上限（1 以上）。collation は修正候補を順に使う。`Always` では、インデックスにある単語が、これらの修正候補の前に最初に来る |
| `suggest_mode` | `WhenNotInIndex` | `spellcheck.onlyMorePopular`、`spellcheck.alternativeTermCount` | 単語が修正候補を得る場合。`Always` では、Solr と同じく、インデックスにある単語はそれ自身を最初の修正候補にするので、正しい綴りの単語はそのまま残る |
| `break_words` | `false` | `WordBreakSolrSpellChecker` の `breakWords` | 語を、そのフィールドのターム 2 つに分ける候補も出す（[語の分割と結合](#語の分割と結合)） |
| `combine_words` | `false` | `WordBreakSolrSpellChecker` の `combineWords` | 隣り合う 2 語を、そのフィールドのターム 1 つにつなぐ候補も出す（[語の分割と結合](#語の分割と結合)） |
| `language_model` | `None` | — | 試す collation を、shingle のフィールドの n-gram のモデルで並べる `CollationLanguageModel`（[言語モデルの順](#言語モデルの順)） |
| `readings` | `false` | — | フィールドの各単語に、同じ読みの語も修正候補に出す（[読みの候補](#読みの候補)）。`language_model` と、読みを記録する `field` が要る |
| `max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`comparator`、`string_distance` | `DirectSpellChecker` のもの | スペルチェッカーの設定 | スペルチェッカーの[設定](#設定)。`Engine::suggest` の[要求](#要求)と同じく確かめる。トークンは解析済みなので、小文字への変換は切る |

次の場合、検索は何も検索する前に `InvalidArgument` で失敗します。

- クエリがクエリ文字列でない（クエリのオブジェクト `LexicalSearchQuery::Obj` か、ベクトルのクエリ）。
- `field` が索引つきの Text フィールドでない（[エラー](#エラー)と同じ）。
- `max_collations`、`max_collation_tries`、`num_sug`、`max_inspections` のどれかが 0、またはスペルチェッカーが拒む設定か、有限でない設定。
- `max_collation_tries` がエンジンの `QueryLimits::max_collation_tries`（デフォルトは 100）より大きい。
- `language_model` の `field` が索引つきの Text フィールドでない。または、`real_word_error_likelihood` か `max_errors` が有限で 0 より大きい値でない、`confidence` が有限で 0 以上の値でない、`gram_size` が 0、`separator` が空、平滑化の設定が拒まれる。
- `language_model` の無い `readings`。または、読みを記録していない `field`（無いときは最初のデフォルトのフィールド）での `readings`。

調べる単語が `QueryLimits::max_suggest_tokens`（デフォルトは 1,000）より多いときも、`InvalidArgument` で失敗します。

### 結果

`SearchResponse::spell_correction` は、要求がスペル修正を求めたときは `SpellCorrectionResult`、そうでなければ `None` です。

| `SpellCorrectionResult` のフィールド | 説明 |
| :--- | :--- |
| `suggestions` | 調べた各単語について、クエリの中の順に、フィールド、解析した形のトークン、クエリ文字列の中のバイトのオフセット、修正候補。`combine_words` のときは、その後に 2 語の各結合（[語の分割と結合](#語の分割と結合)）。検索で十分なドキュメントが見つかり、修正候補を求めなかったときは空 |
| `collations` | ドキュメントを見つけた collation。よい順に、`max_collations` 個まで。検索で十分なドキュメントが見つかり修正候補を求めなかったときと、試したどの collation もドキュメントを見つけなかったときは空 |
| `replaced` | 応答の検索結果と件数が、最初の collation のものか |

| `Collation` のフィールド | 説明 |
| :--- | :--- |
| `query` | 単語のいくつかを修正候補で置き換えたクエリ文字列 |
| `total_hits` | collation の件数。`track_total_hits` の求めるとおりに数える。求めないときは `None`。結果を合わせる（Union の）hybrid のクエリでは、試した単語の部分だけの件数 |
| `corrections` | 置き換えた単語。クエリ文字列の中の順に並ぶ `Correction` で、それぞれ解析した形のトークン（`token`）、クエリ文字列の中のバイトのオフセット（`start_offset`、`end_offset`）、その場所に置いた修正候補（`word`）を持つ。残した単語は含まない |

### Solr との違い

- Laurus は、クエリパーサーの文法そのものでクエリの単語を見つけます。Solr の `SpellingQueryConverter` は正規表現を使います。`-` や `NOT` の下のタームは調べません。クエリが除く単語を修正しても、見つかるドキュメントは増えないためです。
- 返す collation は、どれも検索してドキュメントを見つけたものです。`max_collation_tries` は 1 以上で、Solr のデフォルトの `spellcheck.maxCollationTries` 0 では、collation を検索せずに返します。デフォルトの 1 では、修正のための検索は 1 回です。Union の hybrid の collation が検索結果を置き換えるときだけ 2 回になります。
- Solr も組み合わせを同じ和（ただし、トークンのすべての修正候補の中の位置の和）で並べますが、別の順で `spellcheck.maxCollationEvaluations`（10,000）個まで数え上げ、届いたものからよいものを選びます。その上限を超えると、順位によらず、前の単語を変える組み合わせには届きません。Laurus はよい順に取り出すので、その上限は要らず、代わりに試しの数を `QueryLimits::max_collation_tries` で抑えます。
- collation は、置き換えた単語と件数を常に返します。Solr は `spellcheck.collateExtendedResults` のときに返します。
- `replace_below` を設定すると、Laurus は collation の検索結果を返します。Solr は collation を返すだけです。
- `language_model` を設定すると、Laurus は、Elasticsearch の phrase suggester が修正候補に点を付けるのと同じく、n-gram のモデルで collation を並べます。Solr にはこの並べ方はありません。
- 語の分割と結合（[語の分割と結合](#語の分割と結合)）: Laurus はプレーンなタームに入れる分割を句として書きます。Solr は部分を節として書き、各部分にトークンの `+` か `-` を付け、明示の演算子のあるクエリでは括弧の中で `AND` でつなぎます。Laurus の文法はフィールドの後に括弧を書けず、節は既定で任意なので、部分を節にすると、フィールドが外れるか、どちらかの語だけのドキュメントも見つかるためです。Laurus は演算子をまたいで語をつなぎません。Solr は `zxcv AND qwtp` を `zxcvqwtp` につなぎます。Lucene の設定は既定値で固定です。Solr はそれぞれを受けます（ガイドは `breakWords` と `combineWords` の既定を true としますが、コードでは false です）。同じ順位では、Solr は重なる修正を貪欲に分ける処理が出会う順に結合を含む collation を並べ、Laurus は結合の位置の順に並べます。手でたどった例では Solr と一致します。

## 次のステップ

- [Lexical検索](../concepts/search/lexical_search.md) -- クエリタイプを使用した全文検索
- [Query DSL](../concepts/query_dsl.md) -- 人間が読みやすいクエリ構文

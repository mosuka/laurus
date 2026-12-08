# スペル修正

Laurus は、インデックスが持つタームから、スペルの修正候補を提案します。`DirectSpellChecker` は 1 つの単語の修正候補を提案し、`SpellCorrectedSearchEngine` はクエリの単語を修正して、修正したクエリで検索します。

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
| `with_comparator` | `Score` | `comparator` | `sort` | 修正候補の順 |

### 修正候補の選び方

1. 長さの範囲の外の単語には、修正候補を提案しません。`max_query_frequency` が許すより多くのドキュメントが持つ単語と、`WhenNotInIndex` でいずれかのドキュメントが持つ単語にも、提案しません。
2. 候補は、単語から編集距離 1 以内で、先頭の `min_prefix` 個のコードポイント（code point）が単語と同じ、フィールドのタームです。そのうち残る候補が `num_sug × max_inspections` 個より少なければ、編集距離 `max_edits` 以内で、先頭の `max(min_prefix, max_edits − 1)` 個のコードポイントが同じタームを加えます。1 回の編集は、コードポイント 1 つの挿入、削除、置換か、隣り合う 2 つの入れ替えです。
3. 候補のスコアは `1 − 編集距離 ÷ 長さ` で、長さは 2 つの単語のうち短い方のコードポイントの数です。単語そのもの、スコアが `accuracy` 未満の候補、文書頻度が `threshold_frequency` に届かない候補は除きます。`MorePopular` では、文書頻度が単語自身のもの以下の候補も除きます。残りのうち、近いものから `num_sug × max_inspections` 個を残します。
4. 残った候補を並べ、`num_sug` 個に切ります。`Score` は、スコア、文書頻度の順に、どちらも高いものを先に並べます。`Frequency` は、文書頻度、スコアの順に並べます。どちらも等しい単語は、Java が文字列を比べるのと同じく、UTF-16 の符号単位（code unit）の順に並べます。

文書頻度は、セグメントをまたいで合計します。Lucene の `docFreq` と同じく、削除したドキュメントも、マージで消えるまで数えます。

### Lucene との違い

- Lucene は、Levenshtein オートマトンとタームの辞書の共通部分を、オートマトンが受け入れうる次の文字列へ seek して取ります。Laurus は、固定した先頭を共有するタームを順に Levenshtein オートマトンで調べ、オートマトンが拒む接頭辞のタームは、seek せずに前置き圧縮の長さで越えます。固定した先頭の後が 128 文字を超える語は、代わりに動的計画法で調べます。得られる候補は同じです。
- Lucene の `FuzzyTermsEnum` は、残した候補のスコアがどれも、ある編集距離のタームのスコアの上限を超えた時点で、その編集距離のタームを列挙しなくなります。そうしたタームは、残した候補の最低のスコアとの比較で、どのみち除かれます。そのため、これは処理を省くだけの最適化であり、Laurus には入れていません。修正候補が変わらないことは、Lucene のソースを読んで推論したもので、Lucene を動かして確かめてはいません。
- Lucene は、まず編集距離 1 以内のタームを列挙し、残る候補が足りないときだけ `max_edits` 以内を列挙します。どのドキュメントも持たない単語では、たいてい 2 回目の列挙も走ります。そこで Laurus は、そうした単語について、2 つの列挙が同じ先頭を固定し（`min_prefix` が `max_edits − 1` 以上のときで、既定の設定もこれに当たります）、単語が 2^24 バイトより短いとき、`max_edits` 以内で 1 回だけ列挙します。編集距離 1 以内のタームは、それより遠いタームよりスコアが高いか、2 コードポイントの単語では同じスコアでタームの順が先になります。そのため、得られる候補は同じです。
- 移植したのは、Lucene の内部の編集距離だけです。Elasticsearch の `string_distance` が選ぶ、Lucene のほかの `StringDistance` は移植していません。修正候補の順の比較は、Lucene は任意のものを受け取りますが、Laurus には組み込みの 2 つしかありません。
- `num_sug` か `max_inspections` が 0 のときは、修正候補を返しません。Lucene はこのとき例外で止まります。

## スペル修正つきの検索

`SpellCorrectedSearchEngine` は、クエリで検索し、見つかったドキュメントが少なすぎるときは、クエリの単語をインデックスのタームで修正して、修正したクエリで検索します。手順は Solr の spell-check コンポーネントと collation に沿っています。

1. 書かれたとおりのクエリで検索します。
2. 見つかったドキュメントの数が strategy の許す数より少なければ（デフォルトでは 10 未満）、クエリの各単語をクエリパーサーと同じく解析し、`DirectSpellChecker` が各トークンの修正候補を、そのフィールドのタームから提案します。
3. 各トークンを最もよい修正候補で置き換え、クエリ文字列から collation を 1 つ作ります。
4. collation で 1 回検索し、ドキュメントが見つかったときだけ残します。書かれたとおりのクエリで見つかったドキュメントが `min_results_for_suggestions` 未満で、`retry_with_correction` が有効なら、collation の検索結果を返します。そうでなければ、collation を「もしかして」の提案にします。

```rust
use std::sync::Arc;

use laurus::Document;
use laurus::lexical::search::features::spell_correct::SpellCorrectedSearchEngine;
use laurus::lexical::store::LexicalStore;
use laurus::lexical::store::config::LexicalIndexConfig;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};

let storage = Arc::new(MemoryStorage::new(MemoryStorageConfig::default()));
let store = LexicalStore::new(storage, LexicalIndexConfig::default())?;
for (id, title) in [(1, "search engine"), (2, "search index")] {
    store.upsert_document(id, Document::builder().add_text("title", title).build())?;
}
store.commit()?;

let engine = SpellCorrectedSearchEngine::new(store);
let results = engine.search_with_correction("serch engne", "title")?;
assert_eq!(results.collation.as_deref(), Some("search engine"));
assert!(results.used_correction);
assert_eq!(results.results.hits.len(), 2);
```

`search_with_correction` は、[Query DSL](../concepts/query_dsl.md) のクエリを受け取ります。クエリの単純なタームとフレーズを、それぞれのフィールドで調べ、フィールドの無いタームはデフォルトのフィールドで調べます。`-` や `NOT` の下のターム、ファジー、ワイルドカード、範囲、地理の値、エスケープを含むタームとフレーズは調べません。`search_field_with_correction` は、1 つのフィールドで検索するテキストを、`LexicalQueryParser::parse_field` と同じ読み方で受け取ります。単語の代わりに置くと文法が別の意味に読む修正候補（単純なタームの中の `:` を含むものなど）は、collation に入れません。

### 検索の設定

| `SpellCorrectedSearchConfig` のフィールド | デフォルト | Solr | 説明 |
| :--- | :--- | :--- | :--- |
| `enabled` | `true` | `spellcheck` | スペル修正をするか |
| `strategy` | `OnLowResults { threshold: 10 }` | `spellcheck.maxResultsForSuggest` | 修正候補を求める場合。`Always`、`Never`、またはクエリで見つかったドキュメントがしきい値より少ないとき。Solr は、見つかったドキュメントが `maxResultsForSuggest` 以下のときに求め、設定が無ければ常に求める |
| `checker` | `DirectSpellChecker::default()` | スペルチェッカーの設定 | 修正候補の選び方。トークンは解析済みなので、小文字への変換は切る |
| `suggest_mode` | `WhenNotInIndex` | `spellcheck.onlyMorePopular`、`spellcheck.alternativeTermCount` | トークンが修正候補を得る場合。`Always` では、Solr と同じく、インデックスにあるトークンはそれ自身を最初の修正候補にするので、正しい綴りの単語はそのまま残る |
| `suggestion_count` | `1` | `spellcheck.count` | トークンごとに返す修正候補の数の上限。collation には最もよいものを使う |
| `retry_with_correction` | `true` | — | 書かれたとおりのクエリで見つかったドキュメントが `min_results_for_suggestions` 未満のとき、collation の検索結果を返すか |
| `min_results_for_suggestions` | `2` | — | 書かれたとおりのクエリの検索結果を残すのに必要なドキュメントの数 |
| `show_did_you_mean` | `true` | — | 検索結果が書かれたとおりのクエリのものであるとき、collation を `did_you_mean` として返すか |

### 結果

| `SpellCorrectedSearchResults` のフィールド | 説明 |
| :--- | :--- |
| `results` | 検索結果。`used_correction` なら collation のもの、そうでなければ書かれたとおりのクエリのもの |
| `suggestions` | 調べた各トークンについて、クエリの中の順に、フィールド、解析した形のトークン、クエリの中のバイトのオフセット、修正候補 |
| `collation` | 各トークンを最もよい修正候補で置き換えたクエリ。クエリが変わり、変わったクエリでドキュメントが見つかったときだけ |
| `used_correction` | `results` が collation のものか |
| `did_you_mean` | 検索結果が書かれたとおりのクエリのもので、`show_did_you_mean` が有効なときの collation |

### Solr との違い

- Laurus は、クエリパーサーの文法そのものでクエリの単語を見つけます。Solr の `SpellingQueryConverter` は正規表現を使います。`-` や `NOT` の下のタームは調べません。クエリが除く単語を修正しても、見つかるドキュメントは増えないためです。
- collation は 1 つだけで、1 回だけ検索して確かめます（Solr の `spellcheck.maxCollations` 1 と `spellcheck.maxCollationTries` 1）。Solr のデフォルトの `spellcheck.maxCollationTries` 0 では、collation を検索せずに返します。
- `retry_with_correction` が有効なとき、Laurus は collation の検索結果を返します。Solr は collation を返すだけです。

## 次のステップ

- [Lexical検索](../concepts/search/lexical_search.md) -- クエリタイプを使用した全文検索
- [Query DSL](../concepts/query_dsl.md) -- 人間が読みやすいクエリ構文

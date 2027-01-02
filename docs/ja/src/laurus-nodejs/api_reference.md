# API リファレンス

## 整数の引数

件数・大きさ・位置・距離を表す整数の引数と options の欄（`limit`、`offset`、`dimension`、`m`、`maxEdits`、`slop`、`groupSize`、トークンの `position` など）は、0 から 4294967295 までの整数を受け付けます。それ以外の値（負の数、小数、`NaN`、`Infinity`、4294967295 を超える数）を渡すと、メソッドと引数の名前を含む `InvalidArg` エラーを投げます。Promise を返すメソッドは、そのエラーで reject します（Issue #1612）。

```text
Schema.addHnswField: m must be an integer from 0 to 4294967295, got -1
Index.search: highlight.fragmentSize must be an integer from 0 to 4294967295, got 1.5
```

以前は、こうした値がエラーにならずに別の数に変わっていました（`-1` は 4294967295、`1.5` は 1、4294967296 は 0）。範囲内の整数の扱いは変わらず、エンジンの検査（`dimension` は 0 より大きい、など）もこれまでどおり行われます。`WalSyncPolicy.group` の `maxIntervalMs` はミリ秒の数値で、この規則の対象ではありません。[WAL 同期ポリシー / 永続性](#wal-同期ポリシー--永続性)を参照してください。`QueryCacheLimits` の上限はバイト数で、`Number.MAX_SAFE_INTEGER` まで指定できます。[クエリのキャッシュの上限](#クエリのキャッシュの上限)を参照してください。

## オブジェクトの引数

文書、options オブジェクト（`highlight`・`rescore`・`groupBy`・`spellCorrection`・`sortBy`・`distance`・`SearchRequest` の options、`suggest` と `suggestPhrase` の options）、`addAnalyzer` のコンポーネント、`addEmbedder` の設定は、どの深さでも、オブジェクト自身の列挙できるキーだけを読みます。`JSON.stringify` が書き出すキーと同じです（Issue #2014）。prototype やクラスの getter から継承しただけのキーは、読みも拒否もしません。HTTP ゲートウェイには、そうしたキーが届かないのと同じです。値の変換はこれまでどおりで、たとえば `Date` は、`JSON.stringify` と違って文字列になりません。

```javascript
// prototype の `extra` は拒否されず、prototype の `numSug` は読まれない。
await index.suggest("body", "serch", Object.assign(Object.create({ extra: 1, numSug: 3 }), { maxEdits: 1 }));
// ライブラリが Object.prototype に足したキーも拒否されず、文書にも保存されない。
```

そのため、文書のフィールドになるのはオブジェクト自身のキーだけで、options オブジェクトが拒否するのは、自身の未知のキーだけです。以前は、継承したキーを `suggest`・`suggestPhrase`・`spellCorrection`・`addAnalyzer`・`addEmbedder` が拒否し、文書はフィールドとして保存し、options オブジェクトが宣言しているキーなら読んでいました。地理のクエリの頂点と、`SynonymGraphFilter.apply` が受け取るトークンは、これまでどおり、宣言したキーを継承したものも含めて読みます。

## Index

主要なエントリポイント。Laurus 検索エンジンをラップします。

```typescript
class Index {
  static create(
    path?: string | null,
    schema?: Schema,
    walSyncPolicy?: WalSyncPolicy,
    commitPolicy?: CommitPolicy,
    queryCacheLimits?: QueryCacheLimits,
  ): Promise<Index>;
}
```

### ファクトリメソッド

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `path` | `string \| null` | `null` | 永続化ストレージのディレクトリ。`null` でインメモリ。指定した場合、そのディレクトリは `laurus-cli create index`/`--index-dir` と同じ `<path>/schema.toml` + `<path>/store/` というレイアウトに従うため、ここで作成したインデックスは CLI からも開けます（逆も同様）。詳細は下記を参照。 |
| `schema` | `Schema` | 空 | スキーマ定義。新規にファイルベース（またはインメモリ）インデックスを*作成*する場合のみ意味を持ちます。既存のファイルベースインデックスを再オープンする場合は省略する必要があり、永続化済みのスキーマが代わりに読み込まれます。新規インデックスで省略した場合は空のスキーマが使用されます。 |
| `walSyncPolicy` | `WalSyncPolicy` | レコードごと | WAL の永続性ポリシー。省略するとデフォルトのレコードごとの `fsync` を使用します。[WAL 同期ポリシー / 永続性](#wal-同期ポリシー--永続性)を参照。 |
| `commitPolicy` | `CommitPolicy` | 手動 | 自動コミットポリシー。省略するとデフォルトの手動ポリシー（呼び出し側がすべての `commit()` を駆動）を使用します。[コミットポリシー / 自動コミット](#コミットポリシー--自動コミット)を参照。 |
| `queryCacheLimits` | `QueryCacheLimits` | 512 MiB と 128 MiB | クエリのキャッシュが使うメモリの上限。省略するとデフォルトを使用します。[クエリのキャッシュの上限](#クエリのキャッシュの上限)を参照。 |

**ファイルベースインデックスの作成 vs 再オープン**（`path` を指定した場合）: `<path>/schema.toml` がまだ存在しない場合、この呼び出しは新規インデックスを**作成**し、`schema`（省略時は空のスキーマ）をそこに永続化します。`<path>/schema.toml` が既に存在する場合、この呼び出しは既存インデックスを**再オープン**します -- `schema` は省略しなければならず、指定すると例外が投げられます（どちらのスキーマを優先すべきか曖昧になるため）。`path` がこの規約導入以前のレイアウト（`schema.toml` が無く、セグメントファイルが `path` 直下にある）のインデックスを含んでいる場合も例外になります。`path` に `store/` があり `schema.toml` がない場合も例外になります（Issue #1560）。`store/` に以前のインデックスのドキュメントが残っている可能性があるため、何も書き込まず何も削除しません。そのインデックスを開くには `schema.toml` を戻し、新しいインデックスを作るには `store/` を削除してください。このチェックより前の版は、そのような `store/` を新しいインデックスのストレージとして開き、そのドキュメントを返していました。同じ時に、ほかの呼び出し（同じプロセスでも、別のプロセスでも）が `path` のインデックスを作成または open している場合は、待たずにすぐ例外が投げられます。その呼び出しが終わってからやり直してください（Issue #1665）。

### メソッド

| メソッド | 説明 |
| :--- | :--- |
| `putDocument(id, doc)` | ドキュメントを上書き保存。オブジェクトでない `doc` や変換できない値は、code `InvalidArg` の例外を投げます（Issue #1630）。 |
| `addDocument(id, doc)` | 既存バージョンを残してチャンクを追記。 |
| `putDocuments(docs)` | バッチ upsert。`docs` は `Array<[id, doc]>` で、バッチごとに WAL fsync 1 回で順に適用（重複 ID はデデュープ、最後が勝ち）。最初の不正エントリで fail-fast し、適用済みの prefix はロールバックされません。エンジンが断った文書は、その文書を `putDocument` に渡したときと同じ code（予約名のフィールドなど呼び出し側の誤りなら `InvalidArg`）の例外を投げ、メッセージで文書の位置と ID を示します: `batch ingest failed at doc 1 (id 'b') after 1 documents were applied: ...`（Issue #1627）。各要素は文字列とオブジェクトの `[id, doc]` の組でなければならず、形の誤った組と、中身を変換できない文書は、code `InvalidArg` とメッセージの先頭の位置（`documents[1]: ...`）の例外を投げます（Issue #1630）。 |
| `addDocuments(docs)` | バッチチャンク追記。エラーも含めて `putDocuments` と同様ですが、繰り返した ID は別バージョンとして蓄積されます。 |
| `getDocuments(id)` | 指定 ID の全バージョンを取得。 |
| `deleteDocuments(id)` | 指定 ID の全バージョンを削除。 |
| `commit()` | 書き込みをフラッシュし変更を検索可能にする。 |
| `flushWal()` | WAL の永続性バリアを強制する。[WAL 同期ポリシー / 永続性](#wal-同期ポリシー--永続性)を参照。 |
| `search(query, limit?, offset?, highlight?, rescore?, groupBy?, trackTotalHits?, spellCorrection?, sortBy?, distance?)` | DSL 文字列で検索。`trackTotalHits` で総ヒット数を求められます。[総ヒット数](#総ヒット数)を参照。`spellCorrection` は、検索で見つかる文書が少ないときに、クエリのスペルを修正します。[スペル修正](#スペル修正)を参照。`rescore` は上位の結果を late interaction で並べ替えます。[Late interaction による再採点（Rescore）](#late-interaction-による再採点rescore)を参照。`groupBy` は結果をフィールドの値でグループ化します。[検索結果のグループ化](#検索結果のグループ化)を参照。`sortBy` は結果をフィールドの値か距離の順に並べ、`distance` は各結果のある点からの距離を返します。[並べ替えと距離](#並べ替えと距離)を参照。 |
| `searchTerm(field, term, limit?, offset?, highlight?)` | 完全一致 Term 検索。 |
| `searchVector(field, vector, limit?, offset?)` | 事前計算ベクトルで検索。成分はすべて有限でなければならない（[VectorQuery](#vectorquery)を参照）。 |
| `searchVectorText(field, text, limit?, offset?)` | テキストを自動埋め込みして検索。 |
| `searchWithRequest(request)` | `SearchRequest` で検索。総ヒット数は、その `trackTotalHits` で求めます。 |
| `searchBatch(queries, limit?, offset?, highlight?, groupBy?, trackTotalHits?, spellCorrection?, sortBy?, distance?)` | 複数の DSL 文字列クエリを並列実行します。戻り値は `Promise<SearchResponse[]>` で、`responses[i]` は `queries[i]` のレスポンスです。各レスポンスは自分の `totalHits` と `spellCorrection` を持ちます。空入力の場合は `[]` を返します。`highlight`、`groupBy`、`trackTotalHits`、`spellCorrection`、`sortBy`、`distance` はすべてのクエリに同一に適用されます。文字列でない要素は、code `StringExpected` と位置を示すメッセージ（`queries[1]: expected a DSL string, got a number`）の例外を投げます。エンジンが断ったクエリは、`search` がそのクエリに投げるのと同じ例外を投げ、メッセージの先頭にクエリの位置が付きます: `queries[1]: ...`（Issue #1627）。 |
| `stats()` | インデックス統計（`documentCount`、`vectorFields`）を返す。 |
| `suggest(field, text, options?)` | 文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案する（Issue #1945）。[スペル修正の候補](#スペル修正の候補)を参照。 |
| `suggestPhrase(field, text, options?)` | Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を shingle のフィールドから提案する（Issue #2004）。[句の修正候補](#句の修正候補)を参照。 |

ドキュメント操作、検索メソッド、`suggest` はすべて非同期で Promise を返します。
`stats()` は同期メソッドです。検索メソッドはどれも
[`SearchResponse`](#searchresponse) を返し、その `results` が結果のページです
（Issue #1472）。`totalHits` を求められるのは `search`・`searchWithRequest`・
`searchBatch` だけです。

`stats()` は次の形のオブジェクトを返します:

```typescript
interface IndexStats {
  documentCount: number;
  vectorFields: Record<string, { count: number; dimension: number }>;
}
```

### スペル修正の候補

`suggest(field, text, options?)` は、文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します。Elasticsearch の term suggester と同じ働きです（Issue #1945）。文字列をフィールドのアナライザーで解析し、すべてのトークンを commit 済みの索引の 1 つのスナップショットで確かめます。[文字列の修正候補](../laurus/spelling_correction.md#文字列の修正候補)を参照してください。[HTTP ゲートウェイのグループ化の例](../laurus-server/http_gateway.md#グループ化付き検索)の 4 つの chunk に対しては、次のようになります。

```javascript
console.log(JSON.stringify(await index.suggest("body", "Rust ownrship ruls")));
// {"tokens":[{"field":"body","token":"rust","startOffset":0,"endOffset":4,"suggestions":[]},{"field":"body","token":"ownrship","startOffset":5,"endOffset":13,"suggestions":[{"word":"ownership","score":0.875,"freq":1}]},{"field":"body","token":"ruls","startOffset":14,"endOffset":18,"suggestions":[{"word":"rules","score":0.75,"freq":1},{"word":"rust","score":0.5,"freq":3}]}]}
```

Promise は `{ tokens }` で解決し、アナライザーが返す順に、トークンごとに 1 つの要素を持ちます。各要素は、フィールド（Issue #1960）、解析後のトークン、文字列の中のバイトの位置（UTF-8）、良い順の候補を持ち、候補はそれぞれ語、スコア、文書頻度を持ちます。候補の無いトークンは空の配列を持ちます。"rust" は索引にあるので、既定のモードでは候補が出ません。トークンそのものが候補になることはありません。

`options`（`SuggestOptions`）は `SuggestRequest` の設定を camelCase にしたもので、[要求](../laurus/spelling_correction.md#要求)で説明しています。省いたもの、`undefined` や `null` にしたものは既定値になります。メソッドが受けないオプションも、`undefined` や `null` なら、HTTP ゲートウェイと同じく誤りにしません。

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `numSug` | `5` | 1 トークンあたりの候補の最大数。1 以上 |
| `suggestMode` | `"when_not_in_index"` | どのトークンに候補を出すか。`"when_not_in_index"`（どの文書にも無いトークンだけ）、`"more_popular"`（トークンより多くの文書にある語だけ）、`"always"` のいずれか。ASCII の大文字・小文字は区別しない |
| `maxEdits` | `2` | 候補とトークンの編集距離の上限。1 か 2 |
| `minPrefix` | `1` | 候補がトークンと共有する先頭のコードポイントの数 |
| `maxInspections` | `5` | 求める候補 1 つあたりに残す候補の数。1 以上 |
| `accuracy` | `0.5` | 候補のスコアの下限。スコアは文字列の距離による（既定では `1 - 編集距離 / 長さ`） |
| `thresholdFrequency` | `0` | 候補が含まれていなければならない文書の数。1 以上なら、その数を超える文書の数（整数）。1 未満なら、文書の数に対する割合 |
| `minQueryLength` | `4` | 候補を出すトークンの最短の長さ（コードポイント） |
| `maxQueryLength` | 上限なし | 候補を出すトークンの最長の長さ（コードポイント）。`minQueryLength` 以上 |
| `maxQueryFrequency` | `0.01` | 候補を出すトークンを含んでよい文書の数の上限。1 以上なら文書の数（整数）、1 未満なら文書の数に対する割合 |
| `comparator` | `"noisy_channel"` | 候補の順序。`"noisy_channel"`（文書頻度と編集距離による noisy channel のスコアの順）、`"score"`（スコア、次に文書頻度の順。Lucene の既定）か `"frequency"`（文書頻度、次にスコアの順） |
| `stringDistance` | `"internal"` | 候補に点を付ける文字列の距離（Issue #1994）。`"internal"`（`1 - 編集距離 / 長さ`。長さは短いほうのコードポイントの数）、`"damerau_levenshtein"`（同じ値）、`"levenshtein"`（`1 - 編集距離 / 長さ`。長さは長いほうの UTF-16 の code unit の数で、入れ替えは 2 回の編集）、`"jaro_winkler"` か `"ngram"`。Elasticsearch の `string_distance` と同じで、ASCII の大文字小文字を区別しない |

メソッドが受けないオプション、型の違う値、0 から 4294967295 までの整数でない数、laurus が読まないモード・順序・文字列の距離の名前、索引済みの Text フィールドでないフィールド、範囲外の設定では、Promise は reject します。

```text
Error: Invalid argument: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
Error: Index.suggest: unknown field `size`, expected one of `numSug`, `suggestMode`, `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, `thresholdFrequency`, `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `comparator`, `stringDistance`
```

`options` の中の `NaN` と無限大は、napi-rs 自身が `Failed to convert js number to serde_json::Number` で断ります。`search` の `trackTotalHits` と同じく、Promise を通さず、メソッドを呼んだときに throw します。

### 句の修正候補

`suggestPhrase(field, text, options?)` は、Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を提案します（Issue #2004）。単語ごとの候補は索引済みの Text フィールドのタームから取り、候補の組み合わせのそれぞれに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、2 つの候補のうち、次の単語に合うほうが選ばれます。[句の修正候補](../laurus/spelling_correction.md#句の修正候補)を参照してください。フィールドは、unigram も出す `shingle` フィルターで解析します。こうすると、フィールドのタームが、単語と、2〜3 語の並びを持ちます。同じ文字列をこのフィールドにもう一度入れます。HTTP ゲートウェイの[句の修正候補の例](../laurus-server/http_gateway.md#句の修正候補)では、次のようになります。

```javascript
const schema = new Schema();
schema.addAnalyzer("words", { type: "regex" }, undefined, [{ type: "lowercase" }]);
schema.addAnalyzer("shingles", { type: "regex" }, undefined, [
  { type: "lowercase" },
  { type: "shingle", min_shingle_size: 2, max_shingle_size: 3 },
]);
schema.addTextField("title", true, true, true, true, "words");
schema.addTextField("title_shingles", false, true, true, true, "shingles");
schema.setDefaultFields(["title"]);
const index = await Index.create(null, schema);
const titles = ["noble warriors", "nobel prize", "ball game", "bell tower", "bell tower", "bell tower"];
for (const [i, title] of titles.entries()) {
  await index.putDocument(String(i + 1), { title, title_shingles: title });
}
await index.commit();

console.log(JSON.stringify(await index.suggestPhrase("title_shingles", "noble prize", {
  suggestMode: "always",
  preTag: "<em>",
  postTag: "</em>",
})));
// {"suggestions":[{"text":"nobel prize","score":0.2738218307495117,"highlighted":"<em>nobel</em> prize"}]}
console.log(JSON.stringify(await index.suggestPhrase("title_shingles", "noble prize", {
  suggestMode: "always",
  confidence: 0,
})));
// {"suggestions":[{"text":"nobel prize","score":0.2738218307495117},{"text":"noble prize","score":0.06113471835851669}]}
```

「noble prize」は実在する単語の誤りです。「noble」はフィールドにある単語なので、`suggestMode: "always"` のときだけ候補を受けます。Promise は良い順の `{ suggestions }` で resolve します。修正候補はそれぞれ、`text`（解析した単語を空白でつないだもの）、`score`、`preTag` と `postTag` を指定したときの `highlighted`（変えた単語の連なりをタグで囲んだ文字列）を持ちます。返すのは、元の文字列の点の `confidence` 倍（既定は 1.0）を上回るものだけです。`confidence` を 0 にすると、元の文字列が後に続きます。既定のモードでは、フィールドに無い単語が候補を受けます。`"nobl prize"` は「nobel prize」、続いて「noble prize」を受けます。

`options`（`PhraseSuggestOptions`）は、`PhraseSuggestRequest` の設定を camelCase で持ちます。設定は[句の要求](../laurus/spelling_correction.md#句の要求)で説明しています。省いたもの、`undefined`、`null` にしたものは既定値になります。メソッドが受けないオプションでも、`undefined` か `null` なら、`suggest` と同じく報告しません。

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `size` | `5` | 返す修正候補の最大数。1〜100 |
| `gramSize` | フィールドの shingle フィルターの `max_shingle_size`。無ければ `1` | 点を付ける n-gram の最大の長さ。1 以上 |
| `realWordErrorLikelihood` | `0.95` | 元の単語を残したときの channel の点。0 より大きい |
| `confidence` | `1.0` | 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。0 以上。`0` なら点にかかわらず良いものを返す |
| `maxErrors` | `0.5` | 修正候補が変える単語の最大数。0 より大きい。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1 |
| `separator` | `" "` | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。空は不可 |
| `tokenLimit` | `10` | 単語がこの数以上の文字列には修正候補を返さない。1〜1000 |
| `smoothing` | stupid backoff、`0.4` | フィールドにまれにしか無い、または無い n-gram に確率を与える方法。キー `stupidBackoff`（`{ discount: 0.4 }`）、`laplace`（`{ alpha: 0.5 }`）、`linearInterpolation`（`{ trigramLambda: 0.6, bigramLambda: 0.3, unigramLambda: 0.1 }`）のどれか 1 つだけを持つオブジェクト。`discount` と `alpha` は省くと示した値になる。3 つの lambda は必須で、和が 1 でなければならない |
| `preTag`、`postTag` | なし | 修正候補の `highlighted` で、変えた単語の連なりごとに前後に置くタグ。両方を指定するか、どちらも指定しない |
| `numSug` | `5` | 単語ごとの候補の最大数。1 以上 |
| `suggestMode` | `"when_not_in_index"` | 単語が候補を受けるとき。`suggest` と同じ。`"when_not_in_index"` では、フィールドにある単語は候補を受けないので、実在する単語の誤りを直すには `"always"` が要る |
| `comparator` | `"score"` | 有望な候補を残す前の、単語の候補の並べ方。`"score"`、`"noisy_channel"`、`"frequency"` のいずれか |
| `maxEdits`、`minPrefix`、`maxInspections`、`accuracy`、`thresholdFrequency`、`minQueryLength`、`maxQueryLength`、`maxQueryFrequency`、`stringDistance` | `suggest` と同じ | 候補を出すチェッカーの設定。型も同じ |
| `readings` | `false` | 各単語に、フィールドで同じ読みの語も候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |

Promise は `suggest` と同じ場合に reject し、`postTag` の無い `preTag` とその逆、不正な `smoothing` でも、キーを示して reject します。`smoothing` やモデルの値がオブジェクトでなければ、code `ObjectExpected` で reject します。

```text
Error: Index.suggestPhrase: smoothing must have exactly one of `stupidBackoff`, `laplace` and `linearInterpolation`
Error: Index.suggestPhrase: unknown field `beta` in smoothing.laplace, expected `alpha`
Error: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

### スペル修正

`search`、`searchBatch`、`SearchRequest` は `spellCorrection` を受けます（Issue #1960）。検索で見つかる文書が少ないときに、Solr の spell-check コンポーネントの collation と同じく、クエリのスペルを修正するオプションです。各語が候補を得て、候補の組み合わせでよい順に collation を作り、その collation で検索します。[検索の中のスペル修正](../laurus/spelling_correction.md#検索の中のスペル修正)を参照してください。値は、HTTP ゲートウェイの `"spell_correction"` のキーを camelCase にして任意に持つオブジェクト（`SpellCorrectionOptions`）です。省いたキー、`undefined` や `null` にしたキーは既定値になり、`{}` は既定値で修正します。

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `field` | スキーマの最初のデフォルトのフィールド | クエリの中のフィールドの無い語を調べるフィールド。索引済みの Text フィールドでなければならない |
| `suggestBelow` | `10` | 検索の件数がこれ未満のとき、各語が候補を得る。`0` では候補を求めない |
| `replaceBelow` | `0` | 検索の件数がこれ未満で、collation で文書が見つかったとき、レスポンスの結果と件数を、最初に見つかった collation のものにする |
| `maxCollations` | `1` | 返す collation の最大数。1 以上。どれも文書を見つけたもの |
| `maxCollationTries` | `1` | collation を探すために、候補の組み合わせを、よい順にいくつ取り出すか。1 以上で、エンジンの上限（既定値は 100）以下。クエリ文字列を変える組み合わせは、それぞれ検索する。組み合わせを増やすには、`numSug` を 2 以上にする |
| `breakWords` | `false` | 語を、そのフィールドのターム 2 つに分ける候補も出すか（"icecream" を "ice cream" に。collation では句にする）。Solr の `WordBreakSolrSpellChecker` と同じ（Issue #1998。[語の分割と結合](../laurus/spelling_correction.md#語の分割と結合)） |
| `combineWords` | `false` | 隣り合う 2 語を、そのフィールドのターム 1 つにつなぐ候補も出すか（"ice cream" を "icecream" に。Issue #1998） |
| `languageModel` | なし（Solr の順） | 試す collation を、shingle のフィールドの n-gram の言語モデルで並べる（Issue #2004。[言語モデルの順](../laurus/spelling_correction.md#言語モデルの順)）。オブジェクト（`LanguageModelOptions`）は、必須の `field`（n-gram を数える shingle の索引済みの Text フィールド）と、`smoothing`（[`suggestPhrase`](#句の修正候補) と同じ）、`realWordErrorLikelihood`（`0.95`）、`maxErrors`（1 以上なら数、1 未満ならクエリの単語の数に対する割合。既定ではすべての単語）、`gramSize`（フィールドの shingle フィルターの `max_shingle_size`。無ければ 1）、`separator`（`" "`）、`confidence`（Issue #2019。書いたままのクエリの点にこれを掛けた値を超える collation だけを試す。既定は制限なし、`readings` のときは 1）を持つ。省いたキー、`undefined`、`null` は既定値になる |
| `readings` | `false` | `languageModel` があるとき、各単語に、そのフィールドで同じ読みの語も修正候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |
| `numSug` | `1` | 1 語あたりの候補の最大数。1 以上。`"always"` モードでは、索引にある語は、これらの候補の前に、それ自身を最初の候補にする |
| `suggestMode`、`maxEdits`、`minPrefix`、`maxInspections`、`accuracy`、`thresholdFrequency`、`minQueryLength`、`maxQueryLength`、`maxQueryFrequency`、`comparator`、`stringDistance` | `suggest` と同じ | [`suggest`](#スペル修正の候補) のオプション。型も同じ |

`search` では `trackTotalHits` の次の 8 番目の引数、`searchBatch` では 7 番目の引数、`SearchRequest` では `spellCorrection` オプションです。候補の例と同じ 4 つの chunk に対しては、次のようになります。

```javascript
const request = new SearchRequest({
  queryDsl: "body:ownrship body:ruls",
  trackTotalHits: true,
  spellCorrection: { replaceBelow: 1 },
});
const response = await index.searchWithRequest(request);
console.log(JSON.stringify(response.spellCorrection));
// {"suggestions":[{"field":"body","token":"ownrship","startOffset":5,"endOffset":13,"suggestions":[{"word":"ownership","score":0.875,"freq":1}]},{"field":"body","token":"ruls","startOffset":19,"endOffset":23,"suggestions":[{"word":"rules","score":0.75,"freq":1}]}],"collations":[{"query":"body:ownership body:rules","corrections":[{"token":"ownrship","startOffset":5,"endOffset":13,"word":"ownership"},{"token":"ruls","startOffset":19,"endOffset":23,"word":"rules"}],"totalHits":{"value":1,"relation":"eq"}}],"replaced":true}
console.log(JSON.stringify(response.results.map((r) => r.id))); // ["manual"]
```

クエリに一致する文書は無いので、各語が、クエリ文字列の中のバイトの位置とともに候補を得ます。collation は 1 件の文書を見つけ、`replaceBelow` が 1 なので、その結果がレスポンスの結果になります。各 collation は、修正したクエリ `query`、`trackTotalHits` の求めに従って数えた総ヒット数 `totalHits`（総数を求めないときはありません）、collation を作った修正 `corrections` を持ちます。レスポンスの `spellCorrection` は [SearchResponse](#searchresponse) で説明しています。検索が修正を求めなかったときはありません。`searchBatch` は各クエリを修正します。

`numSug` を 2 にすると、「ruls」は「rules」と「rust」を候補に得て、2 つの組み合わせがどちらも文書を見つけます（Issue #1991）。

```javascript
const several = await index.search(
  "body:ownrship body:ruls",
  undefined,
  undefined,
  undefined,
  undefined,
  undefined,
  undefined,
  { numSug: 2, maxCollationTries: 4, maxCollations: 3 },
);
console.log(JSON.stringify(several.spellCorrection.collations.map((c) => c.query)));
// ["body:ownership body:rules","body:ownership body:rust"]
```

`languageModel` は、collation を、Solr の順の代わりに、shingle のフィールドの n-gram の言語モデルの点の順に試します（Issue #2004）。[句の修正候補](#句の修正候補)の索引では、「bxll」は、3 つの文書にある「bell」を、1 つの文書にある「ball」より先に受けるので、Solr の順では「bell game」を先に試します。shingle のフィールドは「ball game」を持つので、言語モデルではこちらを先に試します。

```javascript
const correction = { numSug: 2, maxCollations: 2, maxCollationTries: 2 };
const queries = (response) => response.spellCorrection.collations.map((c) => c.query);
const search = (query, spellCorrection) =>
  index.search(query, undefined, undefined, undefined, undefined, undefined, undefined, spellCorrection);
console.log(JSON.stringify(queries(await search("bxll game", correction))));
// ["bell game","ball game"]
console.log(JSON.stringify(queries(await search("bxll game", {
  ...correction,
  languageModel: { field: "title_shingles" },
}))));
// ["ball game","bell game"]
```

数の設定（`numSug` など）と `maxCollations`、`maxCollationTries`、`suggestBelow`、`replaceBelow` は、ほかの整数の引数と同じく、0 から 4294967295 までの整数です。オブジェクトは `suggest` のオプションと同じように読みます。オブジェクトでない値は code `ObjectExpected` で reject します。受けないキー、型の違う値、範囲外の数は code `InvalidArg` で reject し、エラーは `spellCorrection` を示します（数なら `spellCorrection.numSug`、言語モデルのキーなら `spellCorrection.languageModel`）。受けないキーでも、`undefined` か `null` なら、HTTP ゲートウェイと同じく報告しません。laurus が読まないモード・並べ方・文字列の距離の名前と、エンジンが断る値は、`suggest` と同じくエンジンのエラーで reject します。

```text
Error: Index.search: spellCorrection: unknown field `size`, expected one of `field`, `suggestBelow`, `replaceBelow`, `maxCollations`, `maxCollationTries`, `breakWords`, `combineWords`, `languageModel`, `readings`, `numSug`, `suggestMode`, `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, `thresholdFrequency`, `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `comparator`, `stringDistance`
Error: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

`search` のクエリは DSL 文字列で、修正はそれを読みます。`SearchRequest` には `queryDsl` が必要です（エンジンは、クエリオブジェクトの修正を断ります）。

### WAL 同期ポリシー / 永続性

永続インデックスでは、すべての書き込みが先行書き込みログ（WAL）に追記されます。
デフォルトでは**すべての**書き込みが自分のレコードの `fsync` を待つため、Promise が
解決した時点で各書き込みは完全に永続化されます。`Index.create` はオプションの
`walSyncPolicy` を受け付け、永続性を一部犠牲にして書き込みスループットを
向上させることができます。また `flushWal()` で必要なときに永続性バリアを
強制できます。

```typescript
class WalSyncPolicy {
  static perRecord(): WalSyncPolicy;
  static group(
    maxRecords?: number,
    maxBytes?: number,
    maxIntervalMs?: number,
  ): WalSyncPolicy;
}
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `WalSyncPolicy.perRecord()` | デフォルト。書き込みは、返る前に `fsync` されます。同時に待つ書き込みは 1 回の `fsync` を分け合います。 |
| `WalSyncPolicy.group(...)` | グループコミット。複数の書き込みにまたがって `fsync` をまとめます。 |

`group(...)` のパラメータ（引数を省略するとそのデフォルトを維持）:

| パラメータ | デフォルト | 説明 |
| :--- | :--- | :--- |
| `maxRecords` | `1024` | この件数のレコードが蓄積されたらフラッシュします。 |
| `maxBytes` | `1048576`（1 MiB） | この量の未同期バイトが蓄積されたらフラッシュします。 |
| `maxIntervalMs` | なし | 任意の定期フラッシュタイマー（ミリ秒）。省略するとタイマー無効。`0`（または `1` 未満の値）はタイマーを動かさず、append ごとに sync します。 |

グループコミットでは、`maxRecords` または `maxBytes` の**いずれか**に達した
時点で WAL がフラッシュされ、`commit()` 時にも必ずフラッシュされます。
クラッシュ時には最後の未同期バッチまでを失う可能性があります — これは
SQLite の `synchronous = NORMAL` と同じトレードオフです。完全な `commit()` を
行わずにこれまで書き込んだ内容をディスクへ強制するには `flushWal()` を
呼び出します。

| メソッド | 説明 |
| :--- | :--- |
| `flushWal()` | 今すぐ WAL の永続性バリアを強制します。`Promise<void>` を返します。 |

```javascript
import { Index, WalSyncPolicy } from "laurus-nodejs";

// 1 秒の定期フラッシュタイマー付きでグループコミットを有効化します。
const policy = WalSyncPolicy.group(4096, undefined, 1000);
const index = await Index.create("./myindex", schema, policy);

for (let i = 0; i < 10000; i++) {
  await index.putDocument(`doc${i}`, { title: `Document ${i}` });
}

// まだコミットせずに永続性バリアを強制します。
await index.flushWal();

await index.commit(); // WAL もフラッシュされます
```

`walSyncPolicy` を省略する（または `WalSyncPolicy.perRecord()` を渡す）と、
デフォルトの完全に永続的な動作が維持されます。

### コミットポリシー / 自動コミット

デフォルトでは呼び出し側がすべての `commit()` を駆動するため、保留中の変更は
明示的に呼び出したときにのみ検索可能になります。`Index.create` はオプションの
`commitPolicy` を受け付け、代わりに取り込み駆動のタイミングでエンジンに自動
コミットさせることができます。これにより明示的な `commit()` なしで書き込みが
実体化されます。

```typescript
class CommitPolicy {
  static manual(): CommitPolicy;
  static everyDocs(n: number): CommitPolicy;
  static intervalMs(ms: number): CommitPolicy;
}
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `CommitPolicy.manual()` | デフォルト。自動コミットなし。呼び出し側がすべての `commit()` を駆動します。 |
| `CommitPolicy.everyDocs(n)` | 適用されたドキュメント `n` 件ごとに自動コミットします。 |
| `CommitPolicy.intervalMs(ms)` | バックグラウンドタイマーにより少なくとも `ms` ミリ秒ごとに自動コミットします（デフォルト: なし）。`0` で自動コミット無効。**ネイティブ専用**。wasm では no-op（バックグラウンドスレッドがないため）。 |

`everyDocs(n)` では、エンジンは適用されたドキュメント `n` 件ごとにコミットし、
その件数は単発・バッチ両方の取り込みにまたがって数えられます — 1 つのバッチ
**内部**でもドキュメント `n` 件ごとにコミットされます。`everyDocs(0)` は有効で
自動コミットを無効化し、`CommitPolicy.manual()` と等価です。

`intervalMs(ms)` は `everyDocs(n)` の時間ベース版です。バックグラウンドタイマー
が少なくとも `ms` ミリ秒ごとに自動コミットするため、取り込みがアイドル状態でも
末尾の部分的なバッチが実体化されます。これは**ネイティブ専用**です — wasm には
バックグラウンドスレッドがないため、エンジンは `intervalMs` を no-op として扱い
ます（ファクトリは値を構築しますが、WebAssembly ではタイマーによるコミットは
発生しません）。

`commitPolicy` は `walSyncPolicy` と直交します。`walSyncPolicy` は WAL の
`fsync` 永続性を制御するのに対し、`commitPolicy` は保留中の変更を検索可能な
コミットへ**いつ**実体化するかを制御します。両者は自由に組み合わせられます。

```javascript
import { Index, CommitPolicy } from "laurus-nodejs";

// 適用されたドキュメント 1000 件ごとに自動コミットします。
const index = await Index.create(
  null,
  schema,
  undefined,
  CommitPolicy.everyDocs(1000),
);

for (let i = 0; i < 10000; i++) {
  await index.putDocument(`doc${i}`, { title: `Document ${i}` });
}
// エンジンはすでに 10 回コミット済みです。明示的な commit() は不要です。
```

`commitPolicy` を省略する（または `CommitPolicy.manual()` を渡す）と、
デフォルトの呼び出し側駆動のコミット動作が維持されます。

### クエリのキャッシュの上限

検索は、読んだものと計算したものを残し、次の検索で使い回します。`queryCacheLimits` は、
それに使うメモリの上限をバイト数で指定します。どちらの上限も、セグメントがいくつ
あっても、インデックス全体に対するものです（Issue #2105）。

```typescript
class QueryCacheLimits {
  constructor(maxCacheMemory?: number, maxFilterCacheMemory?: number);
  get maxCacheMemory(): number;
  get maxFilterCacheMemory(): number;
}
```

| パラメータ | デフォルト | 説明 |
| :--- | :--- | :--- |
| `maxCacheMemory` | 512 MiB | 検索した語の posting list と統計が使うメモリの上限。増やす目安は [Posting キャッシュ](../concepts/search/lexical_search.md#posting-キャッシュposting-cache) を参照してください。 |
| `maxFilterCacheMemory` | 128 MiB | filter がマッチしたドキュメントが使うメモリの上限。入る filter の数は [フィルタ結果キャッシュ](../concepts/search/lexical_search.md#フィルタ結果キャッシュfilter-result-cache) を参照してください。 |

省略した上限はデフォルトのままです。`0` にするとキャッシュを使いません。検索で
見つかるドキュメントは同じですが、毎回すべてを読み、計算し直します。メモリを先に
確保することはありません。上限はインデックスに保存されないので、開くたびに渡して
ください。

上限は、0 から `Number.MAX_SAFE_INTEGER` までの整数です。それ以外の値は
`InvalidArg` のエラーになります。

```text
QueryCacheLimits: maxCacheMemory must be an integer from 0 to 9007199254740991, got -1
```

```javascript
import { Index, QueryCacheLimits } from "laurus-nodejs";

// posting list と語の統計に 1 GiB まで使います。
const limits = new QueryCacheLimits(1024 * 1024 * 1024);
const index = await Index.create("./myindex", undefined, undefined, undefined, limits);

console.log(limits.maxCacheMemory, limits.maxFilterCacheMemory);
// 1073741824 134217728
```

---

## Schema

`Index` のフィールドとインデックス型を定義します。

```typescript
class Schema {
  constructor();
}
```

### フィールドメソッド

| メソッド | 説明 |
| :--- | :--- |
| `addTextField(name, stored?, indexed?, termVectors?, docValues?, analyzer?, multiValued?, positionIncrementGap?, highlightOffsets?, readings?)` | 全文検索フィールド（転置インデックス、BM25）。`docValues` は値を DocValues（ソート・ファセット・集計が読み取る列指向ストア）にもコピーするかどうかを制御します（Issue #1047、デフォルト `true`）。`stored` も `true` の場合のみ有効です。`multiValued: true` で文字列の配列を受け付けます（Issue #1175）: term クエリはいずれかの要素がタームを含めばマッチし、フレーズクエリは slop が `positionIncrementGap`（デフォルト 100。`0` にすると要素を連結したものとして付番）に達しない限り 2 つの要素をまたぎません。値は文字列の配列として読み戻されます。`analyzer` にはパラメータ不要の組込名（`"standard"` / `"english"` / `"keyword"` / `"simple"` / `"noop"`、または `addAnalyzer` で登録したカスタム名）を指定します。Lindera 辞書パスが必要な Japanese プリセットを使う場合は、`lindera` tokenizer を含むカスタム analyzer を登録して、その名前を参照してください。`highlightOffsets` に `true` を渡すと、フィールドのトークンをハイライトのために保存し（Issue #1879）、検索は hit ごとに本文を解析し直さずにハイライトします。効くのは、indexed かつ stored のフィールドだけです。最後の引数 `readings` に `true` を渡すと、フィールドの語がどう読まれたかを記録し（Issue #2019）、綴りの訂正が、打った語と同じ読みの語を候補にできるようにします。アナライザが読みを出す必要があり（`reading` を設定した `lindera` tokenizer）、効くのは indexed のフィールドだけです。 |
| `addIntegerField(name, stored?, indexed?, multiValued?, docValues?)` | 64 ビット整数フィールド。`multiValued: true` で整数配列を受け付け（範囲クエリは "any match"）。`docValues` は上記を参照。 |
| `addFloatField(name, stored?, indexed?, multiValued?, docValues?)` | 64 ビット浮動小数点フィールド。`multiValued: true` で浮動小数点配列を受け付け（範囲クエリは "any match"）。`docValues` は上記を参照。 |
| `addBooleanField(name, stored?, indexed?, multiValued?, docValues?)` | 真偽値フィールド。`multiValued: true` で真偽値の配列を受け付け（`flags:true` のような term クエリはいずれかの要素が値と等しければマッチ。値は真偽値の配列として読み戻されます）。`docValues` は上記を参照。 |
| `addBytesField(name, stored?, multiValued?)` | バイナリデータフィールド。`docValues` オプションはありません —— `Bytes` の値は設定にかかわらず DocValues に一切書き込まれないためです。`multiValued: true` を渡すと base64 文字列の配列を受け付け（Issue #1176）、単一の base64 文字列と同じ方法でスキーマ対応の変換が要素ごとにデコードします。`Bytes` はそもそもインデックスされないため、他の `multiValued` オプションと異なりクエリ一致の意味論はなく、保存時の形と取り込み時の許容個数を変えるだけです。値は MIME を落としたバイト整数配列の配列として読み戻され、スカラーフィールドと同じ入出力の非対称性を持ちます。 |
| `addGeoField(name, stored?, indexed?, multiValued?, docValues?)` | 地理座標フィールド。`multiValued: true` で `{ lat, lon }` オブジェクトの配列を受け付け（距離 / バウンディングボックスクエリはいずれかのポイントが条件を満たせばマッチ）。`docValues` は上記を参照。 |
| `addGeo3dField(name, stored?, indexed?, multiValued?, docValues?)` | 3D ECEF カルテシアン座標フィールド（x, y, z はメートル）。`multiValued: true` で `{ x, y, z }` オブジェクトの配列を受け付け（距離 / バウンディングボックス / nearest クエリはいずれかのポイントが条件を満たせばマッチ）。詳細は [Geo3d の概念](../concepts/geo3d.md)。`docValues` は上記を参照。 |
| `addDatetimeField(name, stored?, indexed?, multiValued?, docValues?)` | UTC 日時フィールド。`multiValued: true` で RFC 3339 文字列の配列を受け付け（範囲クエリはいずれかの時刻が条件を満たせばマッチ。値は UTC に正規化した RFC 3339 文字列の配列として読み戻されます）。`docValues` は上記を参照。 |
| `addHnswField(name, dimension, distance?, m?, efConstruction?, defaultEfSearch?, embedder?, quantizer?, subvectorCount?, rerankStorage?, pqCodebookPath?, baseWeight?)` | HNSW ベクトルフィールド。`baseWeight` は他の vector フィールドと同時に検索されたときの相対的なスコアリング優先度（Issue #1084）。[ウェイト](../concepts/search/vector_search.md#ウェイト)を参照。 |
| `addFlatField(name, dimension, distance?, embedder?, baseWeight?, quantizer?)` | Flat（全探索）ベクトルフィールド。 |
| `addIvfField(name, dimension, distance?, nClusters?, nProbe?, embedder?, baseWeight?, quantizer?)` | IVF ベクトルフィールド。 |
| `addMultiVectorField(name, dimension, distance?, embedder?, storage?, poolFactor?)` | 文書ごとに可変個のトークンベクトルを保持する MultiVector フィールド。[late interaction による再採点](#late-interaction-による再採点rescore)に使います（Issue #1351）。[MultiVector フィールド](../concepts/schema_and_fields.md#multivector-フィールド)を参照。`dimension` は各トークンベクトルの次元で、0 より大きくなければなりません。`distance` は `"cosine"`（デフォルト）または `"dot_product"` です。どちらもフィールド追加時に検証され、不正なら code `InvalidArg` の例外を投げます。`storage` はトークンベクトルのディスク上の要素種別を指定します（Issue #1346）— `"f32"`（デフォルト、正確）、`"f16"`（2倍小さい）、`"int8"`（約4倍小さい）、`"binary"`（32倍小さい、要素あたり 1 bit。`"cosine"` が必要）のいずれかで、認識できない値や `"dot_product"` との `"binary"` も例外を投げます。`poolFactor` は、インデックス時に似たトークンベクトルを平均して、各文書のトークンベクトルを約 `1 / poolFactor` に減らします（デフォルト `1` はすべて保存、`0` は `InvalidArg` の例外）。[Token pooling](../concepts/indexing/vector_indexing.md#token-pooling) を参照。`embedder` にはトークン単位の Embedder（`"candle_colbert"`）の名前を指定し、テキスト値と再採点のクエリテキストを埋め込みます。このフィールド単体では検索できず、トークンベクトルは保存されないため、`getDocuments` や検索結果には含まれません。 |
| `addEmbedder(name, config)` | 名前付き Embedder を登録。[Embedder](#embedder)を参照。 |
| `addAnalyzer(name, tokenizer, charFilters?, tokenFilters?)` | カスタムアナライザ定義を登録します。`tokenizer` は必須、`charFilters`/`tokenFilters` は省略可能なオブジェクトの配列です。各オブジェクトはスキーマ TOML/JSON 形式と同じ `{ type: "...", ... }` 形式で、キーは snake_case のままです（下記参照）。組み込みアナライザ用に予約された名前（`standard`、`keyword`、`english`、`simple`、`noop`）は例外になり、その名前を定義したスキーマ（`fromToml` で読み込んだものなど）で新しいインデックスを `Index.create` する場合も同じです。正規表現の妥当性など意味的な検証は、このメソッド呼び出し時点ではなく `Index` 構築時に行われます。 |
| `analyzerNames()` | `addAnalyzer` で登録された、または TOML から読み込まれたカスタムアナライザの名前一覧を返します。 |
| `Schema.fromToml(tomlStr)` *(静的メソッド)* | `laurus-cli create index --schema` と同じ形式の TOML 文字列からスキーマを読み込みます。 |
| `Schema.fromTomlFile(path)` *(静的メソッド)* | TOML ファイルからスキーマを読み込みます。 |
| `toToml()` | このスキーマを `laurus-cli` と同じ形式の TOML 文字列にシリアライズします。 |
| `toTomlFile(path)` | このスキーマを TOML ファイルに書き込みます。 |
| `setDefaultFields(fields)` | デフォルト検索フィールドを設定。 |
| `setDynamicFieldPolicy(policy)` | 未宣言フィールドの扱いを設定。`policy` は `"strict"` / `"dynamic"`（デフォルト）/ `"ignore"`。詳細は下記を参照。 |
| `dynamicFieldPolicy()` | 現在のポリシーを小文字の文字列で返す。 |
| `fieldNames()` | 全フィールド名を返す。 |
| `toString()` | スキーマの文字列表現（`"Schema(fields=[...])"` 形式）を返す。 |

**ベクトル量子化とリランクストレージ**（HNSW フィールド。`quantizer` は Flat・IVF フィールドでも指定可）:

- `quantizer` — `"scalar_8bit"`（デフォルト、4 倍圧縮）、`"float16"`（IEEE 754 半精度、2 倍圧縮、学習不要。Issue #623）、または高圧縮率の `"product_quantization"`。Product quantization では `subvectorCount`（`dimension` を割り切れる値）が必須です。`addFlatField` と `addIvfField` は `quantizer` を最後の引数に取り、`"scalar_8bit"` と `"float16"` を受け付けます。`"product_quantization"` は HNSW 専用で、これらのメソッドでは例外を投げます。
- `rerankStorage` — `"f32"` を指定すると完全精度の `*.hnsw.f32` サイドカーを書き出し、厳密な Stage-2 リランクを有効化します。省略すると int8 のみのセグメントを維持します。
- `pqCodebookPath` — 共有 PQ codebook のストレージ相対ファイル名（Issue #631）。`laurus train pq-codebook` CLI コマンドで一度だけ学習します。`quantizer: "product_quantization"` との組み合わせでのみ意味を持ち、以後の commit は segment ごとの k-means 再学習の代わりに学習済み codebook で encode します。省略すると segment ごとの学習を維持します。

上記のどの `add*Field` メソッドも、`name` が `_`（`_id` を除く）で始まる場合と、`:` を含む場合は例外を投げ、フィールドを追加しない。`fromToml` / `fromTomlFile` で読み込んだスキーマはそのようなフィールドを引き続き受け付けるため、永続化済みのスキーマも読み込めるが、そこから新しい `Index` を作成すると例外を投げる。`:` を含むフィールド名をスキーマかセグメントに持つ既存のインデックスを開くときも、例外を投げる。詳細は[フィールド命名規則](../laurus-cli/schema_format.md#フィールド命名規則)を参照。

スキーマのフォーマットが宣言していないキーは、黙ってデフォルト値のままにされるのではなく、キーを名指しする例外になる（Issue #1700）。`addAnalyzer` のコンポーネント（`{ type: "lowercase", words: ["the"] }` のように、引数を取らないコンポーネントも同じ）、`addEmbedder` の `config`、`fromToml` / `fromTomlFile` の TOML が対象で、エラーは ``invalid tokenizer: unknown field `gap` ...`` のようになる。`schema.toml` にそのようなキーがあるインデックス（手で書き換えたもの、新しい版の laurus が書いたもの）も開けず、メッセージはファイルとキーを名指しする。

#### Dynamic field policy（動的フィールドポリシー）

ドキュメントに含まれるがスキーマに宣言されていないフィールドの扱いを制御します:

- `"strict"` — ドキュメントを拒否
- `"dynamic"`（デフォルト）— 各未宣言フィールドの型を推論してスキーマに追加。**警告**: integer フィールドに入ってきた float 値は静かに切り捨てられます（`3.14` → `3`）。厳密さが必要なら `"strict"` を使用してください
- `"ignore"` — 未宣言フィールドを静かに破棄

詳細な挙動マトリクスは [スキーマとフィールド](../concepts/schema_and_fields.md#動的スキーマ) を参照してください。

### アナライザコンポーネント

`addAnalyzer(name, tokenizer, charFilters?, tokenFilters?)` と
`[analyzers.<name>]` TOML セクションで使用します。`tokenizer` は単一のオブジェクト、
`charFilters`/`tokenFilters` はオブジェクトの配列で、配列の順序どおりに適用されます。

各コンポーネントの説明を含む正規のリファレンスは [スキーマフォーマットリファレンス → アナライザ](../laurus-cli/schema_format.md#アナライザ) を参照してください。

**トークナイザ**（`tokenizer`、必ず1つ）:

| `type` | 必須キー | 省略可能キー |
| :--- | :--- | :--- |
| `"whitespace"` | -- | -- |
| `"unicode_word"` | -- | -- |
| `"regex"` | -- | `pattern`（デフォルト `\w+`）、`gaps`（デフォルト `false`） |
| `"ngram"` | `min_gram`、`max_gram` | -- |
| `"lindera"` | `mode`、`dict` | `user_dict`、`reading` |
| `"whole"` | -- | -- |

**文字フィルタ**（`charFilters`、トークン化前の生テキストに適用）:

| `type` | 必須キー | 省略可能キー |
| :--- | :--- | :--- |
| `"unicode_normalization"` | `form`（`"nfc"`/`"nfd"`/`"nfkc"`/`"nfkd"`） | -- |
| `"pattern_replace"` | `pattern`、`replacement` | -- |
| `"mapping"` | `mapping`（置換用のオブジェクト） | -- |
| `"japanese_iteration_mark"` | -- | `kanji`（デフォルト `true`）、`kana`（デフォルト `true`） |

**トークンフィルタ**（`tokenFilters`、トークン化後のトークン列に適用）:

| `type` | 必須キー | 省略可能キー |
| :--- | :--- | :--- |
| `"lowercase"` | -- | -- |
| `"stop"` | -- | `words`（デフォルト: 英語のストップワード）、`remove_stopped`（デフォルト `true`。`false` なら後ろの `"shingle"` のために印を付ける。Issue #2004） |
| `"stem"` | -- | `stem_type`（`"porter"`/`"simple"`/`"identity"`） |
| `"boost"` | `boost` | -- |
| `"limit"` | `limit` | -- |
| `"strip"` | -- | -- |
| `"remove_empty"` | -- | -- |
| `"flatten_graph"` | -- | -- |
| `"shingle"` | -- | `min_shingle_size`、`max_shingle_size`、`output_unigrams`、`output_unigrams_if_no_shingles`、`token_separator`、`filler_token`（Issue #2004。[スキーマの形式](../laurus-cli/schema_format.md#トークンフィルタ)を参照） |

```javascript
const schema = new Schema();
schema.addAnalyzer(
  "ja_ipadic",
  { type: "lindera", mode: "normal", dict: "/var/lib/lindera/ipadic" },
  [
    { type: "unicode_normalization", form: "nfkc" },
    { type: "japanese_iteration_mark" },
  ],
  [{ type: "lowercase" }],
);
schema.addTextField("title", true, true, true, true, "ja_ipadic");
```

### Embedder

`addEmbedder(name, config)` と `[embedders.<name>]` TOML セクションで使用します。
`config` は `type` キーでバックエンドを選ぶオブジェクトです。アナライザ
コンポーネントと同じく、キーはスキーマ TOML/JSON 形式に合わせて snake_case の
ままです。

各タイプの正規の説明は [スキーマフォーマットリファレンス → エンベダー](../laurus-cli/schema_format.md#エンベダー) を参照してください。

| `type` | 必須キー | 省略可能キー | フィーチャーフラグ |
| :--- | :--- | :--- | :--- |
| `"precomputed"` | -- | -- | *（常に利用可能）* |
| `"candle_bert"` | `model` | -- | `embeddings-candle` |
| `"candle_clip"` | `model` | -- | `embeddings-multimodal` |
| `"openai"` | `model` | -- | `embeddings-openai` |
| `"candle_colbert"` | `model` | `revision`、`query_maxlen`、`doc_maxlen` | `embeddings-candle` |

`"candle_colbert"` は BERT ベースの ColBERT チェックポイント（`"colbert-ir/colbertv2.0"`
など）を実行してトークンごとに 1 本のベクトルを出力するため、MultiVector
フィールド（`addMultiVectorField`）でしか使えません。逆に MultiVector フィールドが
受け付けるのは `"candle_colbert"` か `"precomputed"` だけで、それ以外の組み合わせでは
`Index.create` が例外を投げます。`revision` はモデルリポジトリのブランチ・タグ・
コミットを固定します（再埋め込みで同じベクトルを再現できるよう、コミットを
固定してください）。`query_maxlen` と `doc_maxlen` はチェックポイントのクエリ長と
文書長（トークン数）を上書きします。

`addEmbedder` は、`config` がオブジェクトでない場合は `embedder config must be an object`、
`type` が無いか未知の値である場合や必須キーが無い場合は `invalid embedder config: ...`
の例外を投げます。バインディングのビルドで有効にしていないフィーチャーフラグの
タイプも登録はできますが、`Index.create` が例外を投げます。

```javascript
const schema = new Schema();
schema.addEmbedder("colbert", {
  type: "candle_colbert",
  model: "answerdotai/answerai-colbert-small-v1",
  revision: "934fa8bb4ce2284f4c2baa232d81aca4d076fa5e",
});
schema.addTextField("body");
schema.addMultiVectorField("body_colbert", 96, "cosine", "colbert");
```

### 距離指標

| 値 | 説明 |
| :--- | :--- |
| `"cosine"` | コサイン類似度（デフォルト） |
| `"euclidean"` | ユークリッド距離 |
| `"dot_product"` | 内積 |
| `"manhattan"` | マンハッタン距離 |
| `"angular"` | 角度距離 |

---

## クエリクラス

### TermQuery

```typescript
new TermQuery(field: string, term: string)
```

指定フィールドで完全一致する Term を含むドキュメントにマッチ。

### PhraseQuery

```typescript
new PhraseQuery(field: string, terms: string[])
```

指定順序で Term を含むドキュメントにマッチ。

### FuzzyQuery

```typescript
new FuzzyQuery(field: string, term: string, maxEdits?: number)
```

最大 `maxEdits` 編集距離までの近似マッチ（デフォルト 2）。

### WildcardQuery

```typescript
new WildcardQuery(field: string, pattern: string)
```

パターンマッチ。`*` は任意の文字列、`?` は任意の1文字に、改行も含めて一致します。バックスラッシュは次の1文字をそのままの文字にするので、`"te\\*"` は `te*` に一致します。

### NumericRangeQuery

```typescript
new NumericRangeQuery(
  field: string,
  min?: number | null,
  max?: number | null,
  numericType?: "integer" | "float",
)
```

`[min, max]` 範囲の数値にマッチします。`null`（または省略）で開放端。
`numericType` は内部の範囲型を選択します（`"integer"`（デフォルト）または
`"float"`）。それ以外の値は例外をスローします。整数の範囲は、小数の境界を
切り捨てます。境界は数として比べるので、`max` の `Infinity` は `null` と同じ
文書に一致します。`NaN` の境界はどの値にも一致しないので、検索が例外を
スローします。

### DateTimeRangeQuery

```typescript
new DateTimeRangeQuery(
  field: string,
  min?: string | null,
  max?: string | null,
)
```

`[min, max]` 範囲（両端を含む）の `DateTime` 値にマッチします。`null`（または省略）で
開放端。境界は Query DSL が受け付ける任意の形式の文字列リテラルです: RFC 3339
（`"2024-01-01T09:00:00+09:00"`、UTC に正規化）、オフセットなしの
`"YYYY-MM-DDTHH:MM:SS[.fff]"`（UTC）、または `"YYYY-MM-DD"`（その日の 0 時 UTC）。
`Date` は `date.toISOString()` で渡します。不正な境界は構築時に `Error` を
スローします。`BooleanQuery.mustDateTimeRange` / `shouldDateTimeRange` /
`mustNotDateTimeRange` および `SearchRequest.setLexicalDateTimeRange` /
`setFilterDateTimeRange` で句として設定します。

### GeoDistanceQuery

```typescript
GeoDistanceQuery.withinRadius(
  field: string, lat: number, lon: number, distanceM: number,
): GeoDistanceQuery
```

地理的距離検索（半径指定）。

### GeoBoundingBoxQuery

```typescript
GeoBoundingBoxQuery.withinBoundingBox(
  field: string,
  minLat: number, minLon: number,
  maxLat: number, maxLon: number,
): GeoBoundingBoxQuery
```

地理的バウンディングボックス検索。

`minLon > maxLon` のときは、ボックスが日付変更線（±180°）をまたぎます。`minLon` から東へ、
±180° を通って `maxLon` までの範囲です（GeoJSON、RFC 7946 と同じ規約）。端がちょうど
±180° のときは、もう一方の符号で保存された点にもマッチします。

### GeoNearestQuery

```typescript
GeoNearestQuery.kNearest(
  field: string, lat: number, lon: number,
  k: number,
  maxRadiusM?: number,
): GeoNearestQuery
```

`Geo` フィールドへの k 最近傍検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_nearest` と同じです（Issue #2142）。`(lat, lon)` に最も近い `k` 件を返します。
Boolean クエリでほかの句と並べると、それらの句に合うドキュメントの中から選びます
（[どの句が効くか](../concepts/search/lexical_search.md#geonearestquery)）。
`maxRadiusM` メートルより遠いドキュメントは返しません。`d` メートル離れた
ドキュメントの点数は `1 / (1 + d / 1000)` です。

緯度か経度が範囲外のときと、`k` が 0 から 4294967295 までの整数でないときは、
クエリを作る時点で例外を投げます。

```javascript
// 東京駅に近いカフェ 10 件。5 km より遠いものは含まない
const bq = new BooleanQuery();
bq.mustTerm(new TermQuery("category", "cafe"));
bq.mustGeoNearest(
  GeoNearestQuery.kNearest("location", 35.6812, 139.7671, 10, 5_000.0),
);
const req = new SearchRequest({ limit: 10 });
req.setLexicalBoolean(bq);
const { results } = await index.searchWithRequest(req);
```

### GeoPolygonQuery

```typescript
GeoPolygonQuery.withinPolygon(
  field: string,
  exterior: { lat: number; lon: number }[],
  holes?: { lat: number; lon: number }[][],
): GeoPolygonQuery
```

`Geo` フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_polygon` と同じです。外周の中にあり、どの穴の中にもない点を持つドキュメントを
返します。外周の上の点はマッチし、穴の辺の上の点はマッチしません。どの一致も点数は
1.0 です。

頂点は、ドキュメントの点と同じ `{ lat, lon }` のオブジェクトです。環は、最後の頂点が
最初の頂点と違えば閉じられます。辺は 2 つの頂点の間の近いほう（経度の差が 180° 以下の
ほう）を通るので、多角形は日付変更線をまたげます。

頂点が `{ lat, lon }` のオブジェクトでない、環の異なる頂点が 3 つ未満、緯度か経度が
範囲外、経度の差がちょうど 180° の辺がある、環が極を囲む、のどれかのときは、クエリを
作る時点で例外を投げます。

```javascript
const q = GeoPolygonQuery.withinPolygon(
  "location",
  [
    { lat: 35.0, lon: 139.0 }, { lat: 35.0, lon: 140.0 },
    { lat: 36.0, lon: 140.0 }, { lat: 36.0, lon: 139.0 },
  ],
  [[
    { lat: 35.4, lon: 139.4 }, { lat: 35.4, lon: 139.6 },
    { lat: 35.6, lon: 139.6 }, { lat: 35.6, lon: 139.4 },
  ]],
);
const req = new SearchRequest({ limit: 10 });
req.setLexicalGeoPolygon(q);
const { results } = await index.searchWithRequest(req);
```

### GeoPolylineQuery

```typescript
GeoPolylineQuery.withinDistance(
  field: string,
  vertices: { lat: number; lon: number }[],
  distanceM: number,
): GeoPolylineQuery
```

`Geo` フィールドへの、折れ線からの距離の検索で、[クエリ DSL](../concepts/query_dsl.md)
の `geo_polyline` と同じです。折れ線から `distanceM` メートル以内の点を持つドキュメントを
返します。距離は `GeoDistanceQuery` と同じく地表の距離（半径 6,371,000 m）です。各辺は
2 つの頂点の間の短いほうの大円の弧で、頂点が 1 つなら点です。点数は、最も近い点の距離を
`d` として `1 - d / distanceM` です。

頂点が `{ lat, lon }` のオブジェクトでない、頂点がない、緯度か経度が範囲外、対蹠点
（とそこから約 640 m 以内の点）を結ぶ辺がある、のどれかのときは、クエリを作る時点で
例外を投げます。対蹠点を結ぶ辺には、間に頂点を置いてください。

### Geo3dDistanceQuery

```typescript
Geo3dDistanceQuery.withinSphere(
  field: string,
  x: number, y: number, z: number,
  distanceM: number,
): Geo3dDistanceQuery
```

3D ECEF 座標フィールドへの球距離検索。中心から `distanceM` メートル以内の `(x, y, z)`
座標を持つドキュメントを返します。ECEF の理論については
[Geo3d の概念](../concepts/geo3d.md) を参照。

### Geo3dBoundingBoxQuery

```typescript
Geo3dBoundingBoxQuery.withinBox(
  field: string,
  minX: number, minY: number, minZ: number,
  maxX: number, maxY: number, maxZ: number,
): Geo3dBoundingBoxQuery
```

軸並行 3D 範囲（AABB）検索。

### Geo3dNearestQuery

```typescript
Geo3dNearestQuery.kNearest(
  field: string,
  x: number, y: number, z: number,
  k: number,
  maxRadiusM?: number,
): Geo3dNearestQuery
```

3D ECEF 座標フィールドへの k 最近傍検索。`(x, y, z)` に最も近い `k` 件を返します。
Boolean クエリでほかの句と並べると、それらの句に合うドキュメントの中から選びます
（[どの句が効くか](../concepts/search/lexical_search.md#geonearestquery)）。
`maxRadiusM` メートルより遠いドキュメントは返しません。

### Geo3dPolylineQuery

```typescript
Geo3dPolylineQuery.withinDistance(
  field: string,
  vertices: { x: number; y: number; z: number }[],
  distanceM: number,
): Geo3dPolylineQuery
```

3D ECEF 座標フィールドへの、折れ線からの距離の検索で、
[クエリ DSL](../concepts/query_dsl.md) の `geo3d_polyline` と同じです。折れ線から
`distanceM` メートル以内の点を持つドキュメントを返します。各辺は 2 つの頂点を結ぶ線分で、
地表の下を通る弦です（[Geo3d の概念](../concepts/geo3d.md) を参照）。頂点が 1 つなら点
です。点数は、最も近い点の距離を `d` として `1 - d / distanceM` です。

頂点は、ドキュメントの点と同じ `{ x, y, z }`（メートル）のオブジェクトです。頂点が
`{ x, y, z }` のオブジェクトでない、頂点がない、座標が有限でない、のどれかのときは、
クエリを作る時点で例外を投げます。

### Geo3dPolygonQuery

```typescript
Geo3dPolygonQuery.withinPolygon(
  field: string,
  exterior: { x: number; y: number; z: number }[],
  holes?: { x: number; y: number; z: number }[][],
): Geo3dPolygonQuery
```

3D ECEF 座標フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo3d_polygon` と同じです。地球の中心から見た点の方向が、外周の中にあり、どの穴の
中にもないドキュメントを、高さによらず返します。外周の上の点はマッチし、穴の辺の上の
点はマッチしません。各辺は中心と 2 つの頂点を通る平面なので、多角形は日付変更線を
またげ、極を囲めます（[Geo3d の概念](../concepts/geo3d.md) を参照）。どの一致も点数は
1.0 です。

頂点は、ドキュメントの点と同じ `{ x, y, z }`（メートル）のオブジェクトです。`holes`
を省くか、`null` か `undefined` を渡すと穴なしです。環は、最後の頂点が最初の頂点と
違えば閉じられます。多角形は半球に収まる必要があります。頂点が `{ x, y, z }` の
オブジェクトでない、座標が有限でない、頂点が中心にある、環の頂点の中心から見た異なる
方向が 3 つ未満、多角形が半球に収まらない、のどれかのときは、クエリを作る時点で例外を
投げます。

### BooleanQuery

```typescript
class BooleanQuery {
  constructor();
  // 各クエリタイプ X について（X は次のいずれか）:
  //   { Term, Phrase, Fuzzy, Wildcard, NumericRange, DateTimeRange,
  //     GeoDistance, GeoBoundingBox, GeoNearest, GeoPolygon, GeoPolyline,
  //     Geo3dDistance, Geo3dBoundingBox, Geo3dNearest, Geo3dPolyline,
  //     Geo3dPolygon, Boolean, Span }
  mustX(query: X): void;
  shouldX(query: X): void;
  mustNotX(query: X): void;
}
```

MUST / SHOULD / MUST_NOT 句による複合ブーリアンクエリ。各句は対応するクエリ
クラスのインスタンスを引数に取ります。例:
`mustTerm(new TermQuery("body", "rust"))` や
`shouldGeo3dNearest(Geo3dNearestQuery.kNearest(...))`。

Node.js バインディングは多態 `must(query)` ではなく 54 個の per-type メソッド
（18 クエリタイプ × 3 極性）を公開しています。これは `js_name` を上書きした
クラスに対する `napi-derive` の `Either<&T, ...>` 引数バリデーションの制限を
回避するためです。

`must` 節はすべて一致する必要があり、`mustNot` 節は一致してはなりません。
`should` 節はスコアリングに寄与し、`must` 節が無い場合は少なくとも1つが
一致する必要があります。

```javascript
const bq = new BooleanQuery();
bq.mustTerm(new TermQuery("body", "programming"));
bq.mustNotTerm(new TermQuery("title", "python"));
bq.shouldFuzzy(new FuzzyQuery("body", "data", 1));
```

### SpanQuery

```typescript
SpanQuery.term(field: string, term: string): SpanQuery
SpanQuery.near(
  field: string, terms: string[],
  slop?: number, ordered?: boolean,
): SpanQuery
SpanQuery.nearSpans(
  field: string, clauses: SpanQuery[],
  slop?: number, ordered?: boolean,
): SpanQuery
SpanQuery.containing(
  field: string, big: SpanQuery, little: SpanQuery,
): SpanQuery
SpanQuery.within(
  field: string,
  include: SpanQuery, exclude: SpanQuery, distance: number,
): SpanQuery
```

位置・近接ベースのスパンクエリ。

### VectorQuery

```typescript
new VectorQuery(field: string, vector: number[])
```

事前計算済み埋め込みベクトルによる最近傍検索。`vector` の成分はすべて有限で、32 ビットの浮動小数点数に収まる値でなければならず、それ以外では検索が `InvalidArg` エラーを投げます（Issue #1573）。長さはフィールドの次元と同じでなければならず、違えば、インデックスの中身によらず検索が `InvalidArg` エラーを投げます（Issue #1575）。

### VectorTextQuery

```typescript
new VectorTextQuery(field: string, text: string)
```

クエリ時にテキストを埋め込みに変換して検索。
インデックスに Embedder の設定が必要。

---

## SearchRequest

高度な制御のための全機能検索リクエスト。

```typescript
interface SearchRequestOptions {
  queryDsl?: string | null;
  limit?: number | null;   // デフォルト 10
  offset?: number | null;  // デフォルト 0
  highlight?: HighlightOptions | null;
  rescore?: RescoreOptions | null;
  groupBy?: GroupByOptions | null;
  trackTotalHits?: number | boolean | null; // 総ヒット数を参照
  spellCorrection?: SpellCorrectionOptions | null; // スペル修正を参照
  sortBy?: SortByOptions | null;         // 並べ替えと距離を参照
  distance?: DistanceFromOptions | null; // 並べ替えと距離を参照
}

class SearchRequest {
  constructor(options?: SearchRequestOptions);
}
```

コンストラクタにはプリミティブな options を渡し、多態クエリ句は下記の
per-type セッターで設定します。`BooleanQuery` 同様、`napi-derive` の
`Either<&T, ...>` バリデーション制限を回避するため per-type 化されています。
`highlight`、`rescore`、`groupBy`、`trackTotalHits`、`spellCorrection`、`sortBy`、`distance` は
プレーンなデータ（クラスインスタンスのユニオンではない）なので、セッターを介さず
`SearchRequestOptions` に直接持たせています。コンストラクタは、`limit` と同じく
`trackTotalHits` を、`search` と同じく `spellCorrection`、`sortBy`、`distance` を
検査します（Issue #1960、#2143）。

options、`highlight`、`rescore`、`groupBy`、`sortBy`、`distance` が受けないキーを渡すと、コンストラクタは
そのキーを名指しして code `InvalidArg` の例外を投げます（Issue #1969）。たとえば
``SearchRequest: unknown field `limt`, expected one of `queryDsl`, `limit`, `offset`, `highlight`, `rescore`, `groupBy`, `trackTotalHits`, `spellCorrection`, `sortBy`, `distance` ``
です。以前は、このようなキーは誤りにならずに捨てられていました。

値が `undefined` か `null` のキーは、受けるキーでも受けないキーでも、HTTP ゲートウェイと
同じく省いたものとして扱います（Issue #1971）。`new SearchRequest({ limit: null,
highlight: null })` は `new SearchRequest({})` と同じです。options、`highlight`、
`rescore`、`groupBy` に数や配列のようなオブジェクトでない値を渡すと、code
`ObjectExpected` の例外になります。たとえば
`SearchRequest: options must be an object, got a number` です。以前は、受けるキーの
`null` は（`trackTotalHits` を除いて）型の合わない値として断られ、options に渡した数、
真偽値、関数は、空の options として受け付けられていました。

### DSL とフュージョンセッター

| メソッド | 説明 |
| :--- | :--- |
| `setQueryDsl(dsl: string)` | DSL 文字列クエリを設定（`queryDsl` オプションと同じ）。ベクトルのセッターと組み合わせられます。両方で検索し、ベクトルクエリは DSL のベクトル部分に加わります（融合はフュージョンのセッター、デフォルトは `RRF(60)`）。`setLexicalX` のセッターと組み合わせると `searchWithRequest` が例外を投げます（Issue #1372）。Lexical の句は DSL に書くか、DSL を使わずに `setLexicalX` を使ってください。 |
| `setRrfFusion(rrf: RRF)` | RRF フュージョンを使用。 |
| `setWeightedSumFusion(ws: WeightedSum)` | 加重和フュージョンを使用。 |

### ベクトルセッター

| メソッド | 説明 |
| :--- | :--- |
| `setVectorQuery(query: VectorQuery)` | 事前計算ベクトルクエリを設定。 |
| `setVectorTextQuery(query: VectorTextQuery)` | テキストベースのベクトルクエリを設定（登録 Embedder で自動埋め込み）。 |

### Lexical セッター（per-type）

`X` を `{ Term, Phrase, Fuzzy, Wildcard, NumericRange, DateTimeRange,
GeoDistance, GeoBoundingBox, GeoNearest, GeoPolygon, GeoPolyline,
Geo3dDistance, Geo3dBoundingBox, Geo3dNearest, Geo3dPolyline, Geo3dPolygon,
Boolean, Span }` の各クエリタイプとして、以下のメソッドが公開されています:

| メソッド | 説明 |
| :--- | :--- |
| `setLexicalX(query: X)` | 明示的なハイブリッドリクエストの Lexical コンポーネントを設定。 |
| `setFilterX(query: X)` | スコアリング後のフィルタコンポーネントを設定。 |

合計 36 個の per-type セッター（18 lexical + 18 filter）に加え、上記の DSL /
ベクトル / フュージョンセッターが利用可能です。例:
`setLexicalNumericRange(q)` / `setFilterNumericRange(q)`、
`setLexicalDateTimeRange(q)` / `setFilterDateTimeRange(q)`。

```javascript
const req = new SearchRequest({ limit: 5 });
req.setLexicalTerm(new TermQuery("title", "rust"));
req.setVectorQuery(new VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]));
req.setRrfFusion(new RRF(60.0));
const { results } = await index.searchWithRequest(req);
```

### ハイライト

`search`、`searchTerm`、`searchBatch`、`SearchRequestOptions` は省略可能な `highlight` オブジェクトを受け付けます（Issue #1134）。

```typescript
interface HighlightOptions {
  fields: string[];
  fragmentSize?: number | null;    // デフォルト 150
  maxFragments?: number | null;    // デフォルト 5
  tag?: string | null;             // デフォルト "mark"
  cssClass?: string | null;
  requireFieldMatch?: boolean | null; // デフォルト true
}
```

必須なのは `fields` のみです。ハイライトは同じ呼び出しに渡したクエリに従い、`stored: true` のテキストフィールドのみハイライト可能です — 保存されていない、テキスト型でない、またはマッチしなかったフィールドは結果の `highlights` オブジェクトに現れません。

オブジェクトが受けないキーを渡すと、そのキーを名指しするメッセージと code `InvalidArg` で reject されます（Issue #1969）。たとえば ``Index.search: unknown field `tagg` in highlight, expected one of `fields`, `fragmentSize`, `maxFragments`, `tag`, `cssClass`, `requireFieldMatch` `` です。値が `undefined` か `null` のキーは、受けるキーでも受けないキーでも、省いたものとして扱います（Issue #1971）。オブジェクトでない値は、code `ObjectExpected` で reject されます。たとえば `Index.search: highlight must be an object, got a string` です。読むのはオブジェクト自身のキーだけです（[オブジェクトの引数](#オブジェクトの引数)を参照）。`rescore` と `groupBy` も、同じようにキーを読みます。

```javascript
const { results } = await index.search("body:rust", 10, 0, { fields: ["body"], tag: "em" });
// results[0].highlights => { body: ["<em>Rust</em> is a systems programming language."] }
```

### Late interaction による再採点（Rescore）

`search`（末尾の `rescore` 引数）と `SearchRequestOptions` は省略可能な `rescore`
オブジェクトを受け付けます（Issue #1351）。lexical・vector・ハイブリッドのどの
第 1 段階の検索でも、上位の結果を
[MultiVector フィールド](../concepts/schema_and_fields.md#multivector-フィールド)
に対する ColBERT 型の late interaction（MaxSim）で並べ替えます。仕組みは
[ベクトル検索 → Late Interaction による再採点（Rescore）](../concepts/search/vector_search.md#late-interaction-による再採点rescore)
を参照してください。

```typescript
// index.d.ts では JsRescoreOptions としてエクスポートされます。
interface RescoreOptions {
  field: string;          // MultiVector フィールド
  vectors?: number[][] | null;   // クエリのトークンベクトル
  text?: string | null;          // フィールドの Embedder で埋め込むクエリテキスト
  windowSize?: number | null;    // デフォルト 100、最大 10,000
}
```

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `string` | -- | 採点に使う MultiVector フィールド。 |
| `vectors` | `number[][]` | -- | クエリのトークンベクトル。1〜1,024 本で、どれもフィールドの次元を持ち、値は有限でなければなりません。文書のトークンベクトルを作ったのと同じモデルで計算してください。 |
| `text` | `string` | -- | クエリテキスト。フィールドのトークン単位の Embedder（`"candle_colbert"`）がクエリとして埋め込みます。空白のみは不可。 |
| `windowSize` | `number` | `100` | 再採点する第 1 段階の上位件数。`1`〜`10,000`。 |

`vectors` と `text` はちょうど一方だけを指定します。そうでない場合、検索は
code `InvalidArg`、メッセージ `rescore needs exactly one of vectors or text`
で reject されます。それ以外の値はエンジンが検索時に検証し、`field` が未知または
MultiVector フィールドでない、`text` が空白のみまたはフィールドにトークン単位の
Embedder が無い、クエリのベクトル数が範囲外または次元が異なる、`windowSize` が
範囲外、のいずれかの場合に code `InvalidArg`、`rescore: ...` を含むメッセージで
reject されます。オブジェクトが受けないキーは、検索の前に code `InvalidArg` で
reject されます（Issue #1969）。たとえば
``Index.search: unknown field `windowsize` in rescore, expected one of `field`, `vectors`, `text`, `windowSize` ``
です。

並び順とスコア:

- 第 1 段階の上位 `windowSize` 件を MaxSim の高い順に並べ替え、再採点された結果の
  `score` はその MaxSim になります。
- ウィンドウ内でフィールドにトークンベクトルを持たない結果が第 1 段階の順で続き、
  最後にウィンドウ外の結果がそのまま続きます。どちらも第 1 段階のスコアを保ち、
  そのスコアは MaxSim と比較できません。

`searchTerm`、`searchVector`、`searchVectorText`、`searchBatch` は `rescore`
引数を取りません。代わりに `SearchRequest` を組み立ててください。`SearchRequest`
はハイブリッドを含むどの第 1 段階でも再採点できます。

```javascript
// DSL 検索を、クエリのトークンベクトルで再採点します。
const { results } = await index.search("title:rust", 10, 0, undefined, {
  field: "tokens",
  vectors: [[1, 0], [0, 1]],
});

// ハイブリッド検索を、クエリテキストで再採点します
// （フィールドに "candle_colbert" の Embedder が必要）。
const req = new SearchRequest({
  limit: 10,
  rescore: { field: "body_colbert", text: "how do lifetimes work", windowSize: 50 },
});
req.setLexicalTerm(new TermQuery("body", "lifetimes"));
req.setVectorQuery(new VectorQuery("body_vec", queryEmbedding));
req.setRrfFusion(new RRF(60.0));
const reranked = (await index.searchWithRequest(req)).results;
```

### 検索結果のグループ化

`search` と `searchBatch`（末尾の `groupBy` 引数）、`SearchRequestOptions` は
省略可能な `groupBy` オブジェクトを受け付けます（Issue #1297）。結果をフィールドの
値でグループ化し、1 つの文書の chunk がページを埋めないようにします。グループ化は、
融合と再採点の後の最終的な順位に対して行い、lexical・vector・ハイブリッドのどの
検索でも同じように動きます。並び順、候補の数、グループの hit が `groupSize` 件に
満たないことがある理由は、[検索結果のグループ化](../concepts/search/result_grouping.md)
を参照してください。

```typescript
// index.d.ts では JsGroupByOptions としてエクスポートされます。
interface GroupByOptions {
  field: string;       // "_id"、または単一値の stored なフィールド
  groupSize?: number | null;  // デフォルト 1、最大 100
}
```

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `string` | -- | `_id`（`addDocument` で登録した chunk は元の文書の `_id` を共有します）、または単一値で、stored で、`docValues` が有効（いずれも既定値）な Text・Integer・Float・Boolean・DateTime のフィールド。 |
| `groupSize` | `number` | `1` | 各グループに残す hit の数。返す結果自身を含み、`1`〜`100`。 |

このとき、返る各結果はグループの最上位の hit です。`groupKey` はグループが共有する
値で、`innerHits` にはグループの残りの hit が順位順に最大 `groupSize - 1` 件
入ります（[SearchResult](#searchresult) を参照）。`limit` と `offset` はグループの
数を数えます。

`field` のないオブジェクトは、code `InvalidArg`、メッセージ
``Missing field `field` `` で reject されます。それ以外の値はエンジンが検索時に
検証し、`field` が未知のフィールド、対象外の型、複数値、stored でない、または
`docValues` がない場合、`groupSize` が範囲外の場合、`offset + limit` が 10,000 を
超える場合に、code `InvalidArg`、`group_by: ...` を含むメッセージで reject
されます。オブジェクトが受けないキーは、検索の前に code `InvalidArg` で reject
されます（Issue #1969）。たとえば
``Index.search: unknown field `groupsize` in groupBy, expected `field` or `groupSize` ``
です。

`searchTerm`、`searchVector`、`searchVectorText` は `groupBy` 引数を取りません。
代わりに `SearchRequest` を組み立ててください。

```javascript
const schema = new Schema();
schema.addTextField("body");
const index = await Index.create(null, schema);
await index.addDocument("manual", { body: "Lifetimes tie a reference to its owner." });
await index.addDocument("manual", { body: "Elided lifetimes follow three rules." });
await index.addDocument("faq", { body: "Why do lifetimes appear in signatures?" });
await index.commit();

const { results } = await index.search("body:lifetimes", 10, 0, undefined, undefined, {
  field: "_id",
  groupSize: 2,
});
for (const r of results) {
  console.log(r.groupKey, r.innerHits.map((hit) => hit.document.body));
}
// faq []
// manual [ 'Elided lifetimes follow three rules.' ]

// 同じグループ化を SearchRequest で指定します。
const req = new SearchRequest({ limit: 10, groupBy: { field: "_id", groupSize: 2 } });
req.setLexicalTerm(new TermQuery("body", "lifetimes"));
const grouped = (await index.searchWithRequest(req)).results;
```

### 並べ替えと距離

`search` と `searchBatch`（末尾の `sortBy` と `distance` 引数）、`SearchRequestOptions`
は、省略可能な 2 つのオブジェクトを受け付けます（Issue #2143）。`sortBy` は、結果を
スコアの代わりに、フィールドの値か、フィールドの点と基準点との距離の順に並べます。
`distance` は、結果の順を変えずに、各結果の基準点からの距離を返します。

```typescript
// index.d.ts では JsSortByOptions としてエクスポートされます。
interface SortByOptions {
  field: string;
  order?: "asc" | "desc" | null;  // デフォルト "asc"
  center?: DistanceCenter | null;
}

// index.d.ts では JsDistanceFromOptions としてエクスポートされます。
interface DistanceFromOptions {
  field: string;
  center: DistanceCenter;
}

// index.d.ts では JsDistanceCenter としてエクスポートされます。
interface DistanceCenter {
  lat: number;  // Geo フィールド。度
  lon: number;
  // Geo3d フィールドでは、地球の中心からのメートル:
  // x: number; y: number; z: number;
}
```

| キー | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `sortBy.field` | `string` | -- | `center` を渡さない場合は、`_id` か、点でもベクトルでもない stored のフィールド。渡す場合は、stored の Geo か Geo3d のフィールド。 |
| `sortBy.order` | `string` | `"asc"` | `"asc"`（`center` を渡した場合は近い順）か `"desc"`。 |
| `sortBy.center` | `DistanceCenter` | -- | 距離を測る基準点。文書に書く形と同じ。 |
| `distance.field` | `string` | -- | stored の Geo か Geo3d のフィールド。 |
| `distance.center` | `DistanceCenter` | -- | 返す距離を測る基準点。 |

`sortBy` は、フィールドの値の無い文書を、昇順でも降順でも最後に置きます。

`sortBy.center` か `distance` を渡すと、各結果は `distance` に距離をメートルで持ちます。複数の点を持つ文書は、最も近い点で測ります。点の無い文書は距離を持たず、並べ替えでは昇順でも降順でも最後になります。両方を渡すと、結果は `distance` で求めた距離を持ちます。距離の測り方と、[`GeoNearestQuery`](#geonearestquery) のほうが向く場合は、[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)を参照してください。

ベクトルのクエリを含む検索は、スコアの順に並ぶので並べ替えられませんが、`distance` は受け付けます。

使えない値は、code `InvalidArg` で reject されます。オブジェクトが受けないキー、ほかの
`order`、`{ lat, lon }` でも `{ x, y, z }` でもない `center` は、名指しするメッセージに
なります（`Index.search: sortBy.center must be { lat, lon } for a Geo field or
{ x, y, z } for a Geo3d field`）。それ以外は、検索を始める前にエンジンが検査し、
メッセージは `sort_by: ...` か `distance: ...` を含みます。フィールドが存在しないか
stored でない、点のフィールドなのに `center` が無い、`center` の種類と合わない、
`center` が範囲の外、`sortBy` をベクトルのクエリと一緒に渡した場合です。

`searchTerm`、`searchVector`、`searchVectorText` は、どちらの引数も取りません。
代わりに `SearchRequest` を組み立ててください。

```javascript
const schema = new Schema();
schema.addTextField("category");
schema.addIntegerField("opened");
schema.addGeoField("location");
const index = await Index.create(null, schema);
await index.putDocument("ginza", { category: "cafe", opened: 2023, location: { lat: 35.6717, lon: 139.765 } });
await index.putDocument("ueno", { category: "cafe", opened: 2019, location: { lat: 35.7141, lon: 139.7774 } });
await index.putDocument("online", { category: "cafe", opened: 2021 });
await index.putDocument("marunouchi", { category: "cafe", opened: 2015, location: { lat: 35.682, lon: 139.765 } });
await index.commit();

// 東京駅に近い順。
const center = { lat: 35.6812, lon: 139.7671 };
const nearest = { field: "location", center };
let response = await index.search("category:cafe", 10, 0, null, null, null, null, null, nearest);
for (const { id, distance } of response.results) console.log(id, distance);
// marunouchi 209.49688969506573
// ginza 1073.2472049841074
// ueno 3774.7006110803723
// online undefined

// 新しい順。
const newest = { field: "opened", order: "desc" };
response = await index.search("category:cafe", 10, 0, null, null, null, null, null, newest);
console.log(response.results.map((r) => r.id));
// [ 'ginza', 'online', 'ueno', 'marunouchi' ]

// スコアの順のまま、距離を付ける。
response = await index.search("category:cafe", 2, 0, null, null, null, null, null, null, nearest);
console.log(response.results.map((r) => [r.id, r.distance]));
// [ [ 'ginza', 1073.2472049841074 ], [ 'ueno', 3774.7006110803723 ] ]

// 同じ並べ替えを SearchRequest で指定します。
const request = new SearchRequest({ queryDsl: "category:cafe", sortBy: nearest });
console.log((await index.searchWithRequest(request)).results[0].id);
// marunouchi
```

### 総ヒット数

`search` の `trackTotalHits`、`searchBatch` の `trackTotalHits`、`SearchRequestOptions.trackTotalHits`（Issue #1472）は、一致する文書の数をレスポンスの `totalHits` に入れるよう求めます。HTTP gateway の `"track_total_hits"` と同じ値を受けます。

| 値 | 数えるもの |
| :--- | :--- |
| `false`・`null`・`undefined`（既定） | 何も数えません。レスポンスに `totalHits` はありません。 |
| 1 から 4294967295 までの整数 | 一致がその数より少なければ正確に数えます。数がその数に届くと、`totalHits.value` はその数で、relation は `"gte"` です。 |
| `true` | すべての一致を数えます。 |

数えるにはコストがかかります。数が上限に届くまで、block-max pruning が飛ばすはずの文書を飛ばせないためです。ベクトル・ハイブリッド・グループ化の検索で総数が何を数えるかは、エンジンが決めます。[総ヒット数](../laurus/engine.md#総ヒット数)を参照してください。`0` はエンジンのエラー（`track_total_hits must count at least 1 match, got UpTo(0)`）で reject されます。ほかの値は、[整数の引数](#整数の引数)と同じく、引数の名前を含む `InvalidArg` のエラー（`Index.search: trackTotalHits must be true, false or an integer from 0 to 4294967295, got "1000"`）で reject されます。napi-rs が変換できない `NaN` と無限大は、呼び出しの時点で `Failed to convert js number to serde_json::Number` を投げます。

`body:rust` に一致する 5 つの文書に対して実行すると、次のようになります。

```javascript
let response = await index.search("body:rust", 2, 0, null, null, null, 3);
console.log(response.results.length); // 2
console.log(response.totalHits);      // { value: 3, relation: 'gte' }

response = await index.search("body:rust", 2, 0, null, null, null, true);
console.log(response.totalHits);      // { value: 5, relation: 'eq' }

console.log((await index.search("body:rust", 2)).totalHits); // undefined
```

---

## SearchResponse

検索メソッドが返す値で、`searchBatch` の配列の各要素でもあります（Issue #1472）。TypeScript の宣言では、`SearchResult` を `JsSearchResult` と呼ぶのと同じく、`JsSearchResponse`・`JsTotalHits` という名前です。

```typescript
interface SearchResponse {
  results: SearchResult[]; // 結果のページ
  totalHits?: TotalHits;   // trackTotalHits を指定したときの総ヒット数
  spellCorrection?: SpellCorrectionResult; // spellCorrection を指定したときの修正の結果
}

interface TotalHits {
  value: number;              // 数えた一致する文書の数
  relation: "eq" | "gte";     // value が正確な数なら "eq"、下限なら "gte"
}

interface SpellCorrectionResult {
  suggestions: TokenSuggestions[]; // 調べた各語。suggest のトークンの形で、クエリの中の順
  collations: Collation[];         // 文書を見つけた collation。よい順に、maxCollations 個まで
  replaced: boolean;               // 結果と件数が、最初の collation のものか
}

interface Collation {
  query: string;                   // 修正したクエリ
  totalHits?: TotalHits;           // trackTotalHits の求めに従って数えた総ヒット数。総数を求めないときはない
  corrections: Correction[];       // 置き換えた語。クエリの中の順
}

interface Correction {
  token: string;                   // 解析した形の語
  startOffset: number;             // クエリ文字列の中のバイトの位置
  endOffset: number;
  word: string;                    // 置き換えた候補
}
```

`totalHits` は、求めなければありません。グループ化しない検索の `groupKey` と同じ扱いです。relation は、HTTP gateway・MCP・CLI と同じ値です。[総ヒット数](#総ヒット数)を参照してください。

`spellCorrection` は、求めなければありません（Issue #1960）。TypeScript の宣言では、その型は `JsSpellCorrectionResult`、トークンは `JsTokenSuggestions`、collation は `JsCollation`、修正は `JsCorrection` という名前です（Issue #1991）。検索で十分な文書が見つかり、候補を求めなかったときは、`suggestions` は空です。`collations` は、候補を求めなかったとき、または試したどの collation も文書を見つけなかったときに空です。[スペル修正](#スペル修正)と[結果](../laurus/spelling_correction.md#結果)を参照してください。

---

## SearchResult

検索の 1 件の結果で、`SearchResponse.results` の要素です。

```typescript
interface SearchResult {
  id: string;        // 外部ドキュメント識別子
  score: number;     // 関連度スコア
  document: object | null; // 取得フィールド、stored=false の場合は null
  highlights: Record<string, string[]>; // 要求したフィールドごとのハイライト済みフラグメント
  groupKey?: any;    // groupBy を指定した場合、グループの値
  innerHits: SearchResult[]; // groupBy を指定した場合、グループの残りの hit
  distance?: number; // distance か、center のある sortBy を指定した場合、距離（メートル）
}
```

`highlights` は `highlight.fields` で指定した各フィールドをハイライト済みフラグメント（最も良いものが先頭）にマッピングします。ハイライトされなかったフィールドはオブジェクトに現れず、`highlight` を要求しなかった場合 `highlights` は `{}` になります。詳細は[ハイライト](#ハイライト)を参照してください。

`groupBy` を指定した場合、`groupKey` は結果のグループが共有する値です（DateTime の値は RFC 3339 の文字列。値を持たない hit では省略されます）。`innerHits` にはグループの残りの hit が順位順に入り、それぞれ同じ `groupKey` を持ち、自身の inner hits は持ちません。グループ化しない検索では、`groupKey` は省略され、`innerHits` は空です。詳細は[検索結果のグループ化](#検索結果のグループ化)を参照してください。

`distance` か、`center` のある `sortBy` を指定した場合、`distance` は文書の最も近い点と基準点との距離（メートル）です。グループの inner hits も持ちます。点の無い文書と、どちらも指定しなかった検索では省略されます。詳細は[並べ替えと距離](#並べ替えと距離)を参照してください。

---

## 融合アルゴリズム

### RRF

```typescript
new RRF(k?: number)  // デフォルト 60.0
```

Reciprocal Rank Fusion。ランク位置で Lexical と Vector の
結果リストを統合。`k` は有限で 0 以上でなければならず、
それ以外の値では検索が `InvalidArg` のエラーを投げる（Issue #1540）。

### WeightedSum

```typescript
new WeightedSum(
  lexicalWeight?: number,  // デフォルト 0.5
  vectorWeight?: number,   // デフォルト 0.5
)
```

両スコアリストを個別に正規化し、加重和で結合。
各重みは `[0, 1]` の範囲で、少なくとも一方が 0 より大きくなければならない。
それ以外の重みは丸めずに、検索が `InvalidArg` のエラーを投げる（Issue #1540）。

---

## テキスト解析

### SynonymDictionary

```typescript
class SynonymDictionary {
  constructor();
  addSynonymGroup(terms: string[]): void;
}
```

### WhitespaceTokenizer

```typescript
class WhitespaceTokenizer {
  constructor();
  tokenize(text: string): Token[];
}
```

### SynonymGraphFilter

```typescript
class SynonymGraphFilter {
  constructor(
    dictionary: SynonymDictionary,
    keepOriginal?: boolean,  // デフォルト true
    boost?: number,          // デフォルト 1.0
  );
  apply(tokens: Token[]): Token[];
}
```

`boost` は同義語ごとの重みで、同義語の最初の語のトークンに付きます。複数語の同義語のほかの語は `1` のままです。デフォルトの `1.0` では同義語に重みを付けません。

### Token

```typescript
interface Token {
  text: string;
  position: number;
  startOffset: number;
  endOffset: number;
  boost: number;
  stopped: boolean;
  positionIncrement: number;
  positionLength: number;
  tokenType?: string;
}
```

`startOffset` と `endOffset` は、元テキストの UTF-8 バイトオフセットです。非 ASCII のテキストでは JavaScript の文字列（UTF-16）の添字と一致しないため、エンコードしたバイト列を切り出します: `new TextDecoder().decode(new TextEncoder().encode(text).slice(tok.startOffset, tok.endOffset))`。

`tokenType` は `"alphanum"`、`"num"`、`"cjk"`、`"katakana"`、`"hiragana"`、`"hangul"`、`"punctuation"`、`"whitespace"`、`"synonym"`、`"email"`、`"url"`、`"other"` のいずれかです。`SynonymGraphFilter.apply` は各トークンのオフセットと種別を保ち、挿入する同義語には種別 `"synonym"` と、置き換える語のオフセットを付けます。これ以外の `tokenType` を渡すと例外を投げます。

`apply` に渡すトークンの位置とオフセットも[整数の引数](#整数の引数)で、エラーはトークンを示します（例: `SynonymGraphFilter.apply: tokens[1].position must be an integer from 0 to 4294967295, got -1`）。

手で組み立てたトークンでは `tokenType` を省略できます。その場合、複数語の同義語は語のオフセットが連続しているときだけ一致するため、空白で区切られた語には `tokenType: "alphanum"` を付けてください。

---

## フィールド値の型

JavaScript の値は自動的に Laurus の `DataValue` 型に変換されます。読むのはオブジェクト自身のキーで、継承したキーは読みません（[オブジェクトの引数](#オブジェクトの引数)を参照）。

| JavaScript 型 | Laurus 型 | 備考 |
| :--- | :--- | :--- |
| `null` | `Null` | |
| `boolean` | `Bool` | |
| `number`（整数） | `Int64` | |
| `number`（浮動小数点） | `Float64` | |
| `string` | `Text` | ISO 8601 文字列は `DateTime` になる |
| `number[]`（すべて整数） | `Int64Array` | 多値整数フィールド。ベクトルフィールドでは配列を `f32` にキャスト。空配列は空の `Int64Array` |
| `number[]` | `Float64Array` | 多値浮動小数点フィールド（整数は拡張）。ベクトルフィールドでは配列を `f32` にキャスト |
| `{ lat, lon }` | `Geo` | 2 つの `number` 値 |
| `{ x, y, z }` | `GeoEcef` | 3 つの `number` 値（メートル単位、3D ECEF 直交座標） |
| `{ lat, lon }[]` | `GeoArray` | `{ lat, lon }` オブジェクトの配列。フィールドに `multiValued: true` が必要 |
| `{ x, y, z }[]` | `GeoEcefArray` | `{ x, y, z }` オブジェクトの配列。フィールドに `multiValued: true` が必要 |
| `number[][]` | `VectorArray` | MultiVector フィールド（`addMultiVectorField`）のトークンベクトル。フィールドの次元を持つ配列 1〜8,192 個。内側の配列の長さがそろっていないと、取り込みは `token vectors must share one dimension` で拒否される。トークン単位の Embedder を持つフィールドは `string` も受け付け、トークンベクトルに埋め込む。保存されないため、`getDocuments` や検索結果には含まれない |
| `string[]`（すべて RFC 3339） | `DateTimeArray` | RFC 3339 日時文字列の配列（HTTP ゲートウェイと同じ `infer_from_json` の規則）。フィールドに `multiValued: true` が必要 |
| `string[]`（すべてが RFC 3339 ではない） | `TextArray` | 文字列の配列（Issue #1175）。フィールドに `multiValued: true` が必要。`string[]` として読み戻される。宣言済みの多値 `Bytes` フィールドでは、同じ base64 文字列の配列がスキーマ対応の変換によって要素ごとに `BytesArray` にデコードされる（Issue #1176） |
| `boolean[]` | `BoolArray` | 真偽値の配列（HTTP ゲートウェイと同じ `infer_from_json` の規則）。フィールドに `multiValued: true` が必要。`[true, 1]` のような混在配列は拒否される |

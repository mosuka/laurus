# API リファレンス

引数名は、PHP 本体のクラスのメソッドと同じく camelCase（`$efConstruction`、`$groupBy`）で、どれも名前付き引数として渡せます（`$schema->addHnswField("embedding", 384, efConstruction: 200)`）。

## Index

Laurus 検索エンジンをラップするメインクラスです。

```php
new \Laurus\Index(?string $path = null, ?Schema $schema = null, ?WalSyncPolicy $walSyncPolicy = null, ?CommitPolicy $commitPolicy = null, ?QueryCacheLimits $queryCacheLimits = null)
```

### コンストラクタ

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `$path` | `string\|null` | `null` | 永続ストレージのディレクトリパス。`null` の場合はインメモリインデックスを作成します。指定した場合、そのディレクトリは `laurus-cli create index`/`--index-dir` と同じ `<path>/schema.toml` + `<path>/store/` というレイアウトに従うため、ここで作成したインデックスは CLI からも開けます（逆も同様）。詳細は下記を参照。 |
| `$schema` | `Schema\|null` | `null` | スキーマ定義。新規にファイルベース（またはインメモリ）インデックスを*作成*する場合のみ意味を持ちます。既存のファイルベースインデックスを再オープンする場合は省略（`null`）する必要があり、永続化済みのスキーマが代わりに読み込まれます。新規インデックスで省略した場合は空のスキーマが使用されます。 |
| `$walSyncPolicy` | `WalSyncPolicy\|null` | `null` | 先行書き込みログ（WAL）の耐久性ポリシー。`null` の場合はデフォルトのレコードごと fsync を維持します。[WAL 同期ポリシーと耐久性](#wal-同期ポリシーと耐久性) を参照。 |
| `$commitPolicy` | `CommitPolicy\|null` | `null` | 自動コミットポリシー。`null` の場合はデフォルトの manual ポリシー（呼び出し側がすべての `commit()` を駆動）を維持します。[コミットポリシーと自動コミット](#コミットポリシーと自動コミット) を参照。 |
| `$queryCacheLimits` | `QueryCacheLimits\|null` | `null` | クエリのキャッシュが使うメモリの上限。`null` の場合はデフォルトを使用します。[クエリのキャッシュの上限](#クエリのキャッシュの上限) を参照。 |

**ファイルベースインデックスの作成 vs 再オープン**（`$path` を指定した場合）: `<path>/schema.toml` がまだ存在しない場合、この呼び出しは新規インデックスを**作成**し、`$schema`（省略時は空のスキーマ）をそこに永続化します。`<path>/schema.toml` が既に存在する場合、この呼び出しは既存インデックスを**再オープン**します -- `$schema` は省略しなければならず、指定すると `ValueError` が投げられます（どちらのスキーマを優先すべきか曖昧になるため）。`$path` がこの規約導入以前のレイアウト（`schema.toml` が無く、セグメントファイルが `$path` 直下にある）のインデックスを含んでいる場合も `ValueError` になります。`$path` に `store/` があり `schema.toml` がない場合も `ValueError` になります（Issue #1560）。`store/` に以前のインデックスのドキュメントが残っている可能性があるため、何も書き込まず何も削除しません。そのインデックスを開くには `schema.toml` を戻し、新しいインデックスを作るには `store/` を削除してください。このチェックより前の版は、そのような `store/` を新しいインデックスのストレージとして開き、そのドキュメントを返していました。同じ時に、ほかの呼び出し（同じプロセスでも、別のプロセスでも）が `$path` のインデックスを作成または open している場合は、待たずにすぐ `Exception` が投げられます。その呼び出しが終わってからやり直してください（Issue #1665）。

### メソッド

| メソッド | 説明 |
| :--- | :--- |
| `putDocument(string $id, array $doc): void` | ドキュメントをアップサート（upsert）します。同じ ID の既存バージョンをすべて置換します。型の誤った値やキー（オブジェクト、整数のキー）は `\TypeError` を、誤った値（範囲外の geo の点、2D と 3D の geo の点が混ざった配列）は `\ValueError` を投げます（Issue #1630）。 |
| `addDocument(string $id, array $doc): void` | 既存バージョンを削除せずにドキュメントチャンクを追記します。 |
| `putDocuments(array $docs): void` | バッチ upsert。`$docs` は `[$id, $doc]` ペアの配列で、バッチごとに WAL fsync 1 回で順に適用します（重複 ID はデデュープ、最後が勝ち）。最初の不正エントリで fail-fast し、適用済みの prefix はロールバックされません。エンジンが断った文書は、その文書を `putDocument` に渡したときと同じ例外（予約名のフィールドなど呼び出し側の誤りなら `\ValueError`）を投げ、メッセージで文書の位置と ID を示します: `batch ingest failed at doc 1 (id 'b') after 1 documents were applied: ...`（Issue #1627）。文字列と配列の `[$id, $doc]` でない組は `\TypeError`（要素が 2 つでない配列は `\ValueError`）を投げ、中身を変換できない文書は `putDocument` がその文書に投げるのと同じ例外を投げます。どちらもメッセージの先頭に、要素の並びでの位置が付きます: `documents[1]: ...`（Issue #1630）。 |
| `addDocuments(array $docs): void` | バッチチャンク追記。エラーも含めて `putDocuments` と同様ですが、繰り返した ID は別バージョンとして蓄積されます。 |
| `getDocuments(string $id): array` | 指定 ID の全保存バージョンを返します。 |
| `deleteDocuments(string $id): void` | 指定 ID の全バージョンを削除します。 |
| `commit(): void` | バッファリングされた書き込みをフラッシュし、すべての保留中の変更を検索可能にします。 |
| `flushWal(): void` | WAL の耐久バリアをオンデマンドで強制します。未同期の WAL レコードを同期的に fsync します。group-commit ポリシー下で実行する場合に有用です（下記参照）。 |
| `search(mixed $query, int $limit = 10, int $offset = 0, ?array $highlight = null, ?LateInteractionRescore $rescore = null, ?GroupBy $groupBy = null, int\|bool\|null $trackTotalHits = null, ?array $spellCorrection = null, ?SortBy $sortBy = null, ?DistanceFrom $distance = null): SearchResponse` | 検索クエリを実行します。`getResults()` が `SearchResult` のページの [`SearchResponse`](#searchresponse) を返します。`$trackTotalHits` で総ヒット数を求められます（Issue #1472、[総ヒット数](#総ヒット数)を参照）。`$spellCorrection` は、検索で見つかる文書が少ないときに、クエリ文字列のスペルを修正します（Issue #1960、[スペル修正](#スペル修正)を参照）。`$rescore` は上位の結果を MultiVector フィールドに対する late interaction の MaxSim で並べ替えます（Issue #1351）。[LateInteractionRescore](#lateinteractionrescore) を参照。`$rescore` にそれ以外のオブジェクトを渡すと `\TypeError` になります。`$groupBy` は結果をフィールドの値でグループ化し（Issue #1297）、このとき `$limit`/`$offset` はグループの数を数えます。[GroupBy](#groupby) を参照。`$sortBy` は結果をフィールドの値か距離の順に並べ、`$distance` は各結果のある点からの距離を返します（Issue #2143）。[SortBy](#sortby) と [DistanceFrom](#distancefrom) を参照。`$query` が `SearchRequest` の場合は、リクエスト自身の `$limit`/`$offset`/`$highlight`/`$rescore`/`$groupBy`/`$trackTotalHits`/`$spellCorrection`/`$sortBy`/`$distance` を使い、他の引数は無視されます（ただし検査はされます）。`$limit` か `$offset` が負なら `\ValueError` を投げます（Issue #1609）。 |
| `searchBatch(array $queries, int $limit = 10, int $offset = 0, ?array $highlight = null, ?GroupBy $groupBy = null, int\|bool\|null $trackTotalHits = null, ?array $spellCorrection = null, ?SortBy $sortBy = null, ?DistanceFrom $distance = null): array` | 独立した複数の検索を 1 回の呼び出しで実行します。各クエリは内部の tokio ランタイム上で並列に dispatch されます。[`SearchResponse`](#searchresponse) の配列を返し、`responses[i]` は `queries[i]` のレスポンスで、自分の `getTotalHits()` と `getSpellCorrection()` を持ちます。入力が空の配列の場合は `[]` を返します。`$highlight`、`$groupBy`、`$trackTotalHits`、`$spellCorrection`、`$sortBy`、`$distance` はバッチ内のすべてのクエリに同一に適用されます。ただし `SearchRequest` の要素には、その要素自身の値を使います。`$rescore` パラメータはありません。`SearchRequest` の要素は、その要素自身の `$rescore` で再採点されます。`$limit` か `$offset` が負なら、`$queries` が空でも `\ValueError` を投げます（Issue #1609）。変換できないクエリやエンジンが断ったクエリは、`search` がそのクエリに投げるのと同じクラスと code の例外を投げ、メッセージの先頭に、要素の並びでのクエリの位置（配列のキーによらない）が付きます: `queries[1]: ...`（Issue #1627）。 |
| `stats(): array` | インデックス統計（`"documentCount"`、`"vectorFields"`）を返します。 |
| `suggest(string $field, string $text, ?int $numSug = null, ?string $suggestMode = null, ...): array` | 文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します（Issue #1945）。[スペル修正の候補](#スペル修正の候補)を参照してください。 |
| `suggestPhrase(string $field, string $text, ?int $size = null, ..., mixed $smoothing = null, ...): array` | Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を shingle のフィールドから提案します（Issue #2004）。[句の修正候補](#句の修正候補)を参照してください。 |

### `search` の query 引数

`$query` パラメータは以下のいずれかを受け付けます：

- **DSL 文字列**（例: `"title:hello"`、`"embedding:\"memory safety\""`)
- **Lexical クエリオブジェクト**（`TermQuery`、`PhraseQuery`、`BooleanQuery` など）
- **Vector クエリオブジェクト**（`VectorQuery`、`VectorTextQuery`）
- **`SearchRequest`**（完全な制御が必要な場合）

`searchBatch` の `$queries` 配列の各要素も同じ種類の値を受け付けます。DSL 文字列・クエリオブジェクト・`SearchRequest` を 1 つのバッチ内で混在させることもできます。

### 総ヒット数

`search`・`searchBatch`・`new \Laurus\SearchRequest(...)` は `$trackTotalHits` を受けます（Issue #1472）。一致する文書の数を、レスポンスの `getTotalHits()` に入れるよう求める引数で、HTTP gateway の `"track_total_hits"` と同じ値を受けます。

| 値 | 数えるもの |
| :--- | :--- |
| `null` または `false`（既定） | 何も数えません。`getTotalHits()` は `null` です。 |
| 1 以上の int | 一致がその数より少なければ正確に数えます。数がその数に届くと、総数はその数で、relation は `"gte"` です。 |
| `true` | すべての一致を数えます。 |

数えるにはコストがかかります。数が上限に届くまで、block-max pruning が飛ばすはずの文書を飛ばせないためです。ベクトル・ハイブリッド・グループ化の検索で総数が何を数えるかは、エンジンが決めます。[総ヒット数](../laurus/engine.md#総ヒット数)を参照してください。`0` はエンジンが `\ValueError`（`track_total_hits must count at least 1 match, got UpTo(0)`）で断ります。負の int は `\ValueError`（`Index::search: trackTotalHits must be at least 0, got -1`）、ほかの型の値は `\TypeError`（`Index::search: trackTotalHits must be true, false, null or an int from 0 up, got a value of type String`）を投げます。値は PHP の型変換をせずに読むので、`"1000"` と `1.5` は int ではありません。前の引数を省くときは、`trackTotalHits: 3` のように名前を付けて渡します。

`body:rust` に一致する 5 つの文書に対して実行すると、次のようになります。

```php
$response = $index->search("body:rust", 2, trackTotalHits: 3);
echo count($response->getResults()), "\n"; // 2
echo $response->getTotalHits(), "\n";      // TotalHits(value=3, relation='gte')

$response = $index->search("body:rust", 2, trackTotalHits: true);
echo $response->getTotalHits(), "\n";      // TotalHits(value=5, relation='eq')

var_dump($index->search("body:rust", 2)->getTotalHits()); // NULL
```

### ハイライト

`search`/`searchBatch` の `$highlight` パラメータ（Issue #1134）は、各ヒットの `SearchResult::getHighlights()` にフィールドごとのハイライト済みフラグメントを要求します。以下のいずれかを受け付けます。

- **フィールド名のリスト**: `["body"]`
- **連想配列**: 必須の `"fields"` キーに加えて、`HighlightConfig` の任意の設定（`max_fragments`、`fragment_size`、`tag`、`css_class`、`require_field_match`、`max_analyzed_chars`、`return_entire_field_if_no_highlight`）を指定 — 例: `["fields" => ["body"], "tag" => "em", "max_fragments" => 2]`

`max_fragments`、`fragment_size`、`max_analyzed_chars` が負なら `\ValueError` を投げます（Issue #1609）。

```php
$results = $index->search("body:rust", 10, 0, ["body"])->getResults();
$results[0]->getHighlights(); // ["body" => ["<mark>Rust</mark> is a systems programming language."]]
```

ハイライトは `search`/`searchBatch` に渡したクエリ（または `SearchRequest` の `$query`/`$lexicalQuery`、下記参照）に従い、`stored: true` のテキストフィールドのみハイライト可能です。存在しない、保存されていない、テキスト型でないフィールドは黙ってスキップされます。`$highlight` を省略すると、すべての結果のハイライトは空のままになります。同じ `highlight` 引数は `SearchRequest` のコンストラクタでも使用できます。

### スペル修正の候補

`suggest($field, $text, ...)` は、文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します。Elasticsearch の term suggester と同じ働きです（Issue #1945）。文字列をフィールドのアナライザーで解析し、すべてのトークンを commit 済みの索引の 1 つのスナップショットで確かめます。[文字列の修正候補](../laurus/spelling_correction.md#文字列の修正候補)を参照してください。[HTTP ゲートウェイのグループ化の例](../laurus-server/http_gateway.md#グループ化付き検索)の 4 つの chunk に対しては、次のようになります。

```php
echo json_encode($index->suggest("body", "Rust ownrship ruls"));
// {"tokens":[{"field":"body","token":"rust","startOffset":0,"endOffset":4,"suggestions":[]},{"field":"body","token":"ownrship","startOffset":5,"endOffset":13,"suggestions":[{"word":"ownership","score":0.875,"freq":1}]},{"field":"body","token":"ruls","startOffset":14,"endOffset":18,"suggestions":[{"word":"rules","score":0.75,"freq":1},{"word":"rust","score":0.5,"freq":3}]}]}
```

結果は連想配列で、アナライザーが返す順に、トークンごとに 1 つの要素を持ちます。各要素は、フィールド（Issue #1960）、解析後のトークン、文字列の中のバイトの位置（UTF-8）、良い順の候補を持ち、候補はそれぞれ語、スコア、文書頻度を持ちます。キーは `stats()` と同じく camelCase です。候補の無いトークンは空の配列を持ちます。"rust" は索引にあるので、既定のモードでは候補が出ません。トークンそのものが候補になることはありません。

ほかの引数は `SuggestRequest` の設定を camelCase にしたもので、[要求](../laurus/spelling_correction.md#要求)で説明しています。名前つきで渡してください。省いたもの、`null` にしたものは既定値になります。

| 名前つき引数 | 既定値 | 説明 |
| :--- | :--- | :--- |
| `$numSug` | `5` | 1 トークンあたりの候補の最大数。1 以上 |
| `$suggestMode` | `'when_not_in_index'` | どのトークンに候補を出すか。`'when_not_in_index'`（どの文書にも無いトークンだけ）、`'more_popular'`（トークンより多くの文書にある語だけ）、`'always'` のいずれか。ASCII の大文字・小文字は区別しない |
| `$maxEdits` | `2` | 候補とトークンの編集距離の上限。1 か 2 |
| `$minPrefix` | `1` | 候補がトークンと共有する先頭のコードポイントの数 |
| `$maxInspections` | `5` | 求める候補 1 つあたりに残す候補の数。1 以上 |
| `$accuracy` | `0.5` | 候補のスコアの下限。スコアは文字列の距離による（既定では `1 - 編集距離 / 長さ`） |
| `$thresholdFrequency` | `0` | 候補が含まれていなければならない文書の数。1 以上なら、その数を超える文書の数（整数）。1 未満なら、文書の数に対する割合 |
| `$minQueryLength` | `4` | 候補を出すトークンの最短の長さ（コードポイント） |
| `$maxQueryLength` | 上限なし | 候補を出すトークンの最長の長さ（コードポイント）。`$minQueryLength` 以上 |
| `$maxQueryFrequency` | `0.01` | 候補を出すトークンを含んでよい文書の数の上限。1 以上なら文書の数（整数）、1 未満なら文書の数に対する割合 |
| `$comparator` | `'noisy_channel'` | 候補の順序。`'noisy_channel'`（文書頻度と編集距離による noisy channel のスコアの順）、`'score'`（スコア、次に文書頻度の順。Lucene の既定）か `'frequency'`（文書頻度、次にスコアの順） |
| `$stringDistance` | `'internal'` | 候補に点を付ける文字列の距離（Issue #1994）。`'internal'`（`1 - 編集距離 / 長さ`。長さは短いほうのコードポイントの数）、`'damerau_levenshtein'`（同じ値）、`'levenshtein'`（`1 - 編集距離 / 長さ`。長さは長いほうの UTF-16 の code unit の数で、入れ替えは 2 回の編集）、`'jaro_winkler'` か `'ngram'`。Elasticsearch の `string_distance` と同じで、ASCII の大文字小文字を区別しない |

索引済みの Text フィールドでないフィールド、範囲外の設定（負の数を含む）、laurus が読まないモード・順序・文字列の距離の名前は、`\ValueError` になります。

```php
$index->suggest("body", "ruls", suggestMode: "missing");
// ValueError: Invalid argument: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
```

メソッドが受けない名前は、PHP 自身の `\Error`（`Unknown named parameter $size`）になります。

### 句の修正候補

`suggestPhrase($field, $text, ...)` は、Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を提案します（Issue #2004）。単語ごとの候補は索引済みの Text フィールドのタームから取り、候補の組み合わせのそれぞれに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、2 つの候補のうち、次の単語に合うほうが選ばれます。[句の修正候補](../laurus/spelling_correction.md#句の修正候補)を参照してください。フィールドは、unigram も出す `shingle` フィルターで解析します。こうすると、フィールドのタームが、単語と、2〜3 語の並びを持ちます。同じ文字列をこのフィールドにもう一度入れます。HTTP ゲートウェイの[句の修正候補の例](../laurus-server/http_gateway.md#句の修正候補)では、次のようになります。

```php
$schema = new Laurus\Schema();
$schema->addAnalyzer("words", ["type" => "regex"], tokenFilters: [["type" => "lowercase"]]);
$schema->addAnalyzer(
    "shingles",
    ["type" => "regex"],
    tokenFilters: [["type" => "lowercase"], ["type" => "shingle", "min_shingle_size" => 2, "max_shingle_size" => 3]],
);
$schema->addTextField("title", analyzer: "words");
$schema->addTextField("title_shingles", stored: false, analyzer: "shingles");
$schema->setDefaultFields(["title"]);
$index = new Laurus\Index(null, $schema);
$titles = ["noble warriors", "nobel prize", "ball game", "bell tower", "bell tower", "bell tower"];
foreach ($titles as $i => $title) {
    $index->putDocument((string) ($i + 1), ["title" => $title, "title_shingles" => $title]);
}
$index->commit();

echo json_encode($index->suggestPhrase("title_shingles", "noble prize", suggestMode: "always", preTag: "<em>", postTag: "</em>"));
// {"suggestions":[{"text":"nobel prize","score":0.2738218307495117,"highlighted":"<em>nobel<\/em> prize"}]}
echo json_encode($index->suggestPhrase("title_shingles", "noble prize", suggestMode: "always", confidence: 0.0));
// {"suggestions":[{"text":"nobel prize","score":0.2738218307495117,"highlighted":null},{"text":"noble prize","score":0.06113471835851669,"highlighted":null}]}
```

「noble prize」は実在する単語の誤りです。「noble」はフィールドにある単語なので、`suggestMode: 'always'` のときだけ候補を受けます。結果は良い順の連想配列 `['suggestions' => [...]]` です。修正候補はそれぞれ、`'text'`（解析した単語を空白でつないだもの）、`'score'`、`'highlighted'`（変えた単語の連なりを `$preTag` と `$postTag` で囲んだ文字列。タグが無ければ `null`）を持ちます。返すのは、元の文字列の点の `$confidence` 倍（既定は 1.0）を上回るものだけです。`$confidence` を 0 にすると、元の文字列が後に続きます。既定のモードでは、フィールドに無い単語が候補を受けます。`"nobl prize"` は「nobel prize」、続いて「noble prize」を受けます。

ほかの引数は `PhraseSuggestRequest` の設定を camelCase にしたもので、[句の要求](../laurus/spelling_correction.md#句の要求)で説明しています。名前つきで渡してください。省いたもの、`null` にしたものは既定値になります。

| 名前つき引数 | 既定値 | 説明 |
| :--- | :--- | :--- |
| `$size` | `5` | 返す修正候補の最大数。1〜100 |
| `$gramSize` | フィールドの shingle フィルターの `max_shingle_size`。無ければ `1` | 点を付ける n-gram の最大の長さ。1 以上 |
| `$realWordErrorLikelihood` | `0.95` | 元の単語を残したときの channel の点。0 より大きい |
| `$confidence` | `1.0` | 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。0 以上。`0` なら点にかかわらず良いものを返す |
| `$maxErrors` | `0.5` | 修正候補が変える単語の最大数。0 より大きい。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1 |
| `$separator` | `' '` | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。空は不可 |
| `$tokenLimit` | `10` | 単語がこの数以上の文字列には修正候補を返さない。1〜1000 |
| `$smoothing` | stupid backoff、`0.4` | フィールドにまれにしか無い、または無い n-gram に確率を与える方法。キー `'stupid_backoff'`（`['discount' => 0.4]`）、`'laplace'`（`['alpha' => 0.5]`）、`'linear_interpolation'`（`['trigram_lambda' => 0.6, 'bigram_lambda' => 0.3, 'unigram_lambda' => 0.1]`）のどれか 1 つだけを持つ連想配列。キーは HTTP ゲートウェイと同じ snake_case。`discount` と `alpha` は省くと示した値になる。3 つの lambda は必須で、和が 1 でなければならない |
| `$preTag`、`$postTag` | なし | 修正候補の `'highlighted'` で、変えた単語の連なりごとに前後に置くタグ。両方を指定するか、どちらも指定しない |
| `$numSug` | `5` | 単語ごとの候補の最大数。1 以上 |
| `$suggestMode` | `'when_not_in_index'` | 単語が候補を受けるとき。`suggest` と同じ。`'when_not_in_index'` では、フィールドにある単語は候補を受けないので、実在する単語の誤りを直すには `'always'` が要る |
| `$comparator` | `'score'` | 有望な候補を残す前の、単語の候補の並べ方。`'score'`、`'noisy_channel'`、`'frequency'` のいずれか |
| `$maxEdits`、`$minPrefix`、`$maxInspections`、`$accuracy`、`$thresholdFrequency`、`$minQueryLength`、`$maxQueryLength`、`$maxQueryFrequency`、`$stringDistance` | `suggest` と同じ | 候補を出すチェッカーの設定。型も同じ |
| `$readings` | `false` | 各単語に、フィールドで同じ読みの語も候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |

索引済みの Text フィールドでないフィールド、範囲外の設定（負の数を含む）、laurus が読まないモード・順序・文字列の距離の名前、`$postTag` の無い `$preTag` とその逆、`$smoothing` の不正なキーは、キーを示して `\ValueError` になります。配列でない `$smoothing` やモデルの値、型の違う数は `\TypeError` になります。値は PHP の型変換をせずにそのまま読みます。

```php
$index->suggestPhrase("title_shingles", "nobl prize", smoothing: ["laplace" => [], "stupid_backoff" => []]);
// ValueError: Index::suggestPhrase: smoothing must have exactly one of 'stupid_backoff', 'laplace' and 'linear_interpolation'
$index->suggestPhrase("title_shingles", "nobl prize", smoothing: ["laplace" => ["beta" => 1]]);
// ValueError: Index::suggestPhrase: unknown key 'beta' in smoothing['laplace'], expected one of alpha
$index->suggestPhrase("title_shingles", "nobl prize", smoothing: ["laplace" => 0.5]);
// TypeError: Index::suggestPhrase: smoothing['laplace'] must be an array, got a value of type Double
$index->suggestPhrase("title_shingles", "nobl prize", size: 0);
// ValueError: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

### スペル修正

`search`、`searchBatch`、`SearchRequest` は `$spellCorrection` を受けます（Issue #1960）。検索で見つかる文書が少ないときに、Solr の spell-check コンポーネントの collation と同じく、クエリ文字列のスペルを修正する引数です。各語が候補を得て、候補の組み合わせでよい順に collation を作り、その collation で検索します。[検索の中のスペル修正](../laurus/spelling_correction.md#検索の中のスペル修正)を参照してください。値は、HTTP ゲートウェイの `"spell_correction"` のキーを、`$highlight` のキーと同じく snake_case で任意に持つ連想配列です。省いたキー、`null` にしたキーは既定値になり、`[]` は既定値で修正します。

| キー | 既定値 | 説明 |
| :--- | :--- | :--- |
| `field` | スキーマの最初のデフォルトのフィールド | クエリの中のフィールドの無い語を調べるフィールド。索引済みの Text フィールドでなければならない |
| `suggest_below` | `10` | 検索の件数がこれ未満のとき、各語が候補を得る。`0` では候補を求めない |
| `replace_below` | `0` | 検索の件数がこれ未満で、collation で文書が見つかったとき、レスポンスの結果と件数を、最初に見つかった collation のものにする |
| `max_collations` | `1` | 返す collation の最大数。1 以上。どれも文書を見つけたもの |
| `max_collation_tries` | `1` | collation を探すために、候補の組み合わせを、よい順にいくつ取り出すか。1 以上で、エンジンの上限（既定値は 100）以下。クエリ文字列を変える組み合わせは、それぞれ検索する。組み合わせを増やすには、`num_sug` を 2 以上にする |
| `break_words` | `false` | 語を、そのフィールドのターム 2 つに分ける候補も出すか（"icecream" を "ice cream" に。collation では句にする）。Solr の `WordBreakSolrSpellChecker` と同じ（Issue #1998。[語の分割と結合](../laurus/spelling_correction.md#語の分割と結合)） |
| `combine_words` | `false` | 隣り合う 2 語を、そのフィールドのターム 1 つにつなぐ候補も出すか（"ice cream" を "icecream" に。Issue #1998） |
| `language_model` | なし（Solr の順） | 試す collation を、shingle のフィールドの n-gram の言語モデルで並べる（Issue #2004。[言語モデルの順](../laurus/spelling_correction.md#言語モデルの順)）。連想配列は、必須の `field`（n-gram を数える shingle の索引済みの Text フィールド）と、`smoothing`（[`suggestPhrase`](#句の修正候補) の `$smoothing` と同じ）、`real_word_error_likelihood`（`0.95`）、`max_errors`（1 以上なら数、1 未満ならクエリの単語の数に対する割合。既定ではすべての単語）、`gram_size`（フィールドの shingle フィルターの `max_shingle_size`。無ければ 1）、`separator`（`' '`）、`confidence`（Issue #2019。書いたままのクエリの点にこれを掛けた値を超える collation だけを試す。既定は制限なし、`readings` のときは 1）を持つ。省いたキーと `null` は既定値になる |
| `readings` | `false` | `language_model` があるとき、各単語に、そのフィールドで同じ読みの語も修正候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |
| `num_sug` | `1` | 1 語あたりの候補の最大数。1 以上。`'always'` モードでは、索引にある語は、これらの候補の前に、それ自身を最初の候補にする |
| `suggest_mode`、`max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`comparator`、`string_distance` | `suggest` と同じ | [`suggest`](#スペル修正の候補) の設定（`$suggestMode`、`$maxEdits`、...）。型も同じ |

クエリは DSL 文字列でなければなりません。クエリオブジェクトを渡すと、エンジンが `\ValueError` を投げます。候補の例と同じ 4 つの chunk に対しては、次のようになります。

```php
$response = $index->search(
    "body:ownrship body:ruls",
    trackTotalHits: true,
    spellCorrection: ["replace_below" => 1],
);
$correction = $response->getSpellCorrection();
$collation = $correction->getCollations()[0];
echo $collation["query"];                   // body:ownership body:rules
echo $collation["totalHits"];               // TotalHits(value=1, relation='eq')
echo json_encode($collation["corrections"]);
// [{"token":"ownrship","startOffset":5,"endOffset":13,"word":"ownership"},{"token":"ruls","startOffset":19,"endOffset":23,"word":"rules"}]
var_export($correction->isReplaced());      // true
echo json_encode(array_map(fn ($r) => $r->getId(), $response->getResults())); // ["manual"]
echo json_encode($correction->getSuggestions()[1]);
// {"field":"body","token":"ruls","startOffset":19,"endOffset":23,"suggestions":[{"word":"rules","score":0.75,"freq":1}]}
echo $correction;                           // SpellCorrectionResult(suggestions=2, collations=1, replaced=true)
```

クエリに一致する文書は無いので、各語が、クエリ文字列の中のバイトの位置とともに候補を得ます。collation は 1 件の文書を見つけ、`replace_below` が 1 なので、その結果がレスポンスの結果になります。各 collation は連想配列で、修正したクエリ `'query'`、`$trackTotalHits` の求めに従って数えた総ヒット数 `'totalHits'`（総数を求めないときは `null`）、collation を作った修正 `'corrections'` を持ちます。`getSpellCorrection()` は [`SpellCorrectionResult`](#spellcorrectionresult) を返し、検索が修正を求めなかったときは `null` を返します。`searchBatch` は各クエリ文字列を修正します。ただし `SearchRequest` の要素には、その要素自身の値を使います。

`num_sug` を 2 にすると、「ruls」は「rules」と「rust」を候補に得て、2 つの組み合わせがどちらも文書を見つけます（Issue #1991）。

```php
$several = $index->search(
    "body:ownrship body:ruls",
    spellCorrection: ["num_sug" => 2, "max_collation_tries" => 4, "max_collations" => 3],
);
echo json_encode(array_column($several->getSpellCorrection()->getCollations(), "query"));
// ["body:ownership body:rules","body:ownership body:rust"]
```

`language_model` は、collation を、Solr の順の代わりに、shingle のフィールドの n-gram の言語モデルの点の順に試します（Issue #2004）。[句の修正候補](#句の修正候補)の索引では、「bxll」は、3 つの文書にある「bell」を、1 つの文書にある「ball」より先に受けるので、Solr の順では「bell game」を先に試します。shingle のフィールドは「ball game」を持つので、言語モデルではこちらを先に試します。

```php
$correction = ["num_sug" => 2, "max_collations" => 2, "max_collation_tries" => 2];
$queries = fn ($response) => array_column($response->getSpellCorrection()->getCollations(), "query");
echo json_encode($queries($index->search("bxll game", spellCorrection: $correction)));
// ["bell game","ball game"]
echo json_encode($queries($index->search(
    "bxll game",
    spellCorrection: $correction + ["language_model" => ["field" => "title_shingles"]],
)));
// ["ball game","bell game"]
```

値は、`$trackTotalHits` と同じく、PHP の型変換をせずにそのまま読みます。配列でない値は `\TypeError`、受けないキーは `\ValueError` になります。型の違う値は `\TypeError`、範囲外の int は `\ValueError` になり、メッセージはキーを `spellCorrection['num_sug']` の形で、言語モデルの中では `spellCorrection['language_model']['field']` の形で示します。言語モデルの `field` を省くと `\ValueError` になります。数の設定（`num_sug` など）は `suggest` と同じように読み、`suggest_below` と `replace_below` は 0 以上の int を受けます。エンジンの検査に通らない値は `\ValueError` になります。

```php
$index->search("body:ownrship", spellCorrection: ["size" => 3]);
// ValueError: Index::search: unknown key 'size' in spellCorrection, expected one of field, suggest_below, replace_below, num_sug, suggest_mode, max_edits, min_prefix, max_inspections, accuracy, threshold_frequency, min_query_length, max_query_length, max_query_frequency, comparator, max_collations, max_collation_tries, string_distance, break_words, combine_words, language_model, readings
$index->search("body:ownrship", spellCorrection: ["num_sug" => 0]);
// ValueError: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

### WAL 同期ポリシーと耐久性

先行書き込みログ（WAL: Write-Ahead Log）は、コミット済みデータをクラッシュ
から保護します。デフォルトでは WAL は完全に耐久的で、すべてのレコードは
書き込みが返る前に `fsync` されます。**group commit（グループコミット）**
を有効にすると、`fsync` 呼び出しをまとめることで、耐久性をいくらか引き換えに
書き込みスループットを向上させられます。

#### WalSyncPolicy

`Laurus\WalSyncPolicy` は WAL のフラッシュ方法を記述するイミュータブルな
値オブジェクトです。`Index` コンストラクタの `$walSyncPolicy` 引数に渡します。

```php
// デフォルト: 書き込みは、返る前に永続化される。
\Laurus\WalSyncPolicy::perRecord(): WalSyncPolicy

// Group commit: fsync をまとめてコストを償却。
\Laurus\WalSyncPolicy::group(
    ?int $maxRecords = null,      // このレコード数でフラッシュ（デフォルト 1024）
    ?int $maxBytes = null,        // このバイト数でフラッシュ（デフォルト 1 MiB）
    ?int $maxIntervalMs = null,  // このミリ秒ごとに定期的にもフラッシュ
): WalSyncPolicy
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `WalSyncPolicy::perRecord()` | デフォルト。すべてのレコードは書き込みが返る前に `fsync` されます。書き込みごとに完全に耐久的です。 |
| `WalSyncPolicy::group($maxRecords = null, $maxBytes = null, $maxIntervalMs = null)` | `fsync` をまとめます。すべての引数が `null` の場合はデフォルト（`maxRecords = 1024`、`maxBytes = 1 MiB`、タイマーなし）を使用します。WAL は `$maxRecords` **または** `$maxBytes` のいずれかが蓄積したとき、および毎回の `commit()` 時にフラッシュされます。`$maxIntervalMs` を指定すると、定期タイマーでもフラッシュします。`0` はタイマーを動かさず、append ごとに sync します。負の引数は `\ValueError` になります（Issue #1609）。 |

Group commit は SQLite の `synchronous = NORMAL` に相当します。クラッシュ時に
失われるのは最後の未同期バッチのレコードまでで、インデックスが破損する
ことはありません。レコードは常に `commit()` 時に耐久化されるため、成功した
`commit()` はポリシーに関わらず耐久バリアとなります。

#### フラッシュの強制

コミットの合間に耐久バリアを強制するには `flushWal()` を呼び出します。
例えば、バッチが安全に永続化されたことを通知する前などです。未同期の
レコードを同期的に `fsync` します。デフォルトのレコードごとポリシーでは
実質的に no-op です。

```php
// group commit を有効にし、必要に応じて耐久性を強制する。
$policy = \Laurus\WalSyncPolicy::group(4096, 4 * 1024 * 1024);
$index = new \Laurus\Index("./myindex", null, $policy);

$index->putDocument("doc1", ["title" => "Hello"]);
$index->flushWal(); // group バッチが満杯でなくてもレコードが永続化される
```

### コミットポリシーと自動コミット

コミットは、バッファリングされた書き込みを Lexical ストアと Vector ストアに
実体化（materialise）し、保留中の変更を検索可能にします。デフォルトでは
Laurus が自動でコミットすることはなく、呼び出し側がすべての `commit()` を
駆動します。代わりに、適用したドキュメント数が一定に達するたびに、あるいは
一定の時間間隔ごとに、エンジンに **自動コミット（auto-commit）**させることも
できます。

#### CommitPolicy

`Laurus\CommitPolicy` はエンジンがいつコミットするかを記述するイミュータブルな
値オブジェクトです。`Index` コンストラクタの `$commitPolicy` 引数に渡します。

```php
// デフォルト: 自動コミットなし — 呼び出し側がすべての commit() を駆動。
\Laurus\CommitPolicy::manual(): CommitPolicy

// 適用したドキュメント N 件ごとに自動コミット。
\Laurus\CommitPolicy::everyDocs(
    int $n,   // このドキュメント数を適用するたびにコミット
): CommitPolicy

// 少なくとも N ミリ秒ごとに自動コミット（ネイティブ専用。wasm では no-op）。
\Laurus\CommitPolicy::intervalMs(
    int $ms,   // 少なくともこの間隔（ミリ秒）でコミット
): CommitPolicy
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `CommitPolicy::manual()` | デフォルト。エンジンは自動でコミットせず、呼び出し側がすべての `commit()` を駆動します。 |
| `CommitPolicy::everyDocs($n)` | 適用したドキュメント `$n` 件ごとに自動コミットします。カウントは単一 ingest とバッチ ingest の両方にまたがり、バッチ **内** でも `$n` 件ごとにトリガーされます。 |
| `CommitPolicy::intervalMs($ms)` | バックグラウンドタイマーにより、少なくとも `$ms` ミリ秒ごとに自動コミットします。ingest がアイドル状態でも、末尾の部分バッチがコミットされます。`everyDocs` の時間ベース版です。デフォルト: なし。`0`（または負の値）で自動コミット無効。**ネイティブ専用** — wasm では no-op です（WebAssembly にはバックグラウンドスレッドがありません）。値は構築されますが、タイマーによるコミットは発生しません。 |

`CommitPolicy::everyDocs(0)` は有効で、自動コミットを無効化します。
`CommitPolicy::manual()` と等価です。

コミットポリシーは WAL 同期ポリシーと**直交（orthogonal）**しています。
`WalSyncPolicy` は耐久性のために WAL をいつ `fsync` するかを制御するのに対し、
`CommitPolicy` はストアをいつ実体化し、保留中の変更をいつ検索可能にするかを
制御します。両者は独立して設定します。

```php
// 適用したドキュメント 1000 件ごとに自動コミットし、WAL ポリシーはデフォルトを維持。
$index = new \Laurus\Index(null, $schema, null, \Laurus\CommitPolicy::everyDocs(1000));

foreach ($docs as $id => $doc) {
    $index->putDocument($id, $doc); // エンジンが 1000 件ごとに自動でコミットする
}
```

### クエリのキャッシュの上限

検索は、読んだものと計算したものを残し、次の検索で使い回します。`$queryCacheLimits` は、
それに使うメモリの上限をバイト数で指定します。どちらの上限も、セグメントがいくつ
あっても、インデックス全体に対するものです（Issue #2105）。

#### QueryCacheLimits

`Laurus\QueryCacheLimits` は 2 つの上限を持つイミュータブルな値オブジェクトです。
`Index` コンストラクタの `$queryCacheLimits` 引数に渡します。

```php
new \Laurus\QueryCacheLimits(?int $maxCacheMemory = null, ?int $maxFilterCacheMemory = null)
```

| パラメータ | デフォルト | 説明 |
| :--- | :--- | :--- |
| `$maxCacheMemory` | `null` (512 MiB) | 検索した語の posting list と統計が使うメモリの上限。増やす目安は [Posting キャッシュ](../concepts/search/lexical_search.md#posting-キャッシュposting-cache) を参照してください。 |
| `$maxFilterCacheMemory` | `null` (128 MiB) | filter がマッチしたドキュメントが使うメモリの上限。入る filter の数は [フィルタ結果キャッシュ](../concepts/search/lexical_search.md#フィルタ結果キャッシュfilter-result-cache) を参照してください。 |

省略した上限はデフォルトのままです。`0` にするとキャッシュを使いません。検索で
見つかるドキュメントは同じですが、毎回すべてを読み、計算し直します。メモリを先に
確保することはありません。上限はインデックスに保存されないので、開くたびに渡して
ください。

負の数を渡すと `\ValueError` がスローされます。上限は `getMaxCacheMemory()` と
`getMaxFilterCacheMemory()` で読めます。

```php
// posting list と語の統計に 1 GiB まで使います。
$limits = new \Laurus\QueryCacheLimits(1024 * 1024 * 1024);
$index = new \Laurus\Index("./myindex", null, null, null, $limits);

echo $limits;
// QueryCacheLimits(maxCacheMemory=1073741824, maxFilterCacheMemory=134217728)
```

---

## Schema

`Index` のフィールドとインデックスタイプを定義します。

```php
new \Laurus\Schema()
```

### フィールドメソッド

| メソッド | 説明 |
| :--- | :--- |
| `addTextField(string $name, bool $stored = true, bool $indexed = true, bool $termVectors = true, bool $docValues = true, ?string $analyzer = null, bool $multiValued = false, int $positionIncrementGap = 100, bool $highlightOffsets = false, bool $readings = false): void` | 全文フィールド（転置インデックス、BM25）。`$docValues` は値を DocValues（ソート・ファセット・集計が読み取る列指向ストア）にもコピーするかどうかを制御します（Issue #1047）。`$stored` も `true` の場合のみ有効です。`$multiValued = true` で文字列のシーケンシャル配列を受け付けます（Issue #1175）: term クエリはいずれかの要素がタームを含めばマッチし、フレーズクエリは slop が `$positionIncrementGap`（デフォルト 100。`0` にすると要素を連結したものとして付番）に達しない限り 2 つの要素をまたぎません。値は文字列の配列として読み戻されます。`$analyzer` にはパラメータ不要の組込名（`"standard"` / `"english"` / `"keyword"` / `"simple"` / `"noop"`）、または `addAnalyzer` で登録済みの任意のカスタム名（Japanese/Lindera アナライザーなど）を指定できます。`$highlightOffsets = true` を渡すと、フィールドのトークンをハイライトのために保存し（Issue #1879）、検索は hit ごとに本文を解析し直さずにハイライトします。効くのは、indexed かつ stored のフィールドだけです。最後の引数 `$readings = true` を渡すと、フィールドの語がどう読まれたかを記録し（Issue #2019）、綴りの訂正が、打った語と同じ読みの語を候補にできるようにします。アナライザが読みを出す必要があり（`reading` を設定した `lindera` tokenizer）、効くのは indexed のフィールドだけです。 |
| `addIntegerField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | 64 ビット整数フィールド。`$multiValued = true` で整数配列を受け付け（範囲クエリは "any match"）。`$docValues` は上記を参照。 |
| `addFloatField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | 64 ビット浮動小数点フィールド。`$multiValued = true` で浮動小数点配列を受け付け（範囲クエリは "any match"）。`$docValues` は上記を参照。 |
| `addBooleanField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | ブールフィールド。`$multiValued = true` で `bool` のシーケンシャル配列を受け付け（`flags:true` のような term クエリはいずれかの要素が値と等しければマッチ。値は `bool` の配列として読み戻されます）。`$docValues` は上記を参照。 |
| `addBytesField(string $name, bool $stored = true, bool $multiValued = false): void` | 生バイトフィールド。`$docValues` オプションはありません —— `Bytes` の値は設定にかかわらず DocValues に一切書き込まれないためです。`$multiValued = true` を渡すと base64 文字列のシーケンシャル配列を受け付け（Issue #1176）、単一の base64 文字列と同じ方法で要素ごとにデコードされます。`Bytes` はそもそもインデックスされないため、他の `$multiValued` オプションと異なりクエリ一致の意味論はなく、保存時の形と取り込み時の許容個数を変えるだけです。値はスカラーフィールドと同様、バイナリ文字列の配列として読み戻されます。 |
| `addGeoField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | 地理座標フィールド（緯度/経度）。`$multiValued = true` で `["lat" => .., "lon" => ..]` 配列の配列を受け付け（距離 / バウンディングボックスクエリはいずれかのポイントが条件を満たせばマッチ）。`$docValues` は上記を参照。 |
| `addGeo3dField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | 3D ECEF カルテシアン座標フィールド（x, y, z はメートル）。`$multiValued = true` で `["x" => .., "y" => .., "z" => ..]` 配列の配列を受け付け（距離 / バウンディングボックス / nearest クエリはいずれかのポイントが条件を満たせばマッチ）。詳細は [Geo3d の概念](../concepts/geo3d.md)。`$docValues` は上記を参照。 |
| `addDatetimeField(string $name, bool $stored = true, bool $indexed = true, bool $multiValued = false, bool $docValues = true): void` | UTC 日時フィールド。`$multiValued = true` で RFC 3339 文字列のシーケンシャル配列を受け付け（範囲クエリはいずれかの時刻が条件を満たせばマッチ。値は UTC に正規化した RFC 3339 文字列の配列として読み戻されます）。`$docValues` は上記を参照。 |
| `addHnswField(string $name, int $dimension, ?string $distance = null, int $m = 16, int $efConstruction = 200, ?int $defaultEfSearch = null, ?string $embedder = null, ?string $quantizer = null, ?int $subvectorCount = null, ?string $rerankStorage = null, ?string $pqCodebookPath = null, float $baseWeight = 1.0): void` | HNSW 近似最近傍ベクトルフィールド。`$baseWeight` は他の vector フィールドと同時に検索されたときの相対的なスコアリング優先度（Issue #1084）。[ウェイト](../concepts/search/vector_search.md#ウェイト)を参照。整数の引数が負なら `\ValueError` を投げます（Issue #1493）。 |
| `addFlatField(string $name, int $dimension, ?string $distance = null, ?string $embedder = null, float $baseWeight = 1.0, ?string $quantizer = null): void` | Flat（総当たり）ベクトルフィールド。`$dimension` が負なら `\ValueError` を投げます（Issue #1493）。 |
| `addIvfField(string $name, int $dimension, ?string $distance = null, int $nClusters = 100, int $nProbe = 1, ?string $embedder = null, float $baseWeight = 1.0, ?string $quantizer = null): void` | IVF 近似最近傍ベクトルフィールド。整数の引数が負なら `\ValueError` を投げます（Issue #1493）。 |
| `addMultiVectorField(string $name, int $dimension, ?string $distance = null, ?string $embedder = null, ?string $storage = null, ?int $poolFactor = null): void` | 文書ごとに可変本数のトークンベクトルを保持する MultiVector フィールド。[late interaction による再採点](#lateinteractionrescore)が読み取ります（Issue #1351）。[MultiVector フィールド](../concepts/schema_and_fields.md#multivector-フィールド)を参照。`$dimension` は各トークンベクトルの長さで、正の値でなければなりません。`$distance` は `"cosine"`（デフォルト）または `"dot_product"` です。どちらもフィールドの追加時にチェックされます（`\ValueError`）。`$storage` はトークンベクトルのディスク上の要素種別を指定します（Issue #1346）— `"f32"`（デフォルト、正確）、`"f16"`（2倍小さい）、`"int8"`（約4倍小さい）、`"binary"`（32倍小さい、要素あたり 1 bit。`"cosine"` が必要）のいずれかで、こちらもフィールドの追加時にチェックされます（`\ValueError`）。`$poolFactor` は、インデックス時に似たトークンベクトルを平均して、各文書のトークンベクトルを約 `1 / $poolFactor` に減らします（デフォルト `1` はすべて保存、1 未満は `\ValueError`）。[Token pooling](../concepts/indexing/vector_indexing.md#token-pooling) を参照。`$embedder` にはトークン単位のエンベダー（`"candle_colbert"` のもの）の名前を指定し、フィールドのテキスト値と再採点のクエリテキストを埋め込みます。このフィールドはベクトル検索の対象にならず、トークンベクトルは保存されません。`getDocuments` や検索結果には含まれません。 |

**ベクトル量子化とリランクストレージ**（HNSW フィールド。`quantizer` は Flat・IVF フィールドでも指定可）:

- `quantizer` — `"scalar_8bit"`（デフォルト、4 倍圧縮）、`"float16"`（IEEE 754 半精度、2 倍圧縮、学習不要。Issue #623）、または高圧縮率の `"product_quantization"`。Product quantization では `subvectorCount`（`dimension` を割り切れる値）が必須です。`addFlatField` と `addIvfField` は `$quantizer` を最後の引数に取り、`"scalar_8bit"` と `"float16"` を受け付けます。`"product_quantization"` は HNSW 専用で、これらのメソッドでは `\Exception` を投げます。
- `rerankStorage` — `"f32"` を指定すると完全精度の `*.hnsw.f32` サイドカーを書き出し、厳密な Stage-2 リランクを有効化します。省略すると int8 のみのセグメントを維持します。
- `pqCodebookPath` — 共有 PQ codebook のストレージ相対ファイル名（Issue #631）。`laurus train pq-codebook` CLI コマンドで一度だけ学習します。`$quantizer = "product_quantization"` との組み合わせでのみ意味を持ち、以後の commit は segment ごとの k-means 再学習の代わりに学習済み codebook で encode します。省略すると segment ごとの学習を維持します。

上記のどの `add*Field` メソッドも、`name` が `_`（`_id` を除く）で始まる場合と、`:` を含む場合は `\ValueError` を投げ、フィールドを追加しない。`fromToml` / `fromTomlFile` で読み込んだスキーマはそのようなフィールドを引き続き受け付けるため、永続化済みのスキーマも読み込めるが、そこから新しい `Index` を作成すると `\ValueError` になる。`:` を含むフィールド名をスキーマかセグメントに持つ既存のインデックスを開くときも、`\ValueError` になる。詳細は[フィールド命名規則](../laurus-cli/schema_format.md#フィールド命名規則)を参照。

スキーマのフォーマットが宣言していないキーは、黙ってデフォルト値のままにされるのではなく、キーを名指しする例外になる（Issue #1700）。`addAnalyzer` のコンポーネント（`["type" => "lowercase", "words" => ["the"]]` のように、引数を取らないコンポーネントも同じ）、`addEmbedder` の `$config`、`fromToml` / `fromTomlFile` の TOML（こちらは `ValueError`）が対象で、エラーは ``invalid tokenizer: unknown field `gap` ...`` のようになる。

### その他のメソッド

| メソッド | 説明 |
| :--- | :--- |
| `addEmbedder(string $name, array $config): void` | 名前付きエンベダー定義を登録します。`$config` は `"type"` キーを持つ連想配列で（下記参照）、スキーマ TOML 形式と同じ規則でデコードされます。型が無い・未知の型である・必須キーが無い場合は `\Exception`（`invalid embedder config: ...`）を投げます。 |
| `addAnalyzer(string $name, array $tokenizer, ?array $charFilters = null, ?array $tokenFilters = null): void` | カスタムアナライザー定義を登録します。`$tokenizer` は必須、`$charFilters`/`$tokenFilters` は連想配列の配列で省略可能です。各要素はスキーマ TOML/JSON 形式と同じ `{"type": "...", ...}` の形を使います（下記参照）。組み込みアナライザー用に予約された名前（`standard`、`keyword`、`english`、`simple`、`noop`）は `\ValueError` になり、その名前を定義したスキーマ（`fromToml` で読み込んだものなど）から新しい `Index` を作る場合も同じです。正規表現の構文誤りなどの意味的な妥当性は、このメソッド呼び出し時ではなく、スキーマから `Index` を構築する際にチェックされます。 |
| `analyzerNames(): array` | `addAnalyzer` で登録済み、または TOML から読み込んだカスタムアナライザー名の一覧を返します。 |
| `Schema::fromToml(string $tomlStr): Schema` | `laurus-cli create index --schema` と同じ形式の TOML 文字列からスキーマを読み込みます。TOML がスキーマとして正しくない場合は `ValueError` を投げます。 |
| `Schema::fromTomlFile(string $path): Schema` | TOML ファイルからスキーマを読み込みます。ファイルを読めない場合はパスで始まるメッセージの `Exception` を、内容がスキーマとして正しくない場合は `ValueError` を投げます。 |
| `toToml(): string` | このスキーマを `laurus-cli` と同じ形式の TOML 文字列にシリアライズします。テーブルはキーの昇順で出力されるため、往復させたスキーマはテキストではなく内容で比較してください。 |
| `toTomlFile(string $path): void` | このスキーマを TOML ファイルに書き込みます。既存のファイルは上書きします。書き込めない場合はパスで始まるメッセージの `Exception` を投げます。 |
| `setDefaultFields(array $fields): void` | クエリでフィールドが指定されていない場合に使用するデフォルトフィールドを設定します。`$fields` は文字列の配列です。 |
| `setDynamicFieldPolicy(string $policy): void` | 未宣言フィールドの扱いを設定します。`$policy` は `"strict"` / `"dynamic"`（デフォルト）/ `"ignore"`。詳細は下記を参照。 |
| `dynamicFieldPolicy(): string` | 現在のポリシーを小文字の文字列で返します。 |
| `fieldNames(): array` | このスキーマに定義されたフィールド名のリストを返します。 |

#### Dynamic field policy（動的フィールドポリシー）

ドキュメントに含まれるがスキーマに宣言されていないフィールドの扱いを制御します:

- `"strict"` — ドキュメントを拒否
- `"dynamic"`（デフォルト）— 各未宣言フィールドの型を推論してスキーマに追加。**警告**: integer フィールドに入ってきた float 値は静かに切り捨てられます（`3.14` → `3`）。厳密さが必要なら `"strict"` を使用してください
- `"ignore"` — 未宣言フィールドを静かに破棄

詳細な挙動マトリクスは [スキーマとフィールド](../concepts/schema_and_fields.md#動的スキーマ) を参照してください。

### エンベダータイプ

各型の説明を含む正規のリファレンスは [スキーマフォーマットリファレンス → エンベダー](../laurus-cli/schema_format.md#エンベダー) を参照してください。

| `"type"` | 必須キー | 任意キー | Feature Flag |
| :--- | :--- | :--- | :--- |
| `"precomputed"` | -- | -- | （常に利用可能） |
| `"candle_bert"` | `"model"` | -- | `embeddings-candle` |
| `"candle_clip"` | `"model"` | -- | `embeddings-multimodal` |
| `"openai"` | `"model"` | -- | `embeddings-openai` |
| `"candle_colbert"` | `"model"` | `"revision"`、`"query_maxlen"`、`"doc_maxlen"` | `embeddings-candle` |

`"candle_colbert"` はトークンごとに 1 本のベクトルを出力するため、MultiVector フィールド（`addMultiVectorField`）専用です。

```php
$schema->addEmbedder("colbert", ["type" => "candle_colbert", "model" => "colbert-ir/colbertv2.0"]);
$schema->addMultiVectorField("body_colbert", 128, null, "colbert");
```

### アナライザーコンポーネント

`addAnalyzer(string $name, array $tokenizer, ?array $charFilters = null, ?array $tokenFilters = null)`
および `[analyzers.<name>]` TOML セクションで使用します。`$tokenizer` は単一の
連想配列、`$charFilters`/`$tokenFilters` は連想配列の配列で、配列の順序で
適用されます。

各コンポーネントの説明を含む正規のリファレンスは [スキーマフォーマットリファレンス → アナライザ](../laurus-cli/schema_format.md#アナライザ) を参照してください。

**トークナイザー**（`$tokenizer`、必ず1つ）:

| `"type"` | 必須キー | 任意キー |
| :--- | :--- | :--- |
| `"whitespace"` | -- | -- |
| `"unicode_word"` | -- | -- |
| `"regex"` | -- | `"pattern"`（デフォルト `\w+`）、`"gaps"`（デフォルト `false`） |
| `"ngram"` | `"min_gram"`, `"max_gram"` | -- |
| `"lindera"` | `"mode"`, `"dict"` | `"user_dict"`, `"reading"` |
| `"whole"` | -- | -- |

**Char filter**（`$charFilters`、トークン化前の生テキストに適用）:

| `"type"` | 必須キー | 任意キー |
| :--- | :--- | :--- |
| `"unicode_normalization"` | `"form"`（`"nfc"`/`"nfd"`/`"nfkc"`/`"nfkd"`） | -- |
| `"pattern_replace"` | `"pattern"`, `"replacement"` | -- |
| `"mapping"` | `"mapping"`（文字列置換の連想配列） | -- |
| `"japanese_iteration_mark"` | -- | `"kanji"`（デフォルト `true`）、`"kana"`（デフォルト `true`） |

**Token filter**（`$tokenFilters`、トークン化後のトークン列に適用）:

| `"type"` | 必須キー | 任意キー |
| :--- | :--- | :--- |
| `"lowercase"` | -- | -- |
| `"stop"` | -- | `"words"`（デフォルト: 英語のストップワード）、`"remove_stopped"`（デフォルト `true`。`false` なら後ろの `"shingle"` のために印を付ける。Issue #2004） |
| `"stem"` | -- | `"stem_type"`（`"porter"`/`"simple"`/`"identity"`） |
| `"boost"` | `"boost"` | -- |
| `"limit"` | `"limit"` | -- |
| `"strip"` | -- | -- |
| `"remove_empty"` | -- | -- |
| `"flatten_graph"` | -- | -- |
| `"shingle"` | -- | `"min_shingle_size"`、`"max_shingle_size"`、`"output_unigrams"`、`"output_unigrams_if_no_shingles"`、`"token_separator"`、`"filler_token"`（Issue #2004。[スキーマの形式](../laurus-cli/schema_format.md#トークンフィルタ)を参照） |

```php
$schema = new Laurus\Schema();
$schema->addAnalyzer(
    "ja_ipadic",
    ["type" => "lindera", "mode" => "normal", "dict" => "/var/lib/lindera/ipadic"],
    [
        ["type" => "unicode_normalization", "form" => "nfkc"],
        ["type" => "japanese_iteration_mark"],
    ],
    [["type" => "lowercase"]],
);
$schema->addTextField("title", analyzer: "ja_ipadic");
```

### 距離メトリクス

| 値 | 説明 |
| :--- | :--- |
| `"cosine"` | コサイン類似度（デフォルト） |
| `"euclidean"` | ユークリッド距離 |
| `"dot_product"` | 内積 |
| `"manhattan"` | マンハッタン距離 |
| `"angular"` | 角度距離 |

ベクトルのフィールドのメソッドの `$distance` の既定値は `null` で、`"cosine"` を意味します。`addMultiVectorField` が受け付けるのは `"cosine"` と `"dot_product"` だけです。

---

## クエリクラス

### TermQuery

```php
new \Laurus\TermQuery(string $field, string $term)
```

指定フィールドに完全一致する語句を含むドキュメントを検索します。

### PhraseQuery

```php
new \Laurus\PhraseQuery(string $field, array $terms)
```

指定した語句が順序どおりに含まれるドキュメントを検索します。`$terms` は文字列の配列です。

### FuzzyQuery

```php
new \Laurus\FuzzyQuery(string $field, string $term, int $maxEdits = 2)
```

編集距離が `$maxEdits` 以内の近似一致を検索します。`$maxEdits` は 0 以上 4294967295 以下でなければならず、それ以外ではコンストラクタが `\ValueError` を投げます（Issue #1590）。

### WildcardQuery

```php
new \Laurus\WildcardQuery(string $field, string $pattern)
```

ワイルドカードパターン検索。`*` は任意の文字列、`?` は任意の1文字に、改行も含めて一致します。バックスラッシュは次の1文字をそのままの文字にするので、`'te\*'` は `te*` に一致します。

### NumericRangeQuery

```php
new \Laurus\NumericRangeQuery(string $field, mixed $min, mixed $max, ?string $numericType = null)
```

`[$min, $max]` の範囲内の数値を検索します。開いた境界には `null` を指定します。`$numericType` には `"integer"` または `"float"` を設定します。既定値の `null` は `"integer"` です。どちらの型でも、境界には `int` と `float` のどちらも渡せ、整数の範囲は `float` を切り捨てます。境界は数として比べるので、`$max` の `INF` は `null` と同じ文書に一致します。`NAN` の境界はどの値にも一致しないので、検索が `ValueError` をスローします。それ以外の型の境界（文字列、配列、`bool` など）は、クエリを作る時点で `TypeError` をスローします。

### DateTimeRangeQuery

```php
new \Laurus\DateTimeRangeQuery(string $field, ?string $min = null, ?string $max = null)
```

`[$min, $max]` の範囲内（両端を含む）の `DateTime` 値を検索します。開いた境界には `null` を指定するか、その境界を省略します。Issue #1613 より前は、両方の境界を渡す必要がありました。境界は Query DSL が受け付ける任意の形式の文字列リテラルです: RFC 3339（`"2024-01-01T09:00:00+09:00"`、UTC に正規化）、オフセットなしの `"YYYY-MM-DDTHH:MM:SS[.fff]"`（UTC）、または `"YYYY-MM-DD"`（その日の 0 時 UTC）。`DateTimeInterface` は `$dt->format(DATE_RFC3339)` で渡します。ext-php-rs のコンストラクタは失敗できないため、不正な境界はクエリの使用時（`Index::search`、`BooleanQuery`、`SearchRequest`）に `\Throwable` として報告されます。

### GeoDistanceQuery

```php
\Laurus\GeoDistanceQuery::withinRadius(
    string $field, float $lat, float $lon, float $distanceM,
): GeoDistanceQuery
```

地理的距離検索（半径指定）。指定した地点から `$distanceM` メートル以内の
`(lat, lon)` 座標を持つドキュメントを返します。

### GeoBoundingBoxQuery

```php
\Laurus\GeoBoundingBoxQuery::withinBoundingBox(
    string $field,
    float $minLat, float $minLon,
    float $maxLat, float $maxLon,
): GeoBoundingBoxQuery
```

地理的範囲（バウンディングボックス）検索。軸並行 `[$minLat, $maxLat] ×
[$minLon, $maxLon]` 内の `(lat, lon)` 座標を持つドキュメントを返します。

`$minLon > $maxLon` のときは、ボックスが日付変更線（±180°）をまたぎます。`$minLon` から東へ、
±180° を通って `$maxLon` までの範囲です（GeoJSON、RFC 7946 と同じ規約）。端がちょうど
±180° のときは、もう一方の符号で保存された点にもマッチします。

### GeoNearestQuery

```php
\Laurus\GeoNearestQuery::kNearest(
    string $field, float $lat, float $lon,
    int $k,
    ?float $maxRadiusM = null,
): GeoNearestQuery
```

`Geo` フィールドへの k 最近傍検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_nearest` と同じです（Issue #2142）。`($lat, $lon)` に最も近い `$k` 件を返します。
Boolean クエリでほかの句と並べると、それらの句に合うドキュメントの中から選びます
（[どの句が効くか](../concepts/search/lexical_search.md#geonearestquery)）。
`$maxRadiusM` メートルより遠いドキュメントは返しません。`d` メートル離れた
ドキュメントの点数は `1 / (1 + d / 1000)` です。

緯度か経度が範囲外のときと、`$k` が 0 から 4294967295 までの範囲にないときは、
クエリを作る時点で `\ValueError` を投げます。

```php
// 東京駅に近いカフェ 10 件。5 km より遠いものは含まない
$q = new \Laurus\BooleanQuery();
$q->must(new \Laurus\TermQuery("category", "cafe"));
$q->must(\Laurus\GeoNearestQuery::kNearest("location", 35.6812, 139.7671, 10, 5000.0));
$results = $index->search($q, 10)->getResults();
```

### GeoPolygonQuery

```php
\Laurus\GeoPolygonQuery::withinPolygon(
    string $field,
    array $exterior,
    ?array $holes = null,
): GeoPolygonQuery
```

`Geo` フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_polygon` と同じです。外周の中にあり、どの穴の中にもない点を持つドキュメントを
返します。外周の上の点はマッチし、穴の辺の上の点はマッチしません。どの一致も点数は
1.0 です。

頂点は、ドキュメントの点と同じく、鍵 `'lat'` と `'lon'`（float）を持つ配列です。
`$holes` は環の配列です。環は、最後の頂点が最初の頂点と違えば閉じられます。辺は 2 つの
頂点の間の近いほう（経度の差が 180° 以下のほう）を通るので、多角形は日付変更線を
またげます。

環の異なる頂点が 3 つ未満、緯度か経度が範囲外、経度の差がちょうど 180° の辺がある、
環が極を囲む、頂点に `'lat'` か `'lon'` がない、のどれかのときは、クエリを作る時点で
`\ValueError` を投げます。頂点が配列でないときと、座標が float でないときは
`\TypeError` です。

```php
$q = \Laurus\GeoPolygonQuery::withinPolygon(
    "location",
    [
        ['lat' => 35.0, 'lon' => 139.0], ['lat' => 35.0, 'lon' => 140.0],
        ['lat' => 36.0, 'lon' => 140.0], ['lat' => 36.0, 'lon' => 139.0],
    ],
    [[
        ['lat' => 35.4, 'lon' => 139.4], ['lat' => 35.4, 'lon' => 139.6],
        ['lat' => 35.6, 'lon' => 139.6], ['lat' => 35.6, 'lon' => 139.4],
    ]],
);
$results = $index->search($q, 10)->getResults();
```

### GeoPolylineQuery

```php
\Laurus\GeoPolylineQuery::withinDistance(
    string $field,
    array $vertices,
    float $distanceM,
): GeoPolylineQuery
```

`Geo` フィールドへの、折れ線からの距離の検索で、[クエリ DSL](../concepts/query_dsl.md)
の `geo_polyline` と同じです。折れ線から `$distanceM` メートル以内の点を持つドキュメントを
返します。距離は `GeoDistanceQuery` と同じく地表の距離（半径 6,371,000 m）です。各辺は
2 つの頂点の間の短いほうの大円の弧で、頂点が 1 つなら点です。点数は、最も近い点の距離を
`d` として `1 - d / $distanceM` です。

頂点の書き方は `GeoPolygonQuery` と同じです。頂点がない、緯度か経度が範囲外、対蹠点
（とそこから約 640 m 以内の点）を結ぶ辺がある、頂点に `'lat'` か `'lon'` がない、の
どれかのときは、クエリを作る時点で `\ValueError` を投げます（対蹠点を結ぶ辺には、間に
頂点を置いてください）。頂点が配列でないときと、座標が float でないときは
`\TypeError` です。

### Geo3dDistanceQuery

```php
\Laurus\Geo3dDistanceQuery::withinSphere(
    string $field,
    float $x, float $y, float $z,
    float $distanceM,
): Geo3dDistanceQuery
```

3D ECEF 座標フィールドへの球距離検索。中心 `(x, y, z)` から `$distanceM` メートル以内
の座標を持つドキュメントを返します。ECEF の理論については
[Geo3d の概念](../concepts/geo3d.md) を参照。

### Geo3dBoundingBoxQuery

```php
\Laurus\Geo3dBoundingBoxQuery::withinBox(
    string $field,
    float $minX, float $minY, float $minZ,
    float $maxX, float $maxY, float $maxZ,
): Geo3dBoundingBoxQuery
```

軸並行 3D 範囲（AABB）検索。

### Geo3dNearestQuery

```php
\Laurus\Geo3dNearestQuery::kNearest(
    string $field,
    float $x, float $y, float $z,
    int $k,
    ?float $maxRadiusM = null,
): Geo3dNearestQuery
```

3D ECEF 座標フィールドへの k 最近傍検索。`(x, y, z)` に最も近い `k` 件を返します。
Boolean クエリでほかの句と並べると、それらの句に合うドキュメントの中から選びます
（[どの句が効くか](../concepts/search/lexical_search.md#geonearestquery)）。
`$maxRadiusM` メートルより遠いドキュメントは返しません。`$k` は 0 以上
4294967295 以下でなければならず、それ以外では `kNearest` が `\ValueError` を
投げます（Issue #1590）。

### Geo3dPolylineQuery

```php
\Laurus\Geo3dPolylineQuery::withinDistance(
    string $field,
    array $vertices,
    float $distanceM,
): Geo3dPolylineQuery
```

3D ECEF 座標フィールドへの、折れ線からの距離の検索で、
[クエリ DSL](../concepts/query_dsl.md) の `geo3d_polyline` と同じです。折れ線から
`$distanceM` メートル以内の点を持つドキュメントを返します。各辺は 2 つの頂点を結ぶ線分で、
地表の下を通る弦です（[Geo3d の概念](../concepts/geo3d.md) を参照）。頂点が 1 つなら点
です。点数は、最も近い点の距離を `d` として `1 - d / $distanceM` です。

頂点は、ドキュメントの点と同じく、鍵 `'x'`・`'y'`・`'z'`（float、メートル）を持つ
配列です。頂点がない、座標が有限でない、頂点に `'x'`・`'y'`・`'z'` のどれかがない、の
どれかのときは、クエリを作る時点で `\ValueError` を投げます。頂点が配列でないときと、
座標が float でないときは `\TypeError` です。

### Geo3dPolygonQuery

```php
\Laurus\Geo3dPolygonQuery::withinPolygon(
    string $field,
    array $exterior,
    ?array $holes = null,
): Geo3dPolygonQuery
```

3D ECEF 座標フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo3d_polygon` と同じです。地球の中心から見た点の方向が、外周の中にあり、どの穴の
中にもないドキュメントを、高さによらず返します。外周の上の点はマッチし、穴の辺の上の
点はマッチしません。各辺は中心と 2 つの頂点を通る平面なので、多角形は日付変更線を
またげ、極を囲めます（[Geo3d の概念](../concepts/geo3d.md) を参照）。どの一致も点数は
1.0 です。

頂点は、ドキュメントの点と同じく、鍵 `'x'`・`'y'`・`'z'`（float、メートル）を持つ
配列です。`$holes` は環の配列で、`null` は穴なしです。環は、最後の頂点が最初の頂点と
違えば閉じられます。多角形は半球に収まる必要があります。座標が有限でない、頂点が中心に
ある、環の頂点の中心から見た異なる方向が 3 つ未満、多角形が半球に収まらない、頂点に
`'x'`・`'y'`・`'z'` のどれかがない、のどれかのときは、クエリを作る時点で `\ValueError`
を投げます。頂点か穴が配列でないときと、座標が float でないときは `\TypeError` です。

### BooleanQuery

```php
$bq = new \Laurus\BooleanQuery();
$bq->must($query);
$bq->should($query);
$bq->mustNot($query);
```

複合ブールクエリ。`must` 節はすべて一致する必要があり、`mustNot` 節は一致してはなりません。`should` 節はスコアリングに寄与し、`must` 節が無い場合は少なくとも1つが一致する必要があります。

### SpanQuery

```php
// 単一語句
\Laurus\SpanQuery::term(string $field, string $term): SpanQuery

// Near: slop 位置以内の語句
\Laurus\SpanQuery::near(string $field, array $terms, int $slop = 0, bool $ordered = true): SpanQuery

// NearSpans: slop 位置以内のネストされた SpanQuery 句
\Laurus\SpanQuery::nearSpans(string $field, array $clauses, int $slop = 0, bool $ordered = true): SpanQuery

// Containing: big スパンが little スパンを含む
\Laurus\SpanQuery::containing(string $field, SpanQuery $big, SpanQuery $little): SpanQuery

// Within: 最大距離での include スパンと exclude スパン
\Laurus\SpanQuery::within(string $field, SpanQuery $include, SpanQuery $exclude, int $distance): SpanQuery
```

位置・近接スパンクエリ。`near` は語句文字列の配列を受け取り、`nearSpans` は
ネスト式のために `SpanQuery` オブジェクトの配列を受け取ります（各句のフィールド
は外側の `$field` に再ルートされます）。`$slop` と `$distance` は 0 以上
4294967295 以下でなければならず、それ以外ではメソッドが `\ValueError` を投げます
（Issue #1590）。

### VectorQuery

```php
new \Laurus\VectorQuery(string $field, array $vector)
```

事前計算済みエンベディングベクトルを使った近似最近傍検索を行います。`$vector` は Float の配列で、成分はすべて有限で、32 ビットの浮動小数点数に収まる値でなければならず、それ以外では検索が `\ValueError` を投げます（Issue #1573）。長さはフィールドの次元と同じでなければならず、違えば、インデックスの中身によらず検索が `\ValueError` を投げます（Issue #1575）。

### VectorTextQuery

```php
new \Laurus\VectorTextQuery(string $field, string $text)
```

クエリ時に `$text` をエンベディングに変換してベクトル検索を行います。インデックスにエンベダーの設定が必要です。

---

## SearchRequest

高度な制御が必要な場合の完全なリクエストクラスです。引数はすべて省略できるので、設定するものだけを名前で渡せます（`new \Laurus\SearchRequest(query: "title:rust", limit: 5)`）。Issue #1613 より前は、最初の 5 つを、`null` であっても渡す必要がありました。

```php
new \Laurus\SearchRequest(
    mixed $query = null,
    mixed $lexicalQuery = null,
    mixed $vectorQuery = null,
    mixed $filterQuery = null,
    mixed $fusion = null,
    int $limit = 10,
    int $offset = 0,
    ?array $highlight = null,
    ?LateInteractionRescore $rescore = null,
    ?GroupBy $groupBy = null,
    int|bool|null $trackTotalHits = null,
    ?array $spellCorrection = null,
    ?SortBy $sortBy = null,
    ?DistanceFrom $distance = null,
)
```

| パラメータ | 説明 |
| :--- | :--- |
| `$query` | DSL 文字列または単一クエリオブジェクト。DSL 文字列は `$vectorQuery` と組み合わせられます。両方で検索し、`$vectorQuery` は DSL のベクトル部分に加わります（融合は `$fusion`、デフォルトは `RRF(k: 60)`）。それ以外で `$lexicalQuery` / `$vectorQuery` と組み合わせると `\ValueError` になります（Issue #1372）。Lexical の句は DSL に書くか、クエリオブジェクトを `$lexicalQuery` / `$vectorQuery` として渡してください。クエリオブジェクトは `$lexicalQuery` と同じく検証されます。 |
| `$lexicalQuery` | 明示的なハイブリッド検索の Lexical コンポーネント。読めるのはスキーマの lexical フィールドと `_id` だけで、それ以外のフィールド（typo やベクトルフィールドなど）は `\ValueError` を投げます（Issue #1635）。 |
| `$vectorQuery` | 明示的なハイブリッド検索の Vector コンポーネント。 |
| `$filterQuery` | スコアリング後に適用する Lexical フィルター。読めるのはスキーマの lexical フィールドと `_id` だけで、それ以外のフィールド（typo やベクトルフィールドなど）は `\ValueError` を投げます（Issue #1635）。 |
| `$fusion` | フュージョンアルゴリズム（`RRF` または `WeightedSum`）。両コンポーネント指定時のデフォルトは `RRF(k: 60)`。それ以外を渡すと `\TypeError`（`fusion must be a Laurus\RRF or a Laurus\WeightedSum`）を投げます（Issue #1555）。 |
| `$limit` | 最大結果件数（デフォルト 10）。負の値は `\ValueError` になります（Issue #1609）。 |
| `$offset` | ページネーションオフセット（デフォルト 0）。負の値は `\ValueError` になります（Issue #1609）。 |
| `$highlight` | `Index->search()` の `$highlight` と同じリストまたは連想配列の形式（Issue #1134）。[ハイライト](#ハイライト)を参照。`$limit`/`$offset` 以外は PHP レベルのデフォルトを持たないため、`$highlight` を名前付き引数で渡す場合もそれ以前の引数はすべて位置または名前で渡す必要があります。 |
| `$rescore` | 上位の結果を並べ替える `LateInteractionRescore`（Issue #1351）。それ以外のオブジェクトは `\TypeError` になります。[LateInteractionRescore](#lateinteractionrescore) を参照。`$highlight` と同じく、それ以前の引数もすべて渡す必要があります。 |
| `$groupBy` | 結果をグループ化する `GroupBy`（Issue #1297）。それ以外の値は `\TypeError` になります。[GroupBy](#groupby) を参照。`$highlight` と同じく、それ以前の引数もすべて渡す必要があります。 |
| `$trackTotalHits` | レスポンスの `getTotalHits()` のために数える一致の数（Issue #1472）。`Index->search()` と同じように読みます（[総ヒット数](#総ヒット数)を参照）。ほかの値は、リクエストを作るときに `\TypeError` か `\ValueError` になります。 |
| `$spellCorrection` | DSL 文字列の `$query` のスペルを修正します（Issue #1960）。`Index->search()` と同じように読みます（[スペル修正](#スペル修正)を参照）。読めない配列は、リクエストを作るときに例外を投げます。 |
| `$sortBy` | 結果を並べる `SortBy`（Issue #2143）。それ以外の値は `\TypeError` になります。[SortBy](#sortby) を参照。 |
| `$distance` | 各結果のある点からの距離を返す `DistanceFrom`（Issue #2143）。それ以外の値は `\TypeError` になります。[DistanceFrom](#distancefrom) を参照。 |

`SearchRequest` を `Index->search()` に渡すと、リクエスト自身の `$limit`、`$offset`、`$highlight`、`$rescore`、`$groupBy`、`$trackTotalHits`、`$spellCorrection`、`$sortBy`、`$distance` が使われ、`search` の他の引数は無視されます。

---

## LateInteractionRescore

上位の検索結果を late interaction（ColBERT の MaxSim）で再採点します（Issue #1351）。`Index->search()` の 5 番目の引数、または `SearchRequest` の `$rescore` に渡します。仕組みは [Vector 検索 → Late Interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore) を参照してください。

```php
new \Laurus\LateInteractionRescore(string $field, string|array $query, ?int $windowSize = null)
```

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `$field` | `string` | -- | MultiVector フィールド（`addMultiVectorField`）。 |
| `$query` | `string\|array` | -- | フィールドのトークン単位のエンベダー（`"candle_colbert"` のもの）が埋め込むクエリテキスト、またはクエリのトークンベクトルを数値リストのリストで渡したもの（例: `[[1.0, 0.0], [0.0, 1.0]]`。整数は拡張されます）。 |
| `$windowSize` | `int\|null` | `null`（100） | 再採点する 1 段目の上位結果の件数。最大 10,000。 |

### メソッド

| メソッド | 説明 |
| :--- | :--- |
| `getWindowSize(): int` | 再採点する上位結果の件数を返します（`$windowSize` を指定しなければ `100`）。 |
| `__toString(): string` | `LateInteractionRescore(field="tokens", window_size=100)` のような文字列表現を返します。 |

### 並び順とスコア

1 段目（lexical・vector・ハイブリッド）の上位 `$windowSize` 件を、フィールドに対する MaxSim で並べ替えます。再採点した結果の `getScore()` は MaxSim の値です。window の外の結果は 1 段目の順位とスコアのまま、再採点した結果の後に続きます（フィールドにトークンベクトルを持たない window 内の結果は、両者の間に 1 段目の順で並びます）。2 種類のスコアは比較できません。

### エラー

- コンストラクタは、`$query` が文字列でも数値リストのリストでもない場合に `\TypeError`（`query must be a string or a list of numeric lists`）を、トークンベクトルが `bool` や `string` など数値以外を含む場合に `\TypeError`（`token vector N must hold only numbers`、Issue #1630）を投げます。
- `Index->search()` と `SearchRequest` は、`$rescore` にそれ以外のオブジェクトを渡すと `\TypeError`（`rescore must be a Laurus\LateInteractionRescore`）を投げます。
- それ以外の値は検索時、検索を始める前にエンジンがチェックし、`rescore: ...` を含むメッセージの `\ValueError` を投げます。フィールドが存在しないか MultiVector フィールドでない場合、クエリがフィールドの次元を持つ有限値のベクトルを 1〜1,024 本含まない場合、テキストのクエリが空かフィールドにトークン単位のエンベダーがない場合、`$windowSize` が `1..=10,000` の範囲外の場合です。

### 例

```php
$schema = new Laurus\Schema();
$schema->addTextField("title");
$schema->addMultiVectorField("tokens", 2, "dot_product");

$index = new Laurus\Index(null, $schema);
$index->putDocument("a", ["title" => "rust", "tokens" => [[0.1, 0.0]]]);
$index->putDocument("b", ["title" => "rust language", "tokens" => [[0.9, 0.2]]]);
$index->commit();

$rescore = new Laurus\LateInteractionRescore("tokens", [[1.0, 0.0], [0.0, 1.0]], 50);
$results = $index->search("title:rust", 10, 0, null, $rescore)->getResults();
$results[0]->getId();    // "b"
$results[0]->getScore(); // ≈ 1.1 = 0.9 + 0.2（MaxSim）

// SearchRequest で同じ再採点を行う（9 番目の引数）
$results = $index->search(new Laurus\SearchRequest("title:rust", null, null, null, null, 10, 0, null, $rescore))->getResults();

// テキストのクエリには、フィールドにトークン単位のエンベダーが必要（「エンベダータイプ」を参照）
$rescore = new Laurus\LateInteractionRescore("body_colbert", "how do lifetimes work");
```

---

## GroupBy

検索結果をフィールドの値でグループ化し（Issue #1297）、1 つの文書の chunk がページを埋めないようにします。`Index->search()` か `Index->searchBatch()` の `$groupBy` 引数、または `SearchRequest` の `$groupBy` に渡します。

```php
new \Laurus\GroupBy(string $field, ?int $groupSize = null)
```

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `$field` | `string` | -- | `_id`（`addDocument` で登録した chunk は元の文書の `_id` を共有します）、または単一値で、stored で、`docValues` が有効（いずれも既定値）なテキスト・整数・浮動小数点数・真偽値・日時のフィールド。 |
| `$groupSize` | `int\|null` | `null`（1） | 各グループに残す hit の数。返す結果自身を含み、`1..=100`。 |

### メソッド

| メソッド | 説明 |
| :--- | :--- |
| `getField(): string` | グループ化に使うフィールドを返します。 |
| `getGroupSize(): int` | 各グループに残す hit の数を返します（`$groupSize` を指定しなければ `1`）。 |
| `__toString(): string` | `GroupBy(field="_id", group_size=2)` のような文字列表現を返します。 |

### 結果とエラー

このとき、返る各 `SearchResult` はグループの最上位の hit です。`getGroupKey()` はグループが共有する値で、`getInnerHits()` にはグループの残りの hit が順位順に最大 `$groupSize - 1` 件入ります。`$limit` と `$offset` はグループの数を数えます。グループ化は、融合と再採点の後の最終的な順位に対して行い、lexical・vector・ハイブリッドのどの検索でも同じように動きます。並び順、候補の数、グループの hit が `$groupSize` 件に満たないことがある理由は、[検索結果のグループ化](../concepts/search/result_grouping.md) を参照してください。

- `Index->search()`、`Index->searchBatch()`、`SearchRequest` は、`$groupBy` にそれ以外の値を渡すと `\TypeError`（`groupBy must be a Laurus\GroupBy`）を投げます。
- それ以外の値は検索時、検索を始める前にエンジンがチェックし、`group_by: ...` を含むメッセージの `\ValueError` を投げます。フィールドが存在しない、対象外の型、複数値、stored でない、または `docValues` がない場合、`$groupSize` が `1..=100` の範囲外の場合（負の値は 0 として報告されます）、`$offset + $limit` が 10,000 を超える場合です。

### 例

```php
$schema = new Laurus\Schema();
$schema->addTextField("body");

$index = new Laurus\Index(null, $schema);
$index->addDocument("manual", ["body" => "Lifetimes tie a reference to its owner."]);
$index->addDocument("manual", ["body" => "Elided lifetimes follow three rules."]);
$index->addDocument("faq", ["body" => "Why do lifetimes appear in signatures?"]);
$index->commit();

$results = $index->search("body:lifetimes", groupBy: new Laurus\GroupBy("_id", groupSize: 2))->getResults();
$results[0]->getGroupKey();                            // "faq"
$results[1]->getGroupKey();                            // "manual"
$results[1]->getInnerHits()[0]->getDocument()["body"]; // "Elided lifetimes follow three rules."

// SearchRequest で同じグループ化を行う（10 番目の引数）
$request = new Laurus\SearchRequest("body:lifetimes", null, null, null, null, 10, 0, null, null, new Laurus\GroupBy("_id", groupSize: 2));
$results = $index->search($request)->getResults();
```

---

## SortBy

検索結果を、スコアの代わりに、フィールドの値か、フィールドの点と基準点との距離の順に並べます（Issue #2143）。`Index->search()` か `Index->searchBatch()` の `$sortBy` 引数、または `SearchRequest` の `$sortBy` として渡します。

```php
new \Laurus\SortBy(string $field, ?string $order = null, mixed $center = null)
```

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `$field` | `string` | -- | `$center` を渡さない場合は、`_id` か、点でもベクトルでもない stored のフィールド。渡す場合は、stored の Geo か Geo3d のフィールド。 |
| `$order` | `string\|null` | `null`（`"asc"`） | `"asc"`（`$center` を渡した場合は近い順）か `"desc"`。大文字と小文字は区別しません。 |
| `$center` | `array\|null` | `null` | 距離を測る基準点。文書に書く形と同じ配列で、Geo フィールドには `'lat'` と `'lon'`、Geo3d フィールドには `'x'`、`'y'`、`'z'` のキーを持ちます。 |

### メソッド

| メソッド | 説明 |
| :--- | :--- |
| `getField(): string` | 並べるフィールドを返します。 |
| `getOrder(): string` | `"asc"` か `"desc"` を返します。 |
| `getCenter(): ?array` | 距離を測る基準点を返します。 |
| `__toString(): string` | `SortBy(field='year', order='asc', center=null)` のような文字列表現を返します。 |

### 結果とエラー

フィールドの値の無い文書は、昇順でも降順でも最後になります。

`$center` を渡すと、各 `SearchResult` の `getDistance()` が距離をメートルで返します。複数の点を持つ文書は、最も近い点で測ります。点の無い文書は、昇順でも降順でも最後になり、距離を持ちません。ベクトルのクエリを含む検索は、スコアの順に並ぶので、並べ替えられません。距離の測り方と、[`GeoNearestQuery`](#geonearestquery) のほうが向く場合は、[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)を参照してください。

- コンストラクタは、`$order` がほかの値の場合と、`$center` が範囲の外の場合に `\ValueError` を、`$center` がそれらのキーを持つ配列でないか座標が数でない場合に `\TypeError` を投げます。
- `Index->search()`、`Index->searchBatch()`、`SearchRequest` は、`$sortBy` にそれ以外の値を渡すと `\TypeError`（`sortBy must be a Laurus\SortBy`）を投げます。
- フィールドは検索時、検索を始める前にエンジンがチェックします。存在しないか stored でない、点のフィールドなのに `$center` が無い、`$center` の種類と合わない、検索がベクトルのクエリを含む場合は、`sort_by: ...` を含むメッセージの `\ValueError` を投げます。

### 例

```php
$schema = new Laurus\Schema();
$schema->addTextField("category");
$schema->addIntegerField("opened");
$schema->addGeoField("location");

$index = new Laurus\Index(null, $schema);
$index->putDocument("ginza", ["category" => "cafe", "opened" => 2023, "location" => ["lat" => 35.6717, "lon" => 139.765]]);
$index->putDocument("ueno", ["category" => "cafe", "opened" => 2019, "location" => ["lat" => 35.7141, "lon" => 139.7774]]);
$index->putDocument("online", ["category" => "cafe", "opened" => 2021]);
$index->putDocument("marunouchi", ["category" => "cafe", "opened" => 2015, "location" => ["lat" => 35.682, "lon" => 139.765]]);
$index->commit();

// 東京駅に近い順。
$tokyoStation = ["lat" => 35.6812, "lon" => 139.7671];
$nearest = new Laurus\SortBy("location", center: $tokyoStation);
foreach ($index->search("category:cafe", sortBy: $nearest)->getResults() as $result) {
    echo $result->getId(), " ", json_encode($result->getDistance()), "\n";
}
// marunouchi 209.49688969506573
// ginza 1073.2472049841074
// ueno 3774.7006110803723
// online null

// 新しい順。
$newest = new Laurus\SortBy("opened", order: "desc");
foreach ($index->search("category:cafe", sortBy: $newest)->getResults() as $result) {
    echo $result->getId(), "\n";
}
// ginza
// online
// ueno
// marunouchi
```

---

## DistanceFrom

検索結果のそれぞれについて、フィールドの点と基準点との距離を、メートルで `SearchResult->getDistance()` に返します（Issue #2143）。結果の順は変えません。ベクトルのクエリを含む検索を含め、どの検索でも使えます。`Index->search()` か `Index->searchBatch()` の `$distance` 引数、または `SearchRequest` の `$distance` として渡します。

```php
new \Laurus\DistanceFrom(string $field, mixed $center)
```

`$field` は stored の Geo か Geo3d のフィールドです。`$center` は [`SortBy`](#sortby) と同じ形の点で、エラーも同じです。`getField()`、`getCenter()`、`__toString()` は、`SortBy` と同じようにそれらを返します。`$center` を渡した `SortBy` は、`DistanceFrom` が無くても距離を返します。両方を渡すと、結果は `DistanceFrom` で求めた距離を持ちます。

```php
// SortBy の例のインデックス。結果はスコアの順のまま。
$fromStation = new Laurus\DistanceFrom("location", $tokyoStation);
foreach ($index->search("category:cafe", limit: 2, distance: $fromStation)->getResults() as $result) {
    echo $result->getId(), " ", json_encode($result->getDistance()), "\n";
}
// ginza 1073.2472049841074
// ueno 3774.7006110803723
```

---

## SearchResponse

`Index->search()` が返すクラスです。`Index->searchBatch()` は、クエリごとにこれを返します（Issue #1472）。

| メソッド | 説明 |
| :--- | :--- |
| `getResults(): array` | 結果のページで、`SearchResult` の配列です。 |
| `getTotalHits(): ?TotalHits` | `$trackTotalHits` を指定したときの総ヒット数。指定しなければ `null` です。 |
| `getSpellCorrection(): ?SpellCorrectionResult` | `$spellCorrection` を指定したときのスペル修正の結果（Issue #1960）。指定しなければ `null` です。 |

文字列にすると `SearchResponse(results=2, total_hits=TotalHits(value=3, relation='gte'))` になります。

### SpellCorrectionResult

検索のスペル修正の結果です（Issue #1960）。検索が修正を求めたとき、`SearchResponse::getSpellCorrection()` が返します。

| メソッド | 説明 |
| :--- | :--- |
| `getSuggestions(): array` | 調べた各語。クエリの中の順で、`suggest()` のトークンの形です。検索で十分な文書が見つかり、候補を求めなかったときは空です。 |
| `getCollations(): array` | 文書を見つけた collation。よい順に、`max_collations` 個までです（Issue #1991）。各 collation は連想配列 `['query' => string, 'totalHits' => ?TotalHits, 'corrections' => array]` で、修正したクエリ文字列、`$trackTotalHits` の求めに従って数えた総ヒット数（総数を求めないときは `null`）、置き換えた各語（`['token', 'startOffset', 'endOffset', 'word']` の形で、クエリ文字列の中のバイトの位置と、置き換えた候補）を持ちます。候補を求めなかったとき、または試したどの collation も文書を見つけなかったときは空です。 |
| `isReplaced(): bool` | レスポンスの結果と件数が、最初の collation のものか。 |

文字列にすると `SpellCorrectionResult(suggestions=2, collations=1, replaced=true)` になります。[スペル修正](#スペル修正)と[結果](../laurus/spelling_correction.md#結果)を参照してください。

### TotalHits

| メソッド | 説明 |
| :--- | :--- |
| `getValue(): int` | 数えた一致する文書の数。 |
| `getRelation(): string` | 値が正確な数なら `"eq"`、下限なら `"gte"`。 |

relation は、HTTP gateway・MCP・CLI と同じ値です。[総ヒット数](#総ヒット数)を参照してください。

---

## SearchResult

検索の 1 件の結果で、`SearchResponse->getResults()` の要素です。

```php
$result->getId()          // string   -- 外部ドキュメント識別子
$result->getScore()       // float    -- 関連性スコア
$result->getDocument()    // array|null -- 取得されたフィールド値。stored=false の場合は null
$result->getHighlights()  // array    -- 要求したフィールドごとのハイライト済みフラグメント
$result->getGroupKey()    // mixed    -- $groupBy を指定した場合、グループの値
$result->getInnerHits()   // array    -- $groupBy を指定した場合、グループの残りの hit
$result->getDistance()    // float|null -- $distance か、center のある $sortBy を指定した場合、距離（メートル）
```

`getHighlights()` は `$highlight` で指定した各フィールドをハイライト済みフラグメント（最も良いものが先頭）にマッピングします。ハイライトされなかったフィールドは配列に現れず、`$highlight` を要求しなかった場合は `[]` を返します。詳細は[ハイライト](#ハイライト)を参照してください。

`$groupBy` を指定した場合、`getGroupKey()` は結果のグループが共有する値を返します（`string`、`int`、`float`、`bool`、または日時を表す RFC 3339 の `string`。値を持たない hit では `null`）。`getInnerHits()` はグループの残りの `SearchResult` を順位順に返し、それぞれ同じグループの値を持ち、自身の inner hits は持ちません。グループ化しない検索では、`null` と `[]` を返します。詳細は [GroupBy](#groupby) を参照してください。

`$distance` か、`$center` のある `$sortBy` を指定した場合、`getDistance()` は文書の最も近い点と基準点との距離をメートルで返します。グループの inner hits も同じです。点の無い文書と、どちらも指定しなかった検索では `null` を返します。詳細は [DistanceFrom](#distancefrom) と [SortBy](#sortby) を参照してください。

---

## フュージョンアルゴリズム

### RRF

```php
new \Laurus\RRF(float $k = 60.0)
```

逆順位フュージョン（Reciprocal Rank Fusion）。Lexical と Vector の結果リストを順位位置によってマージします。`$k` は平滑化定数で、値が大きいほど上位ランクの影響が小さくなります。`$k` は有限で 0 以上でなければならず、それ以外の値では検索が `\ValueError` を投げます（Issue #1540）。

### WeightedSum

```php
new \Laurus\WeightedSum(float $lexicalWeight = 0.5, float $vectorWeight = 0.5)
```

両スコアリストをそれぞれ正規化した後、`$lexicalWeight * lexical_score + $vectorWeight * vector_score` として結合します。各重みは `[0.0, 1.0]` の範囲で、少なくとも一方が 0 より大きくなければなりません。それ以外の重みは丸めずに、検索が `\ValueError` を投げます（Issue #1540）。

---

## テキスト解析

### SynonymDictionary

```php
$dict = new \Laurus\SynonymDictionary();
$dict->addSynonymGroup(["fast", "quick", "rapid"]);
```

同義語グループの辞書です。グループ内のすべての語句は互いの同義語として扱われます。

### WhitespaceTokenizer

```php
$tokenizer = new \Laurus\WhitespaceTokenizer();
$tokens = $tokenizer->tokenize("hello world");
```

空白で分割してテキストをトークン化し、`Token` オブジェクトの配列を返します。

### SynonymGraphFilter

```php
new \Laurus\SynonymGraphFilter(SynonymDictionary $dictionary, bool $keepOriginal = true, float $boost = 1.0)
```

| パラメータ | 説明 |
| :--- | :--- |
| `$dictionary` | 同義語グループのソース。 |
| `$keepOriginal` | `true`（デフォルト）の場合は元のトークンも同義語と並べて保持します。 |
| `$boost` | 同義語ごとの重み。同義語の最初の語のトークンに付き、複数語の同義語のほかの語は `1` のままです（デフォルト `1.0`、重みなし）。 |

```php
$filter = new \Laurus\SynonymGraphFilter($dictionary, true, 1.0);
$expanded = $filter->apply($tokens);
```

`SynonymDictionary` の同義語でトークンを展開するトークンフィルターです。

### Token

```php
$token->getText()               // string  -- トークンテキスト
$token->getPosition()           // int     -- トークンストリーム内の位置
$token->getStartOffset()        // int     -- 元テキスト内の UTF-8 バイト開始オフセット
$token->getEndOffset()          // int     -- 元テキスト内の UTF-8 バイト終了オフセット
$token->getBoost()              // float   -- スコアブースト係数（1.0 = 調整なし）
$token->isStopped()             // bool    -- ストップフィルターによって除去されたかどうか
$token->getPositionIncrement()  // int     -- 前のトークンの位置との差分
$token->getPositionLength()     // int     -- このトークンがカバーする位置数
$token->getTokenType()          // ?string -- トークン種別（例: "alphanum"）
```

オフセットは PHP の文字列と同じくバイト数なので、`substr($text, $start, $end - $start)` でトークンのテキストを取り出せます。

`getTokenType()` は `"alphanum"`、`"num"`、`"cjk"`、`"katakana"`、`"hiragana"`、`"hangul"`、`"punctuation"`、`"whitespace"`、`"synonym"`、`"email"`、`"url"`、`"other"` のいずれか、または `null` を返します。`SynonymGraphFilter::apply()` は各トークンのオフセットと種別を保ち、挿入する同義語には種別 `"synonym"` と、置き換える語のオフセットを付けます。

---

## フィールド値の型マッピング

PHP の値は自動的に Laurus の `DataValue` 型に変換されます：

| PHP 型 | Laurus 型 | 備考 |
| :--- | :--- | :--- |
| `null` | `Null` | |
| `true` / `false` | `Bool` | |
| `int` | `Int64` | |
| `float` | `Float64` | |
| `string` | `Text` | |
| `array`（`int`、シーケンシャル） | `Int64Array` | 多値整数フィールド。ベクトルフィールドでは配列を `f32` にキャスト。空の `array` は空の `Int64Array` |
| `array`（数値、シーケンシャル） | `Float64Array` | 多値浮動小数点フィールド（整数は拡張）。ベクトルフィールドでは配列を `f32` にキャスト |
| `array`（`"lat"`, `"lon"`） | `Geo` | 2 つの `float` 値 |
| `array`（`"x"`, `"y"`, `"z"`） | `GeoEcef` | 3 つの `float` 値（メートル単位、3D ECEF 直交座標） |
| `array`（`["lat" => .., "lon" => ..]` 配列の配列） | `GeoArray` | シーケンシャル配列。フィールドに `$multiValued = true` が必要 |
| `array`（`["x" => .., "y" => .., "z" => ..]` 配列の配列） | `GeoEcefArray` | シーケンシャル配列。フィールドに `$multiValued = true` が必要 |
| `array`（数値リストのリスト、シーケンシャル。例: `[[0.1, 0.2], [0.3, 0.4]]`） | `VectorArray` | MultiVector フィールドのトークンベクトル（Issue #1351）。内側の配列はキー付きの地理座標ではなくリストなので、両者が衝突することはない。整数は拡張される。`bool` や `string` の要素は `\TypeError`（"token vector N must hold only numbers"）。ベクトルの本数と次元はフィールドに対してチェックされる（`\ValueError`）。保存されないため、`getDocuments` や検索結果には含まれない |
| `string`（ISO 8601） | `DateTime` | ISO 8601 形式からパース |
| `array`（ISO 8601 文字列、シーケンシャル） | `DateTimeArray` | 全要素が ISO 8601 としてパースできる場合のみ選ばれる。フィールドに `$multiValued = true` が必要 |
| `array`（`string`、シーケンシャル。すべてが ISO 8601 ではない） | `TextArray` | 多値テキストフィールド（Issue #1175）。文字列の配列として読み戻される。フィールドに `$multiValued = true` が必要。宣言済みの多値 `Bytes` フィールドでは、同じ base64 文字列の配列が要素ごとにデコードされる（Issue #1176） |
| `array`（`bool`、シーケンシャル） | `BoolArray` | 全要素が `bool` であること。`[true, 1]` のような混在配列はエラー（"numeric array elements must be numeric"）。フィールドに `$multiValued = true` が必要 |

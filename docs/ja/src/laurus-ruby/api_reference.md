# API リファレンス

## キーワード引数

以下で既定値が `nil` のキーワード引数（`highlight: nil`、`quantizer: nil` など）は、`nil` を明示して渡しても、省略したときと同じになります（Issue #1616）。それ以外の既定値のキーワード引数は、そうはなりません。数や文字列の引数（`limit: 10`、`distance: "cosine"` など）は `nil` で `TypeError` になり、真偽値の引数（`stored: true` など）は、Ruby の扱いどおり `nil` を `false` として受け付けます。

## Index

Laurus 検索エンジンをラップするメインクラスです。

```ruby
Laurus::Index.new(path: nil, schema: nil, wal_sync_policy: nil, commit_policy: nil, query_cache_limits: nil)
```

### コンストラクタ

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `path:` | `String \| nil` | `nil` | 永続ストレージのディレクトリパス。`nil` の場合はインメモリインデックスを作成します。指定した場合、そのディレクトリは `laurus-cli create index`/`--index-dir` と同じ `<path>/schema.toml` + `<path>/store/` というレイアウトに従うため、ここで作成したインデックスは CLI からも開けます（逆も同様）。詳細は下記を参照。 |
| `schema:` | `Schema \| nil` | `nil` | スキーマ定義。新規にファイルベース（またはインメモリ）インデックスを*作成*する場合のみ意味を持ちます。既存のファイルベースインデックスを再オープンする場合は省略する必要があり、永続化済みのスキーマが代わりに読み込まれます。新規インデックスで省略した場合は空のスキーマが使用されます。 |
| `wal_sync_policy:` | `WalSyncPolicy \| nil` | `nil` | 先行書き込みログ（WAL）の耐久性ポリシー。`nil` の場合はデフォルトのレコードごと fsync を維持します。[WAL 同期ポリシーと耐久性](#wal-同期ポリシーと耐久性) を参照。 |
| `commit_policy:` | `CommitPolicy \| nil` | `nil` | 自動コミットポリシー。`nil` の場合はデフォルトの manual モード（呼び出し側がすべての `commit` を駆動）を維持します。[コミットポリシーと自動コミット](#コミットポリシーと自動コミット) を参照。 |
| `query_cache_limits:` | `QueryCacheLimits \| nil` | `nil` | クエリのキャッシュが使うメモリの上限。`nil` の場合はデフォルトを使用します。[クエリのキャッシュの上限](#クエリのキャッシュの上限) を参照。 |

**ファイルベースインデックスの作成 vs 再オープン**（`path:` を指定した場合）: `<path>/schema.toml` がまだ存在しない場合、この呼び出しは新規インデックスを**作成**し、`schema:`（省略時は空のスキーマ）をそこに永続化します。`<path>/schema.toml` が既に存在する場合、この呼び出しは既存インデックスを**再オープン**します -- `schema:` は省略しなければならず、指定すると `ArgumentError` が発生します（どちらのスキーマを優先すべきか曖昧になるため）。`path:` がこの規約導入以前のレイアウト（`schema.toml` が無く、セグメントファイルが `path:` 直下にある）のインデックスを含んでいる場合も `ArgumentError` になります。`path:` に `store/` があり `schema.toml` がない場合も `ArgumentError` になります（Issue #1560）。`store/` に以前のインデックスのドキュメントが残っている可能性があるため、何も書き込まず何も削除しません。そのインデックスを開くには `schema.toml` を戻し、新しいインデックスを作るには `store/` を削除してください。このチェックより前の版は、そのような `store/` を新しいインデックスのストレージとして開き、そのドキュメントを返していました。同じ時に、ほかの呼び出し（同じプロセスでも、別のプロセスでも）が `path:` のインデックスを作成または open している場合は、待たずにすぐ `RuntimeError` が発生します。その呼び出しが終わってからやり直してください（Issue #1665）。

### メソッド

| メソッド | 説明 |
| :--- | :--- |
| `put_document(id, doc)` | ドキュメントをアップサート（upsert）します。同じ ID の既存バージョンをすべて置換します。 |
| `add_document(id, doc)` | 既存バージョンを削除せずにドキュメントチャンクを追記します。 |
| `put_documents(docs)` | バッチ upsert。`docs` は `[id, hash]` ペアの `Array` で、バッチごとに WAL fsync 1 回で順に適用します（重複 ID はデデュープ、最後が勝ち）。最初の不正エントリで fail-fast し、適用済みの prefix はロールバックされません。エンジンが断った文書は、その文書を `put_document` に渡したときと同じ例外（予約名のフィールドなど呼び出し側の誤りなら `ArgumentError`）が発生し、メッセージで文書の位置と ID を示します: `batch ingest failed at doc 1 (id 'b') after 1 documents were applied: ...`（Issue #1627）。String と Hash の `[id, hash]` でない組は `TypeError`（要素が 2 つでない Array は `ArgumentError`）が発生し、中身を変換できない文書は `put_document` がその文書で発生させるのと同じ例外が発生します。どちらもメッセージの先頭に位置が付きます: `documents[1]: ...`（Issue #1630）。 |
| `add_documents(docs)` | バッチチャンク追記。エラーも含めて `put_documents` と同様ですが、繰り返した ID は別バージョンとして蓄積されます。 |
| `get_documents(id) -> Array<Hash>` | 指定 ID の全保存バージョンを返します。 |
| `delete_documents(id)` | 指定 ID の全バージョンを削除します。 |
| `commit` | バッファリングされた書き込みをフラッシュし、すべての保留中の変更を検索可能にします。 |
| `flush_wal` | WAL の耐久バリアをオンデマンドで強制します。未同期の WAL レコードを同期的に fsync し、`nil` を返します。group-commit ポリシー下で実行する場合に有用です（下記参照）。 |
| `search(query, limit: 10, offset: 0, highlight: nil, rescore: nil, group_by: nil, track_total_hits: nil, spell_correction: nil, sort_by: nil, distance: nil) -> SearchResponse` | 検索クエリを実行し、結果のページを `results` に持つ [`SearchResponse`](#searchresponse) を返します。`track_total_hits:` で総ヒット数を求められます（Issue #1472、[総ヒット数](#総ヒット数)を参照）。`spell_correction:` は、検索で見つかる文書が少ないときに、クエリ文字列のスペルを修正します（Issue #1960、[スペル修正](#スペル修正)を参照）。`rescore:` には上位の結果を並べ替える `LateInteractionRescore` を渡します（Issue #1351）。それ以外の値は `TypeError` になります。[LateInteractionRescore](#lateinteractionrescore) を参照。`group_by:` には結果をフィールドの値でグループ化する `GroupBy` を渡します（Issue #1297）。このとき `limit:` と `offset:` はグループの数を数えます。それ以外の値は `TypeError` になります。[GroupBy](#groupby) を参照。`sort_by:` には結果をフィールドの値か距離の順に並べる [`SortBy`](#sortby) を、`distance:` には各結果のある点からの距離を返す [`DistanceFrom`](#distancefrom) を渡します（Issue #2143）。それ以外の値は `TypeError` になります。 |
| `search_batch(queries, limit: 10, offset: 0, highlight: nil, group_by: nil, track_total_hits: nil, spell_correction: nil, sort_by: nil, distance: nil) -> Array<SearchResponse>` | 独立した複数の検索を 1 回の呼び出しで実行します。各クエリは内部の tokio ランタイム上で並列に dispatch されます。`responses[i]` は `queries[i]` の [`SearchResponse`](#searchresponse) で、自分の `total_hits` と `spell_correction` を持ちます。入力が空の配列の場合は `[]` を返します。`highlight:`、`group_by:`、`track_total_hits:`、`spell_correction:`、`sort_by:`、`distance:` はバッチ内のすべてのクエリに同一に適用されます。ただし要素の `SearchRequest` には、その要素自身の値を使います。`rescore:` キーワードはありません。要素の `SearchRequest` は、その `rescore:` で再採点されます。変換できないクエリやエンジンが断ったクエリは、`search` がそのクエリで発生させるのと同じ例外が発生し、メッセージの先頭にクエリの位置が付きます: `queries[1]: ...`（Issue #1627）。 |
| `stats -> Hash` | インデックス統計（`"document_count"`、`"vector_fields"`）を返します。 |
| `suggest(field, text, num_sug: nil, suggest_mode: nil, ...) -> Hash` | 文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します（Issue #1945）。[スペル修正の候補](#スペル修正の候補)を参照してください。 |
| `suggest_phrase(field, text, size: nil, smoothing: nil, ...) -> Hash` | Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を shingle のフィールドから提案します（Issue #2004）。[句の修正候補](#句の修正候補)を参照してください。 |

### `search` の query 引数

`query` パラメータは以下のいずれかを受け付けます：

- **DSL 文字列**（例: `"title:hello"`、`"content:\"memory safety\""`)
- **Lexical クエリオブジェクト**（`TermQuery`、`PhraseQuery`、`BooleanQuery` など）
- **Vector クエリオブジェクト**（`VectorQuery`、`VectorTextQuery`）
- **`SearchRequest`**（完全な制御が必要な場合）

`query` が `SearchRequest` の場合は、その `limit:`、`offset:`、`highlight:`、`rescore:`、`group_by:`、`track_total_hits:`、`spell_correction:`、`sort_by:`、`distance:` が使われ、`search` のキーワード引数は無視されます。

`search_batch` の `queries` 配列の各要素も同じ種類の値を受け付けます。DSL 文字列・クエリオブジェクト・`SearchRequest` を 1 つのバッチ内で混在させることもできます。

### 総ヒット数

`search`・`search_batch`・`SearchRequest.new` は `track_total_hits:` を受けます（Issue #1472）。一致する文書の数を、レスポンスの `total_hits` に入れるよう求める引数で、HTTP gateway の `"track_total_hits"` と同じ値を受けます。

| 値 | 数えるもの |
| :--- | :--- |
| `nil` または `false`（既定） | 何も数えません。`total_hits` は `nil` です。 |
| 1 以上の Integer | 一致がその数より少なければ正確に数えます。数がその数に届くと、`total_hits` はその数で、relation は `"gte"` です。 |
| `true` | すべての一致を数えます。 |

数えるにはコストがかかります。数が上限に届くまで、block-max pruning が飛ばすはずの文書を飛ばせないためです。ベクトル・ハイブリッド・グループ化の検索で総数が何を数えるかは、エンジンが決めます。[総ヒット数](../laurus/engine.md#総ヒット数)を参照してください。`0` はエンジンが `ArgumentError`（`track_total_hits must count at least 1 match, got UpTo(0)`）で断ります。負の Integer と `u64::MAX` を超える Integer は `ArgumentError`、ほかのクラスの値は `TypeError`（`track_total_hits must be true, false or an Integer from 0 to 18446744073709551615, got "1000"`）になります。`"1000"` や `:all` のような真とみなされる値を、`true` としては読みません。

`body:rust` に一致する 5 つの文書に対して実行すると、次のようになります。

```ruby
response = index.search("body:rust", limit: 2, track_total_hits: 3)
response.results.length # => 2
response.total_hits     # => TotalHits(value=3, relation='gte')

response = index.search("body:rust", limit: 2, track_total_hits: true)
response.total_hits     # => TotalHits(value=5, relation='eq')

index.search("body:rust", limit: 2).total_hits # => nil
```

### ハイライト

`search`/`search_batch` の `highlight:` キーワード（Issue #1134）は、各ヒットの `SearchResult#highlights` にフィールドごとのハイライト済みフラグメントを要求します。以下のいずれかを受け付けます。

- **フィールド名の配列**: `highlight: ["body"]`
- **Hash**: 必須の `fields` キー（String または Symbol）に加えて、`HighlightConfig` の任意の設定（`max_fragments`、`fragment_size`、`tag`、`css_class`、`require_field_match`、`max_analyzed_chars`、`return_entire_field_if_no_highlight`。キーは String・Symbol どちらも可）を指定 — 例: `highlight: {fields: ["body"], tag: "em", max_fragments: 2}`

```ruby
results = index.search("body:rust", highlight: ["body"]).results
results[0].highlights # => {"body" => ["<mark>Rust</mark> is a systems programming language."]}
```

ハイライトは `search`/`search_batch` に渡したクエリ（または `SearchRequest` の `query`/`lexical_query`、下記参照）に従い、`stored: true` のテキストフィールドのみハイライト可能です。存在しない、保存されていない、テキスト型でないフィールドは黙ってスキップされます。`highlight:` を省略すると、すべての結果の `highlights` は空のままになります。同じ `highlight:` キーワードは `SearchRequest.new` でも使用できます。

### スペル修正の候補

`suggest(field, text, ...)` は、文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します。Elasticsearch の term suggester と同じ働きです（Issue #1945）。文字列をフィールドのアナライザーで解析し、すべてのトークンを commit 済みの索引の 1 つのスナップショットで確かめます。[文字列の修正候補](../laurus/spelling_correction.md#文字列の修正候補)を参照してください。[HTTP ゲートウェイのグループ化の例](../laurus-server/http_gateway.md#グループ化付き検索)の 4 つの chunk に対しては、次のようになります。

```ruby
index.suggest("body", "Rust ownrship ruls")
# => {"tokens" => [{"field" => "body", "token" => "rust", "start_offset" => 0, "end_offset" => 4, "suggestions" => []}, {"field" => "body", "token" => "ownrship", "start_offset" => 5, "end_offset" => 13, "suggestions" => [{"word" => "ownership", "score" => 0.875, "freq" => 1}]}, {"field" => "body", "token" => "ruls", "start_offset" => 14, "end_offset" => 18, "suggestions" => [{"word" => "rules", "score" => 0.75, "freq" => 1}, {"word" => "rust", "score" => 0.5, "freq" => 3}]}]}
```

結果は、アナライザーが返す順に、トークンごとに 1 つの要素を持ちます。各要素は、フィールド（Issue #1960）、解析後のトークン、文字列の中のバイトの位置（UTF-8）、良い順の候補を持ち、候補はそれぞれ語、スコア、文書頻度を持ちます。キーは `stats` と同じく String です。候補の無いトークンは空の Array を持ちます。"rust" は索引にあるので、既定のモードでは候補が出ません。トークンそのものが候補になることはありません。

キーワードは `SuggestRequest` の設定で、[要求](../laurus/spelling_correction.md#要求)で説明しています。省いたもの、`nil` にしたものは既定値になります。

| キーワード | 既定値 | 説明 |
| :--- | :--- | :--- |
| `num_sug:` | `5` | 1 トークンあたりの候補の最大数。1 以上 |
| `suggest_mode:` | `"when_not_in_index"` | どのトークンに候補を出すか。`"when_not_in_index"`（どの文書にも無いトークンだけ）、`"more_popular"`（トークンより多くの文書にある語だけ）、`"always"` のいずれか。ASCII の大文字・小文字は区別しない |
| `max_edits:` | `2` | 候補とトークンの編集距離の上限。1 か 2 |
| `min_prefix:` | `1` | 候補がトークンと共有する先頭のコードポイントの数 |
| `max_inspections:` | `5` | 求める候補 1 つあたりに残す候補の数。1 以上 |
| `accuracy:` | `0.5` | 候補のスコアの下限。スコアは文字列の距離による（既定では `1 - 編集距離 / 長さ`） |
| `threshold_frequency:` | `0` | 候補が含まれていなければならない文書の数。1 以上なら、その数を超える文書の数（整数）。1 未満なら、文書の数に対する割合 |
| `min_query_length:` | `4` | 候補を出すトークンの最短の長さ（コードポイント） |
| `max_query_length:` | 上限なし | 候補を出すトークンの最長の長さ（コードポイント）。`min_query_length:` 以上 |
| `max_query_frequency:` | `0.01` | 候補を出すトークンを含んでよい文書の数の上限。1 以上なら文書の数（整数）、1 未満なら文書の数に対する割合 |
| `comparator:` | `"noisy_channel"` | 候補の順序。`"noisy_channel"`（文書頻度と編集距離による noisy channel のスコアの順）、`"score"`（スコア、次に文書頻度の順。Lucene の既定）か `"frequency"`（文書頻度、次にスコアの順） |
| `string_distance:` | `"internal"` | 候補に点を付ける文字列の距離（Issue #1994）。`"internal"`（`1 - 編集距離 / 長さ`。長さは短いほうのコードポイントの数）、`"damerau_levenshtein"`（同じ値）、`"levenshtein"`（`1 - 編集距離 / 長さ`。長さは長いほうの UTF-16 の code unit の数で、入れ替えは 2 回の編集）、`"jaro_winkler"` か `"ngram"`。Elasticsearch の `string_distance` と同じで、ASCII の大文字小文字を区別しない |

索引済みの Text フィールドでないフィールド、範囲外の設定、laurus が読まないモード・順序・文字列の距離の名前、メソッドが受けないキーワードは、`ArgumentError` になります。

```ruby
index.suggest("body", "ruls", suggest_mode: "missing")
# ArgumentError: Invalid argument: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
index.suggest("body", "ruls", size: 3)
# ArgumentError: unknown keyword: :size
```

サーバーが件数を 32 ビットで読むのと同じく、負の数と 4294967295 を超える数は `ArgumentError` になります。型の違う値は、Integer でない件数（`num_sug: 2.9`）を含めて `TypeError` になります。

### 句の修正候補

`suggest_phrase(field, text, ...)` は、Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を提案します（Issue #2004）。単語ごとの候補は索引済みの Text フィールドのタームから取り、候補の組み合わせのそれぞれに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、2 つの候補のうち、次の単語に合うほうが選ばれます。[句の修正候補](../laurus/spelling_correction.md#句の修正候補)を参照してください。フィールドは、unigram も出す `shingle` フィルターで解析します。こうすると、フィールドのタームが、単語と、2〜3 語の並びを持ちます。同じ文字列をこのフィールドにもう一度入れます。HTTP ゲートウェイの[句の修正候補の例](../laurus-server/http_gateway.md#句の修正候補)では、次のようになります。

```ruby
schema = Laurus::Schema.new
schema.add_analyzer("words", { type: "regex" }, token_filters: [{ type: "lowercase" }])
schema.add_analyzer(
  "shingles",
  { type: "regex" },
  token_filters: [{ type: "lowercase" }, { type: "shingle", min_shingle_size: 2, max_shingle_size: 3 }]
)
schema.add_text_field("title", analyzer: "words")
schema.add_text_field("title_shingles", analyzer: "shingles", stored: false)
schema.set_default_fields(["title"])
index = Laurus::Index.new(schema: schema)
titles = ["noble warriors", "nobel prize", "ball game", "bell tower", "bell tower", "bell tower"]
titles.each.with_index(1) do |title, i|
  index.put_document(i.to_s, { "title" => title, "title_shingles" => title })
end
index.commit

index.suggest_phrase("title_shingles", "noble prize", suggest_mode: "always", pre_tag: "<em>", post_tag: "</em>")
# => {"suggestions" => [{"text" => "nobel prize", "score" => 0.2738218307495117, "highlighted" => "<em>nobel</em> prize"}]}
index.suggest_phrase("title_shingles", "noble prize", suggest_mode: "always", confidence: 0)
# => {"suggestions" => [{"text" => "nobel prize", "score" => 0.2738218307495117, "highlighted" => nil}, {"text" => "noble prize", "score" => 0.06113471835851669, "highlighted" => nil}]}
```

「noble prize」は実在する単語の誤りです。「noble」はフィールドにある単語なので、`suggest_mode: "always"` のときだけ候補を受けます。結果は良い順の Hash `{"suggestions" => [...]}` です。修正候補はそれぞれ、`"text"`（解析した単語を空白でつないだもの）、`"score"`、`"highlighted"`（変えた単語の連なりを `pre_tag:` と `post_tag:` で囲んだ文字列。タグが無ければ `nil`）を持ちます。返すのは、元の文字列の点の `confidence:` 倍（既定は 1.0）を上回るものだけです。`confidence:` を 0 にすると、元の文字列が後に続きます。既定のモードでは、フィールドに無い単語が候補を受けます。`"nobl prize"` は「nobel prize」、続いて「noble prize」を受けます。

キーワードは `PhraseSuggestRequest` の設定で、[句の要求](../laurus/spelling_correction.md#句の要求)で説明しています。省いたもの、`nil` にしたものは既定値になります。

| キーワード | 既定値 | 説明 |
| :--- | :--- | :--- |
| `size:` | `5` | 返す修正候補の最大数。1〜100 |
| `gram_size:` | フィールドの shingle フィルターの `max_shingle_size`。無ければ `1` | 点を付ける n-gram の最大の長さ。1 以上 |
| `real_word_error_likelihood:` | `0.95` | 元の単語を残したときの channel の点。0 より大きい |
| `confidence:` | `1.0` | 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。0 以上。`0` なら点にかかわらず良いものを返す |
| `max_errors:` | `0.5` | 修正候補が変える単語の最大数。0 より大きい。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1 |
| `separator:` | `" "` | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。空は不可 |
| `token_limit:` | `10` | 単語がこの数以上の文字列には修正候補を返さない。1〜1000 |
| `smoothing:` | stupid backoff、`0.4` | フィールドにまれにしか無い、または無い n-gram に確率を与える方法。キー `stupid_backoff`（`{ discount: 0.4 }`）、`laplace`（`{ alpha: 0.5 }`）、`linear_interpolation`（`{ trigram_lambda: 0.6, bigram_lambda: 0.3, unigram_lambda: 0.1 }`）のどれか 1 つだけを持つ Hash。キーは Symbol でも String でもよい。`discount` と `alpha` は省くと示した値になる。3 つの lambda は必須で、和が 1 でなければならない |
| `pre_tag:`、`post_tag:` | なし | 修正候補の `"highlighted"` で、変えた単語の連なりごとに前後に置くタグ。両方を指定するか、どちらも指定しない |
| `num_sug:` | `5` | 単語ごとの候補の最大数。1 以上 |
| `suggest_mode:` | `"when_not_in_index"` | 単語が候補を受けるとき。`suggest` と同じ。`"when_not_in_index"` では、フィールドにある単語は候補を受けないので、実在する単語の誤りを直すには `"always"` が要る |
| `comparator:` | `"score"` | 有望な候補を残す前の、単語の候補の並べ方。`"score"`、`"noisy_channel"`、`"frequency"` のいずれか |
| `max_edits:`、`min_prefix:`、`max_inspections:`、`accuracy:`、`threshold_frequency:`、`min_query_length:`、`max_query_length:`、`max_query_frequency:`、`string_distance:` | `suggest` と同じ | 候補を出すチェッカーの設定。型も同じ |
| `readings:` | `false` | 各単語に、フィールドで同じ読みの語も候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |

索引済みの Text フィールドでないフィールド、範囲外の設定（負の数と 4294967295 を超える数を含む）、laurus が読まないモード・順序・文字列の距離の名前、`post_tag:` の無い `pre_tag:` とその逆、不正な `smoothing:`（キーを示す）、メソッドが受けないキーワードは `ArgumentError` になります。型の違う値は、キーワードかキー（`smoothing[:laplace][:alpha]`）を示して `TypeError` になります。

```ruby
index.suggest_phrase("title_shingles", "nobl prize", smoothing: { laplace: {}, stupid_backoff: {} })
# ArgumentError: smoothing must have exactly one of :stupid_backoff, :laplace and :linear_interpolation
index.suggest_phrase("title_shingles", "nobl prize", smoothing: { laplace: { beta: 1 } })
# ArgumentError: smoothing[:laplace]: unknown key: :beta
index.suggest_phrase("title_shingles", "nobl prize", size: 0)
# ArgumentError: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

### スペル修正

`search`、`search_batch`、`SearchRequest.new` は `spell_correction:` を受けます（Issue #1960）。検索で見つかる文書が少ないときに、Solr の spell-check コンポーネントの collation と同じく、クエリ文字列のスペルを修正する引数です。各語が候補を得て、候補の組み合わせでよい順に collation を作り、その collation で検索します。[検索の中のスペル修正](../laurus/spelling_correction.md#検索の中のスペル修正)を参照してください。値は、HTTP ゲートウェイの `"spell_correction"` のキーを Symbol か String で任意に持つ Hash です。省いたキー、`nil` にしたキーは既定値になり、`{}` は既定値で修正します。

| キー | 既定値 | 説明 |
| :--- | :--- | :--- |
| `field` | スキーマの最初のデフォルトのフィールド | クエリの中のフィールドの無い語を調べるフィールド。索引済みの Text フィールドでなければならない |
| `suggest_below` | `10` | 検索の件数がこれ未満のとき、各語が候補を得る。`0` では候補を求めない |
| `replace_below` | `0` | 検索の件数がこれ未満で、collation で文書が見つかったとき、レスポンスの結果と件数を、最初に見つかった collation のものにする |
| `max_collations` | `1` | 返す collation の最大数。1 以上。どれも文書を見つけたもの |
| `max_collation_tries` | `1` | collation を探すために、候補の組み合わせを、よい順にいくつ取り出すか。1 以上で、エンジンの上限（既定値は 100）以下。クエリ文字列を変える組み合わせは、それぞれ検索する。組み合わせを増やすには、`num_sug` を 2 以上にする |
| `break_words` | `false` | 語を、そのフィールドのターム 2 つに分ける候補も出すか（"icecream" を "ice cream" に。collation では句にする）。Solr の `WordBreakSolrSpellChecker` と同じ（Issue #1998。[語の分割と結合](../laurus/spelling_correction.md#語の分割と結合)） |
| `combine_words` | `false` | 隣り合う 2 語を、そのフィールドのターム 1 つにつなぐ候補も出すか（"ice cream" を "icecream" に。Issue #1998） |
| `language_model` | なし（Solr の順） | 試す collation を、shingle のフィールドの n-gram の言語モデルで並べる（Issue #2004。[言語モデルの順](../laurus/spelling_correction.md#言語モデルの順)）。Hash は、必須の `field`（n-gram を数える shingle の索引済みの Text フィールド）と、`smoothing`（[`suggest_phrase`](#句の修正候補) と同じ）、`real_word_error_likelihood`（`0.95`）、`max_errors`（1 以上なら数、1 未満ならクエリの単語の数に対する割合。既定ではすべての単語）、`gram_size`（フィールドの shingle フィルターの `max_shingle_size`。無ければ 1）、`separator`（`" "`）、`confidence`（Issue #2019。書いたままのクエリの点にこれを掛けた値を超える collation だけを試す。既定は制限なし、`readings` のときは 1）を、Symbol か String のキーで持つ。省いたキーと `nil` は既定値になる |
| `readings` | `false` | `language_model` があるとき、各単語に、そのフィールドで同じ読みの語も修正候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |
| `num_sug` | `1` | 1 語あたりの候補の最大数。1 以上。`"always"` モードでは、索引にある語は、これらの候補の前に、それ自身を最初の候補にする |
| `suggest_mode`、`max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`comparator`、`string_distance` | `suggest` と同じ | [`suggest`](#スペル修正の候補) の設定。型も同じ |

クエリは DSL 文字列でなければなりません。クエリオブジェクトを渡すと、エンジンが `ArgumentError` を発生させます。候補の例と同じ 4 つの chunk に対しては、次のようになります。

```ruby
response = index.search(
  "body:ownrship body:ruls",
  spell_correction: { replace_below: 1 },
  track_total_hits: true
)
correction = response.spell_correction
correction.collations
# => [{"query" => "body:ownership body:rules", "total_hits" => TotalHits(value=1, relation='eq'), "corrections" => [{"token" => "ownrship", "start_offset" => 5, "end_offset" => 13, "word" => "ownership"}, {"token" => "ruls", "start_offset" => 19, "end_offset" => 23, "word" => "rules"}]}]
correction.replaced             # => true
response.results.map(&:id)      # => ["manual"]
correction.suggestions[1]
# => {"field" => "body", "token" => "ruls", "start_offset" => 19, "end_offset" => 23, "suggestions" => [{"word" => "rules", "score" => 0.75, "freq" => 1}]}
correction                      # => SpellCorrectionResult(suggestions=2, collations=1, replaced=true)
```

クエリに一致する文書は無いので、各語が、クエリ文字列の中のバイトの位置とともに候補を得ます。collation は 1 件の文書を見つけ、`replace_below` が 1 なので、その結果がレスポンスの結果になります。各 collation は String のキーを持つ Hash で、修正したクエリ `"query"`、`track_total_hits:` の求めに従って数えた総ヒット数 `"total_hits"`（総数を求めないときは `nil`）、collation を作った修正 `"corrections"` を持ちます。`response.spell_correction` は [`SpellCorrectionResult`](#spellcorrectionresult) で、検索が修正を求めなかったときは `nil` です。`search_batch` は各クエリ文字列を修正します。ただし要素の `SearchRequest` には、その要素自身の値を使います。

`num_sug` を 2 にすると、「ruls」は「rules」と「rust」を候補に得て、2 つの組み合わせがどちらも文書を見つけます（Issue #1991）。

```ruby
several = index.search(
  "body:ownrship body:ruls",
  spell_correction: { num_sug: 2, max_collation_tries: 4, max_collations: 3 }
)
several.spell_correction.collations.map { |c| c["query"] }
# => ["body:ownership body:rules", "body:ownership body:rust"]
```

`language_model` は、collation を、Solr の順の代わりに、shingle のフィールドの n-gram の言語モデルの点の順に試します（Issue #2004）。[句の修正候補](#句の修正候補)の索引では、「bxll」は、3 つの文書にある「bell」を、1 つの文書にある「ball」より先に受けるので、Solr の順では「bell game」を先に試します。shingle のフィールドは「ball game」を持つので、言語モデルではこちらを先に試します。

```ruby
correction = { num_sug: 2, max_collations: 2, max_collation_tries: 2 }
index.search("bxll game", spell_correction: correction).spell_correction.collations.map { |c| c["query"] }
# => ["bell game", "ball game"]
modeled = index.search("bxll game", spell_correction: correction.merge(language_model: { field: "title_shingles" }))
modeled.spell_correction.collations.map { |c| c["query"] }
# => ["ball game", "bell game"]
```

Hash でない値は `TypeError`、受けないキーは `ArgumentError` になります。型の違う値は `TypeError`、範囲外の Integer は `ArgumentError` になり、メッセージはキーを `spell_correction[:num_sug]` の形で、言語モデルの中では `spell_correction[:language_model][:field]` の形で示します。言語モデルの `field` を省くと `ArgumentError` になります。数の設定（`num_sug` など）は `suggest` と同じように読み、`suggest_below` と `replace_below` は 0 から `u64::MAX` までの Integer を受けます。エンジンの検査に通らない値は `ArgumentError` になります。

```ruby
index.search("body:ownrship", spell_correction: { size: 3 })
# ArgumentError: spell_correction: unknown key: :size
index.search("body:ownrship", spell_correction: { num_sug: 0 })
# ArgumentError: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

### WAL 同期ポリシーと耐久性

先行書き込みログ（WAL: Write-Ahead Log）は、コミット済みデータをクラッシュ
から保護します。デフォルトでは WAL は完全に耐久的で、すべてのレコードは
書き込みが返る前に `fsync` されます。**group commit（グループコミット）**
を有効にすると、`fsync` 呼び出しをまとめることで、耐久性をいくらか引き換えに
書き込みスループットを向上させられます。

#### WalSyncPolicy

`Laurus::WalSyncPolicy` は WAL のフラッシュ方法を記述するイミュータブルな
値オブジェクトです。`Index.new(wal_sync_policy:)` に渡します。

```ruby
# デフォルト: 書き込みは、返る前に永続化される。
Laurus::WalSyncPolicy.per_record

# Group commit: fsync をまとめてコストを償却。
Laurus::WalSyncPolicy.group(
  max_records: nil,      # このレコード数でフラッシュ（デフォルト 1024）
  max_bytes: nil,        # このバイト数でフラッシュ（デフォルト 1 MiB）
  max_interval_ms: nil,  # このミリ秒ごとに定期的にもフラッシュ
)
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `WalSyncPolicy.per_record` | デフォルト。すべてのレコードは書き込みが返る前に `fsync` されます。書き込みごとに完全に耐久的です。 |
| `WalSyncPolicy.group(max_records:, max_bytes:, max_interval_ms:)` | `fsync` をまとめます。引数なしの場合はデフォルト（`max_records: 1024`、`max_bytes: 1 MiB`、タイマーなし）を使用します。WAL は `max_records` **または** `max_bytes` のいずれかが蓄積したとき、および毎回の `commit` 時にフラッシュされます。`max_interval_ms:` を指定すると、定期タイマーでもフラッシュします。`0` はタイマーを動かさず、append ごとに sync します。 |

Group commit は SQLite の `synchronous = NORMAL` に相当します。クラッシュ時に
失われるのは最後の未同期バッチのレコードまでで、インデックスが破損する
ことはありません。レコードは常に `commit` 時に耐久化されるため、成功した
`commit` はポリシーに関わらず耐久バリアとなります。

#### フラッシュの強制

コミットの合間に耐久バリアを強制するには `flush_wal` を呼び出します。
例えば、バッチが安全に永続化されたことを通知する前などです。未同期の
レコードを同期的に `fsync` し、`nil` を返します。デフォルトのレコードごと
ポリシーでは実質的に no-op です。

```ruby
# group commit を有効にし、必要に応じて耐久性を強制する。
policy = Laurus::WalSyncPolicy.group(max_records: 4096, max_bytes: 4 * 1024 * 1024)
index = Laurus::Index.new(path: "./myindex", wal_sync_policy: policy)

index.put_document("doc1", { "title" => "Hello" })
index.flush_wal  # group バッチが満杯でなくてもレコードが永続化される
```

### コミットポリシーと自動コミット

デフォルトでは、すべてのコミットは呼び出し側が駆動します。バッファリング
された書き込みは、明示的に `commit` を呼び出したときにのみ検索可能になり
ます。**自動コミットポリシー（auto-commit policy）** を使うと、その責務を
エンジンに委ねられ、一定数のドキュメントを適用するたび、または定期タイマー
で自動的にコミットされます。

#### CommitPolicy

`Laurus::CommitPolicy` は、エンジンがバッファリングされた書き込みをいつ
ストアへ実体化するかを記述するイミュータブルな値オブジェクトです。
`Index.new(commit_policy:)` に渡します。

```ruby
# デフォルト: manual — すべてのコミットは呼び出し側が駆動。
Laurus::CommitPolicy.manual

# 自動コミット: N ドキュメント適用ごとにコミット。
Laurus::CommitPolicy.every_docs(1000)

# 自動コミット: 少なくとも N ミリ秒ごとにコミット（ネイティブのみ）。
Laurus::CommitPolicy.interval_ms(5000)
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `CommitPolicy.manual` | デフォルト。自動コミットなし。すべての `commit` は呼び出し側が駆動します。 |
| `CommitPolicy.every_docs(n)` | `n` ドキュメント適用ごとに自動コミットします。単発・バッチ両方の取り込みを通してカウントされ、単一バッチ **内** でも `n` ドキュメントごとにコミットされます。 |
| `CommitPolicy.interval_ms(ms)` | バックグラウンドタイマーで少なくとも `ms` ミリ秒ごとに自動コミットします。取り込みがアイドル状態でも、末尾の部分バッチがコミットされます。`every_docs` の時間ベース版です。デフォルト: なし。`0` で自動コミット無効。**ネイティブのみ** — WebAssembly（`wasm32`）ではバックグラウンドスレッドが存在しないため、エンジンはこれを no-op として扱います（値は構築されますが、タイマーによるコミットは発生しません）。 |

`every_docs(0)` は有効で、自動コミットを無効化します（`manual` と等価）。

コミットポリシーは [WalSyncPolicy](#wal-同期ポリシーと耐久性) と直交して
います。`WalSyncPolicy` が WAL の `fsync` 耐久性を制御するのに対し、
`CommitPolicy` はストアがバッファリングされた書き込みをいつ実体化するかを
制御します。両者は独立して設定します。

```ruby
# 1000 ドキュメント適用ごとに自動コミット。
policy = Laurus::CommitPolicy.every_docs(1000)
index = Laurus::Index.new(path: "./myindex", commit_policy: policy)
```

### クエリのキャッシュの上限

検索は、読んだものと計算したものを残し、次の検索で使い回します。`query_cache_limits:` は、
それに使うメモリの上限をバイト数で指定します。どちらの上限も、セグメントがいくつ
あっても、インデックス全体に対するものです（Issue #2105）。

#### QueryCacheLimits

`Laurus::QueryCacheLimits` は 2 つの上限を持つイミュータブルな値オブジェクトです。
`Index.new(query_cache_limits:)` に渡します。

```ruby
Laurus::QueryCacheLimits.new(max_cache_memory: nil, max_filter_cache_memory: nil)
```

| パラメータ | デフォルト | 説明 |
| :--- | :--- | :--- |
| `max_cache_memory:` | `nil` (512 MiB) | 検索した語の posting list と統計が使うメモリの上限。増やす目安は [Posting キャッシュ](../concepts/search/lexical_search.md#posting-キャッシュposting-cache) を参照してください。 |
| `max_filter_cache_memory:` | `nil` (128 MiB) | filter がマッチしたドキュメントが使うメモリの上限。入る filter の数は [フィルタ結果キャッシュ](../concepts/search/lexical_search.md#フィルタ結果キャッシュfilter-result-cache) を参照してください。 |

省略した上限はデフォルトのままです。`0` にするとキャッシュを使いません。検索で
見つかるドキュメントは同じですが、毎回すべてを読み、計算し直します。メモリを先に
確保することはありません。上限はインデックスに保存されないので、開くたびに渡して
ください。

負の数を渡すと `RangeError`、`0.5` のように `Integer` でない値を渡すと `TypeError` が
発生します。どちらの上限も、同じ名前のメソッドで
読めます。

```ruby
# posting list と語の統計に 1 GiB まで使います。
limits = Laurus::QueryCacheLimits.new(max_cache_memory: 1024 * 1024 * 1024)
index = Laurus::Index.new(path: "./myindex", query_cache_limits: limits)

puts limits
# QueryCacheLimits(max_cache_memory=1073741824, max_filter_cache_memory=134217728)
```

---

## Schema

`Index` のフィールドとインデックスタイプを定義します。

```ruby
Laurus::Schema.new
```

### フィールドメソッド

| メソッド | 説明 |
| :--- | :--- |
| `add_text_field(name, stored: true, indexed: true, term_vectors: true, doc_values: true, analyzer: nil, multi_valued: false, position_increment_gap: 100, highlight_offsets: false, readings: false)` | 全文フィールド（転置インデックス、BM25）。`term_vectors:` はタームの位置を保存するかどうかを制御し、フレーズクエリ・スパンクエリが読み取ります。`doc_values:` は値を DocValues（ソート・ファセット・集計が読み取る列指向ストア）にもコピーするかどうかを制御します（Issue #1047）。`stored: true` の場合のみ有効です。`multi_valued: true` で String の Array を受け付けます（Issue #1175）: term クエリはいずれかの要素がタームを含めばマッチし、フレーズクエリは slop が `position_increment_gap:`（デフォルト 100。`0` にすると要素を連結したものとして付番）に達しない限り 2 つの要素をまたぎません。値は String の Array として読み戻されます。`analyzer:` にはパラメータ不要の組込名（`"standard"` / `"english"` / `"keyword"` / `"simple"` / `"noop"`、または `add_analyzer` で登録したカスタム名）を指定します。Lindera 辞書パスが必要な Japanese プリセットは、`lindera` tokenizer を含むカスタム analyzer として登録し、名前で参照してください。`highlight_offsets: true` を渡すと、フィールドのトークンをハイライトのために保存し（Issue #1879）、検索は hit ごとに本文を解析し直さずにハイライトします。効くのは、indexed かつ stored のフィールドだけです。`readings: true` を渡すと、フィールドの語がどう読まれたかを記録し（Issue #2019）、綴りの訂正が、打った語と同じ読みの語を候補にできるようにします。アナライザが読みを出す必要があり（`reading` を設定した `lindera` tokenizer）、効くのは indexed のフィールドだけです。 |
| `add_integer_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | 64 ビット整数フィールド。`multi_valued: true` で整数配列を受け付け（範囲クエリは "any match"）。`doc_values:` は上記を参照。 |
| `add_float_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | 64 ビット浮動小数点フィールド。`multi_valued: true` で浮動小数点配列を受け付け（範囲クエリは "any match"）。`doc_values:` は上記を参照。 |
| `add_boolean_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | ブールフィールド。`multi_valued: true` で `true` / `false` の Array を受け付け（`flags:true` のような term クエリはいずれかの要素が値と等しければマッチ。値は `true` / `false` の Array として読み戻されます）。`doc_values:` は上記を参照。 |
| `add_bytes_field(name, stored: true, multi_valued: false)` | 生バイトフィールド。`doc_values:` オプションはありません —— `Bytes` の値は設定にかかわらず DocValues に一切書き込まれないためです。`multi_valued: true` を渡すと base64 String の Array を受け付け（Issue #1176）、単一の base64 String と同じ方法で要素ごとにデコードされます。`Bytes` はそもそもインデックスされないため、他の `multi_valued:` オプションと異なりクエリ一致の意味論はなく、保存時の形と取り込み時の許容個数を変えるだけです。値はスカラーフィールドと同様、（バイナリ）String の Array として読み戻されます。 |
| `add_geo_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | 地理座標フィールド（緯度/経度）。`multi_valued: true` で `{ "lat" => .., "lon" => .. }` Hash の Array を受け付け（距離 / バウンディングボックスクエリはいずれかのポイントが条件を満たせばマッチ）。`doc_values:` は上記を参照。 |
| `add_geo3d_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | 3D ECEF カルテシアン座標フィールド（x, y, z はメートル）。`multi_valued: true` で `{ "x" => .., "y" => .., "z" => .. }` Hash の Array を受け付け（距離 / バウンディングボックス / nearest クエリはいずれかのポイントが条件を満たせばマッチ）。詳細は [Geo3d の概念](../concepts/geo3d.md)。`doc_values:` は上記を参照。 |
| `add_datetime_field(name, stored: true, indexed: true, multi_valued: false, doc_values: true)` | UTC 日時フィールド。`multi_valued: true` で `Time` / `DateTime` / RFC 3339 `String` の Array を受け付け（範囲クエリはいずれかの時刻が条件を満たせばマッチ。値は UTC の RFC 3339 String の Array として読み戻されます）。`doc_values:` は上記を参照。 |
| `add_hnsw_field(name, dimension, distance: "cosine", m: 16, ef_construction: 200, quantizer: nil, subvector_count: nil, rerank_storage: nil, embedder: nil, pq_codebook_path: nil, base_weight: 1.0)` | HNSW 近似最近傍ベクトルフィールド。`base_weight` は他の vector フィールドと同時に検索されたときの相対的なスコアリング優先度（Issue #1084）。[ウェイト](../concepts/search/vector_search.md#ウェイト)を参照。 |
| `add_flat_field(name, dimension, distance: "cosine", embedder: nil, quantizer: nil, base_weight: 1.0)` | Flat（総当たり）ベクトルフィールド。 |
| `add_ivf_field(name, dimension, distance: "cosine", n_clusters: 100, n_probe: 1, embedder: nil, quantizer: nil, base_weight: 1.0)` | IVF 近似最近傍ベクトルフィールド。 |
| `add_multi_vector_field(name, dimension, distance: "cosine", storage: "f32", embedder: nil, pool_factor: 1)` | 文書ごとに可変個のトークンベクトル（ColBERT のトークンごとの埋め込みなど）を保持する MultiVector フィールド（Issue #1351）。値は数値の Array の Array で、トークンごとに要素数 `dimension` の Array を 1 つ持ちます。ANN 索引は持たず、[late interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore)だけが読み取ります（[LateInteractionRescore](#lateinteractionrescore) を参照）。トークンベクトルは保存されないため、`get_documents` や検索結果にこのフィールドは含まれません。`distance:` は `"cosine"` か `"dot_product"`、`dimension` は 0 より大きい値でなければならず、どちらもフィールド追加時に検査されます（`ArgumentError`）。`storage:` はトークンベクトルのディスク上の要素種別を指定します — `"f32"`（デフォルト、正確）、`"f16"`（2倍小さい）、`"int8"`（約4倍小さいが非可逆圧縮）、`"binary"`（32倍小さい、要素あたり 1 bit。`"cosine"` が必要）のいずれかで、こちらもフィールド追加時に検査されます（`ArgumentError`）。`pool_factor:` は、インデックス時に似たトークンベクトルを平均して、各文書のトークンベクトルを約 `1 / pool_factor` に減らします（デフォルトの `1` はすべて保存、`0` は `ArgumentError`）。[Token pooling](../concepts/indexing/vector_indexing.md#token-pooling) を参照。`embedder:` にはトークン単位のエンベダー（`"candle_colbert"` のもの。[エンベダータイプ](#エンベダータイプ)を参照）の名前を指定し、テキストの値と再採点のクエリテキストを埋め込みます。[MultiVector フィールド](../concepts/schema_and_fields.md#multivector-フィールド)を参照。 |

**ベクトル量子化とリランクストレージ**（HNSW フィールド。`quantizer` は Flat・IVF フィールドでも指定可）:

- `quantizer` — `"scalar_8bit"`（デフォルト、4 倍圧縮）、`"float16"`（IEEE 754 半精度、2 倍圧縮、学習不要。Issue #623）、または高圧縮率の `"product_quantization"`。Product quantization では `subvector_count`（`dimension` を割り切れる値）が必須です。`add_flat_field` と `add_ivf_field` が受け付けるのは `"scalar_8bit"` と `"float16"` です。`"product_quantization"` は HNSW 専用で、これらのメソッドでは `ArgumentError` を送出します。
- `rerank_storage` — `"f32"` を指定すると完全精度の `*.hnsw.f32` サイドカーを書き出し、厳密な Stage-2 リランクを有効化します。省略すると int8 のみのセグメントを維持します。
- `pq_codebook_path` — 共有 PQ codebook のストレージ相対ファイル名（Issue #631）。`laurus train pq-codebook` CLI コマンドで一度だけ学習します。`quantizer: "product_quantization"` との組み合わせでのみ意味を持ち、以後の commit は segment ごとの k-means 再学習の代わりに学習済み codebook で encode します。省略すると segment ごとの学習を維持します。

上記のどの `add_*_field` メソッドも、`name` が `_`（`_id` を除く）で始まる場合と、`:` を含む場合は `ArgumentError` を発生させ、何も追加しない。`from_toml` / `from_toml_file` で読み込むスキーマはそのようなフィールドを引き続き受け付けるため、永続化済みのスキーマはそのまま読み込める。ただし、そのスキーマから新しい `Index` を作成すると `ArgumentError` になる。`:` を含むフィールド名をスキーマかセグメントに持つ既存のインデックスを開くときも、`ArgumentError` になる。詳細は[フィールド命名規則](../laurus-cli/schema_format.md#フィールド命名規則)を参照。

スキーマのフォーマットが宣言していないキーは、黙ってデフォルト値のままにされるのではなく、キーを名指しする `ArgumentError` になる（Issue #1700）。`add_analyzer` のコンポーネント（`{ type: "lowercase", words: ["the"] }` のように、引数を取らないコンポーネントも同じ）、`add_embedder` の `config`、`from_toml` / `from_toml_file` の TOML が対象で、エラーは ``invalid tokenizer: unknown field `gap` ...`` のようになる。どの `add_*_field` メソッドも、取らないキーワード（`add_hnsw_field("v", 4, dimesion: 8)` など）には `ArgumentError`（`unknown keyword: :dimesion`）を発生させる。

### その他のメソッド

| メソッド | 説明 |
| :--- | :--- |
| `add_embedder(name, config)` | 名前付きエンベダー定義を登録します。`config` は `"type"` キーを持つ Hash で、キーは String / Symbol どちらでも構いません（下記参照）。type が無い・未知である、または必須キーが無い場合は `ArgumentError`（`invalid embedder config: ...`）になります。 |
| `add_analyzer(name, tokenizer, char_filters: nil, token_filters: nil)` | カスタムアナライザ定義を登録します。`tokenizer` は必須、`char_filters:`/`token_filters:` は省略可能な Hash の配列です。各 Hash はスキーマ TOML/JSON 形式と同じ `{type: "..."}` 形式で、キーは String / Symbol どちらでも構いません（下記参照）。組み込みアナライザ用に予約された名前（`standard`、`keyword`、`english`、`simple`、`noop`）は `ArgumentError` になり、その名前を定義したスキーマ（`from_toml` で読み込んだものなど）から新しい `Index` を作る場合も同じです。正規表現の妥当性など意味的な検証は、このメソッド呼び出し時点ではなく `Index` 構築時に行われます。 |
| `analyzer_names -> Array<String>` | `add_analyzer` で登録された、または TOML から読み込まれたカスタムアナライザの名前一覧を返します。 |
| `Laurus::Schema.from_toml(toml_str) -> Schema` *(クラスメソッド)* | `laurus-cli create index --schema` と同じ形式の TOML 文字列からスキーマを読み込みます。 |
| `Laurus::Schema.from_toml_file(path) -> Schema` *(クラスメソッド)* | TOML ファイルからスキーマを読み込みます。 |
| `to_toml -> String` | このスキーマを `laurus-cli` と同じ形式の TOML 文字列にシリアライズします。 |
| `to_toml_file(path)` | このスキーマを TOML ファイルに書き込みます。 |
| `set_default_fields(fields)` | クエリでフィールドが指定されていない場合に使用するデフォルトフィールドを設定します。`fields` は文字列の配列です。 |
| `set_dynamic_field_policy(policy)` | 未宣言フィールドの扱いを設定します。`policy` は `"strict"` / `"dynamic"`（デフォルト）/ `"ignore"`。詳細は下記を参照。 |
| `dynamic_field_policy -> String` | 現在のポリシーを小文字の文字列で返します。 |
| `field_names -> Array<String>` | このスキーマに定義されたフィールド名のリストを返します。 |

#### Dynamic field policy（動的フィールドポリシー）

ドキュメントに含まれるがスキーマに宣言されていないフィールドの扱いを制御します:

- `"strict"` — ドキュメントを拒否
- `"dynamic"`（デフォルト）— 各未宣言フィールドの型を推論してスキーマに追加。**警告**: integer フィールドに入ってきた float 値は静かに切り捨てられます（`3.14` → `3`）。厳密さが必要なら `"strict"` を使用してください
- `"ignore"` — 未宣言フィールドを静かに破棄

詳細な挙動マトリクスは [スキーマとフィールド](../concepts/schema_and_fields.md#動的スキーマ) を参照してください。

### エンベダータイプ

各型の説明を含む正規のリファレンスは [スキーマフォーマットリファレンス → エンベダー](../laurus-cli/schema_format.md#エンベダー) を参照してください。

| `"type"` | 必須キー | Feature Flag |
| :--- | :--- | :--- |
| `"precomputed"` | -- | （常に利用可能） |
| `"candle_bert"` | `"model"` | `embeddings-candle` |
| `"candle_clip"` | `"model"` | `embeddings-multimodal` |
| `"openai"` | `"model"` | `embeddings-openai` |
| `"candle_colbert"` | `"model"` | `embeddings-candle` |

`"candle_colbert"` は、省略可能なキー `"revision"`、`"query_maxlen"`、`"doc_maxlen"` も受け付けます。トークンベクトルを生成するため、使えるのは MultiVector フィールド（`add_multi_vector_field`）だけです。キーは String / Symbol どちらでも構いません。

```ruby
schema = Laurus::Schema.new
schema.add_embedder(
  "colbert",
  { type: "candle_colbert", model: "colbert-ir/colbertv2.0", query_maxlen: 32 },
)
schema.add_multi_vector_field("body_colbert", 128, embedder: "colbert")
```

### アナライザコンポーネント

`add_analyzer(name, tokenizer, char_filters: nil, token_filters: nil)` と
`[analyzers.<name>]` TOML セクションで使用します。`tokenizer` は単一の Hash、
`char_filters:`/`token_filters:` は Hash の配列で、配列の順序どおりに適用されます。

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

**文字フィルタ**（`char_filters`、トークン化前の生テキストに適用）:

| `type` | 必須キー | 省略可能キー |
| :--- | :--- | :--- |
| `"unicode_normalization"` | `form`（`"nfc"`/`"nfd"`/`"nfkc"`/`"nfkd"`） | -- |
| `"pattern_replace"` | `pattern`、`replacement` | -- |
| `"mapping"` | `mapping`（置換用の Hash） | -- |
| `"japanese_iteration_mark"` | -- | `kanji`（デフォルト `true`）、`kana`（デフォルト `true`） |

**トークンフィルタ**（`token_filters`、トークン化後のトークン列に適用）:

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

```ruby
schema = Laurus::Schema.new
schema.add_analyzer(
  "ja_ipadic",
  { type: "lindera", mode: "normal", dict: "/var/lib/lindera/ipadic" },
  char_filters: [
    { type: "unicode_normalization", form: "nfkc" },
    { type: "japanese_iteration_mark" },
  ],
  token_filters: [{ type: "lowercase" }],
)
schema.add_text_field("title", analyzer: "ja_ipadic")
```

### 距離メトリクス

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

```ruby
Laurus::TermQuery.new(field, term)
```

指定フィールドに完全一致する語句を含むドキュメントを検索します。

### PhraseQuery

```ruby
Laurus::PhraseQuery.new(field, terms)
```

指定した語句が順序どおりに含まれるドキュメントを検索します。`terms` は文字列の配列です。

### FuzzyQuery

```ruby
Laurus::FuzzyQuery.new(field, term, max_edits: 2)
```

編集距離が `max_edits` 以内の近似一致を検索します。

### WildcardQuery

```ruby
Laurus::WildcardQuery.new(field, pattern)
```

ワイルドカードパターン検索。`*` は任意の文字列、`?` は任意の1文字に、改行も含めて一致します。バックスラッシュは次の1文字をそのままの文字にするので、`'te\*'` は `te*` に一致します。

### NumericRangeQuery

```ruby
Laurus::NumericRangeQuery.new(field, min: nil, max: nil)
```

`[min, max]` の範囲内の数値を検索します。開いた境界には `nil` を指定します。型（整数または浮動小数点）は `min`/`max` の Ruby 型から推論されます。境界は数として比べるので、`max: Float::INFINITY` は `max: nil` と同じ文書に一致します。`Float::NAN` の境界はどの値にも一致しないので、検索が `ArgumentError` を送出します。

### DateTimeRangeQuery

```ruby
Laurus::DateTimeRangeQuery.new(field, min: nil, max: nil)
```

`[min, max]` の範囲内（両端を含む）の `DateTime` 値を検索します。開いた境界には `nil` を指定する（またはキーワードを省略する）と開放されます。境界は Query DSL が受け付ける任意の形式の `String` リテラル（RFC 3339 の `"2024-01-01T09:00:00+09:00"`（UTC に正規化）、オフセットなしの `"YYYY-MM-DDTHH:MM:SS[.fff]"`（UTC）、`"YYYY-MM-DD"`（その日の 0 時 UTC））、または `iso8601` に応答する任意のオブジェクト（`Time`、`DateTime`）です。不正な境界は構築時に `ArgumentError` を発生させます。クエリオブジェクトを受け付ける場所（`Index#search`、`BooleanQuery`、`SearchRequest`）ならどこでも使用できます。

### GeoDistanceQuery

```ruby
Laurus::GeoDistanceQuery.within_radius(field, lat, lon, distance_m)
```

地理的距離検索（半径指定）。指定した地点から `distance_m` メートル以内の
`(lat, lon)` 座標を持つドキュメントを返します。

### GeoBoundingBoxQuery

```ruby
Laurus::GeoBoundingBoxQuery.within_bounding_box(
  field, min_lat, min_lon, max_lat, max_lon,
)
```

地理的範囲（バウンディングボックス）検索。軸並行 `[min_lat, max_lat] ×
[min_lon, max_lon]` 内の `(lat, lon)` 座標を持つドキュメントを返します。

`min_lon > max_lon` のときは、ボックスが日付変更線（±180°）をまたぎます。`min_lon` から東へ、
±180° を通って `max_lon` までの範囲です（GeoJSON、RFC 7946 と同じ規約）。端がちょうど
±180° のときは、もう一方の符号で保存された点にもマッチします。

### GeoNearestQuery

```ruby
Laurus::GeoNearestQuery.k_nearest(
  field, lat, lon, k,
  max_radius_m: nil,
)
```

`Geo` フィールドへの k 最近傍検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_nearest` と同じです（Issue #2142）。`(lat, lon)` に最も近い `k` 件を返します。
Boolean クエリでほかの句と並べると、それらの句に合うドキュメントの中から選びます
（[どの句が効くか](../concepts/search/lexical_search.md#geonearestquery)）。
`max_radius_m:` メートルより遠いドキュメントは返しません。`d` メートル離れた
ドキュメントの点数は `1 / (1 + d / 1000)` です。

緯度か経度が範囲外のときは、クエリを作る時点で `ArgumentError` を送出します。

```ruby
# 東京駅に近いカフェ 10 件。5 km より遠いものは含まない
q = Laurus::BooleanQuery.new
q.must(Laurus::TermQuery.new("category", "cafe"))
q.must(Laurus::GeoNearestQuery.k_nearest("location", 35.6812, 139.7671, 10, max_radius_m: 5_000.0))
results = index.search(q, limit: 10).results
```

### GeoPolygonQuery

```ruby
Laurus::GeoPolygonQuery.within_polygon(field, exterior, holes: nil)
```

`Geo` フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_polygon` と同じです。外周の中にあり、どの穴の中にもない点を持つドキュメントを
返します。外周の上の点はマッチし、穴の辺の上の点はマッチしません。どの一致も点数は
1.0 です。

頂点は、ドキュメントの点と同じく、文字列の鍵 `"lat"` と `"lon"` を持つ Hash です。
`holes:` は環の Array です。環は、最後の頂点が最初の頂点と違えば閉じられます。辺は
2 つの頂点の間の近いほう（経度の差が 180° 以下のほう）を通るので、多角形は日付変更線を
またげます。

環の異なる頂点が 3 つ未満、緯度か経度が範囲外、経度の差がちょうど 180° の辺がある、
環が極を囲む、頂点に `"lat"` か `"lon"` がない、のどれかのときは、クエリを作る時点で
`ArgumentError` を送出します。頂点が Hash でないときと、座標が数でないときは
`TypeError` です。

```ruby
q = Laurus::GeoPolygonQuery.within_polygon(
  "location",
  [
    { "lat" => 35.0, "lon" => 139.0 }, { "lat" => 35.0, "lon" => 140.0 },
    { "lat" => 36.0, "lon" => 140.0 }, { "lat" => 36.0, "lon" => 139.0 },
  ],
  holes: [[
    { "lat" => 35.4, "lon" => 139.4 }, { "lat" => 35.4, "lon" => 139.6 },
    { "lat" => 35.6, "lon" => 139.6 }, { "lat" => 35.6, "lon" => 139.4 },
  ]],
)
results = index.search(q, limit: 10).results
```

### GeoPolylineQuery

```ruby
Laurus::GeoPolylineQuery.within_distance(field, vertices, distance_m)
```

`Geo` フィールドへの、折れ線からの距離の検索で、[クエリ DSL](../concepts/query_dsl.md)
の `geo_polyline` と同じです。折れ線から `distance_m` メートル以内の点を持つドキュ
メントを返します。距離は `GeoDistanceQuery` と同じく地表の距離（半径 6,371,000 m）
です。各辺は 2 つの頂点の間の短いほうの大円の弧で、頂点が 1 つなら点です。点数は、
最も近い点の距離を `d` として `1 - d / distance_m` です。

頂点の書き方は `GeoPolygonQuery` と同じです。頂点がない、緯度か経度が範囲外、対蹠点
（とそこから約 640 m 以内の点）を結ぶ辺がある、頂点に `"lat"` か `"lon"` がない、の
どれかのときは、クエリを作る時点で `ArgumentError` を送出します（対蹠点を結ぶ辺には、
間に頂点を置いてください）。頂点が Hash でないときと、座標が数でないときは
`TypeError` です。

### Geo3dDistanceQuery

```ruby
Laurus::Geo3dDistanceQuery.within_sphere(field, x, y, z, distance_m)
```

3D ECEF 座標フィールドへの球距離検索。中心 `(x, y, z)` から `distance_m` メートル以内
の座標を持つドキュメントを返します。ECEF の理論については
[Geo3d の概念](../concepts/geo3d.md) を参照。

### Geo3dBoundingBoxQuery

```ruby
Laurus::Geo3dBoundingBoxQuery.within_box(
  field,
  min_x, min_y, min_z,
  max_x, max_y, max_z,
)
```

軸並行 3D 範囲（AABB）検索。

### Geo3dNearestQuery

```ruby
Laurus::Geo3dNearestQuery.k_nearest(
  field, x, y, z, k,
  max_radius_m: nil,
)
```

3D ECEF 座標フィールドへの k 最近傍検索。`(x, y, z)` に最も近い `k` 件を返します。
Boolean クエリでほかの句と並べると、それらの句に合うドキュメントの中から選びます
（[どの句が効くか](../concepts/search/lexical_search.md#geonearestquery)）。
`max_radius_m:` メートルより遠いドキュメントは返しません。

### Geo3dPolylineQuery

```ruby
Laurus::Geo3dPolylineQuery.within_distance(field, vertices, distance_m)
```

3D ECEF 座標フィールドへの、折れ線からの距離の検索で、
[クエリ DSL](../concepts/query_dsl.md) の `geo3d_polyline` と同じです。折れ線から
`distance_m` メートル以内の点を持つドキュメントを返します。各辺は 2 つの頂点を結ぶ
線分で、地表の下を通る弦です（[Geo3d の概念](../concepts/geo3d.md) を参照）。頂点が
1 つなら点です。点数は、最も近い点の距離を `d` として `1 - d / distance_m` です。

頂点は、ドキュメントの点と同じく、文字列の鍵 `"x"`・`"y"`・`"z"`（メートル）を持つ
Hash です。頂点がない、座標が有限でない、頂点に `"x"`・`"y"`・`"z"` のどれかがない、の
どれかのときは、クエリを作る時点で `ArgumentError` を送出します。頂点が Hash でない
ときと、座標が数でないときは `TypeError` です。

### Geo3dPolygonQuery

```ruby
Laurus::Geo3dPolygonQuery.within_polygon(field, exterior, holes: nil)
```

3D ECEF 座標フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo3d_polygon` と同じです。地球の中心から見た点の方向が、外周の中にあり、どの穴の
中にもないドキュメントを、高さによらず返します。外周の上の点はマッチし、穴の辺の上の
点はマッチしません。各辺は中心と 2 つの頂点を通る平面なので、多角形は日付変更線を
またげ、極を囲めます（[Geo3d の概念](../concepts/geo3d.md) を参照）。どの一致も点数は
1.0 です。

頂点は、ドキュメントの点と同じく、文字列の鍵 `"x"`・`"y"`・`"z"`（メートル）を持つ
Hash です。`holes:` は環の Array で、`nil` は穴なしです。環は、最後の頂点が最初の
頂点と違えば閉じられます。多角形は半球に収まる必要があります。座標が有限でない、頂点が
中心にある、環の頂点の中心から見た異なる方向が 3 つ未満、多角形が半球に収まらない、
頂点に `"x"`・`"y"`・`"z"` のどれかがない、のどれかのときは、クエリを作る時点で
`ArgumentError` を送出します。頂点が Hash でないときと、座標が数でないときは
`TypeError` です。

### BooleanQuery

```ruby
bq = Laurus::BooleanQuery.new
bq.must(query)
bq.should(query)
bq.must_not(query)
```

複合ブールクエリ。`must` 節はすべて一致する必要があり、`must_not` 節は一致してはなりません。`should` 節はスコアリングに寄与し、`must` 節が無い場合は少なくとも1つが一致する必要があります。

### SpanQuery

```ruby
# 単一語句
Laurus::SpanQuery.term(field, term)

# Near: slop 位置以内の語句
Laurus::SpanQuery.near(field, terms, slop: 0, ordered: true)

# ネストされた SpanQuery 句を使った Near
Laurus::SpanQuery.near_spans(field, clauses, slop: 0, ordered: true)

# Containing: big スパンが little スパンを含む
Laurus::SpanQuery.containing(field, big, little)

# Within: 最大距離での include スパンと exclude スパン
Laurus::SpanQuery.within(field, include_span, exclude_span, distance)
```

位置・近接スパンクエリ。`near` は語句文字列の配列を受け取り、`near_spans` はネスト式のために `SpanQuery` オブジェクトの配列を受け取ります。

### VectorQuery

```ruby
Laurus::VectorQuery.new(field, vector)
```

事前計算済みエンベディングベクトルを使った近似最近傍検索を行います。`vector` は Float の配列で、成分はすべて有限で、32 ビットの浮動小数点数に収まる値でなければならず、それ以外では検索が `ArgumentError` を送出します（Issue #1573）。長さはフィールドの次元と同じでなければならず、違えば、インデックスの中身によらず検索が `ArgumentError` を送出します（Issue #1575）。

### VectorTextQuery

```ruby
Laurus::VectorTextQuery.new(field, text)
```

クエリ時に `text` をエンベディングに変換してベクトル検索を行います。インデックスにエンベダーの設定が必要です。

---

## SearchRequest

高度な制御が必要な場合の完全なリクエストクラスです。

```ruby
Laurus::SearchRequest.new(
  query: nil,
  lexical_query: nil,
  vector_query: nil,
  filter_query: nil,
  fusion: nil,
  limit: 10,
  offset: 0,
  highlight: nil,
  rescore: nil,
  group_by: nil,
  track_total_hits: nil,
  spell_correction: nil,
  sort_by: nil,
  distance: nil,
)
```

| パラメータ | 説明 |
| :--- | :--- |
| `query:` | DSL 文字列または単一クエリオブジェクト。DSL 文字列は `vector_query:` と組み合わせられます。両方で検索し、`vector_query:` は DSL のベクトル部分に加わります（融合は `fusion:`、デフォルトは `RRF(k: 60)`）。それ以外で `lexical_query:` / `vector_query:` と組み合わせると `ArgumentError` になります（Issue #1372）。Lexical の句は DSL に書くか、クエリオブジェクトを `lexical_query:` / `vector_query:` として渡してください。クエリオブジェクトは `lexical_query:` と同じく検証されます。 |
| `lexical_query:` | 明示的なハイブリッド検索の Lexical コンポーネント。読めるのはスキーマの lexical フィールドと `_id` だけで、それ以外のフィールド（typo やベクトルフィールドなど）は `ArgumentError` を送出します（Issue #1635）。 |
| `vector_query:` | 明示的なハイブリッド検索の Vector コンポーネント。 |
| `filter_query:` | スコアリング後に適用する Lexical フィルター。読めるのはスキーマの lexical フィールドと `_id` だけで、それ以外のフィールド（typo やベクトルフィールドなど）は `ArgumentError` を送出します（Issue #1635）。 |
| `fusion:` | フュージョンアルゴリズム（`RRF` または `WeightedSum`）。両コンポーネント指定時のデフォルトは `RRF(k: 60)`。それ以外を渡すと `TypeError`（`fusion must be a Laurus::RRF or a Laurus::WeightedSum`）が発生します（Issue #1555）。 |
| `limit:` | 最大結果件数（デフォルト 10）。 |
| `offset:` | ページネーションオフセット（デフォルト 0）。 |
| `highlight:` | `Index#search` の `highlight:` と同じ配列または Hash の形式（Issue #1134）。[ハイライト](#ハイライト)を参照。 |
| `rescore:` | リクエスト（lexical・vector・ハイブリッドのいずれも可）の上位の結果を並べ替える `LateInteractionRescore`（Issue #1351）。それ以外の値は `TypeError` になります。[LateInteractionRescore](#lateinteractionrescore) を参照。 |
| `group_by:` | リクエストの結果をグループ化する `GroupBy`（Issue #1297）。それ以外の値は `TypeError` になります。[GroupBy](#groupby) を参照。 |
| `track_total_hits:` | レスポンスの `total_hits` のために数える一致の数（Issue #1472）。`Index#search` と同じように読みます（[総ヒット数](#総ヒット数)を参照）。ほかの値は、リクエストを作るときに `TypeError` か `ArgumentError` になります。 |
| `spell_correction:` | DSL 文字列の `query:` のスペルを修正します（Issue #1960）。`Index#search` と同じように読みます（[スペル修正](#スペル修正)を参照）。読めない Hash は、リクエストを作るときに例外を発生させます。 |
| `sort_by:` | リクエストの結果を並べる `SortBy`（Issue #2143）。それ以外の値は `TypeError` になります。[SortBy](#sortby) を参照。 |
| `distance:` | 各結果のある点からの距離を返す `DistanceFrom`（Issue #2143）。それ以外の値は `TypeError` になります。[DistanceFrom](#distancefrom) を参照。 |

---

## LateInteractionRescore

検索結果の上位を late interaction（ColBERT の MaxSim）で再採点します（Issue #1351）。`Index#search` または `SearchRequest.new` の `rescore:` に渡します。

```ruby
Laurus::LateInteractionRescore.new(field, query, window_size: nil)
```

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `String` | -- | MultiVector フィールド（`add_multi_vector_field`）。 |
| `query` | `String \| Array<Array<Numeric>>` | -- | クエリテキスト（フィールドのトークン単位のエンベダー、つまり `"candle_colbert"` のものが埋め込みます）、またはクエリのトークンベクトル（文書のトークンベクトルと同じモデルで計算したもの）。要素には `Integer` も使えます。 |
| `window_size:` | `Integer \| nil` | `nil`（100） | 再採点する 1 段目の上位結果の件数。最大 10,000。`nil` のときは既定値の 100 になります。 |

| メソッド | 説明 |
| :--- | :--- |
| `window_size -> Integer` | 再採点する上位結果の件数を返します。 |
| `inspect -> String` | `LateInteractionRescore(field="tokens", window_size=100)` のような要約を返します。 |

1 段目の上位 `window_size` 件の結果を、フィールドに対する MaxSim で並べ替えます。再採点された結果の `score` はその MaxSim です。ウィンドウ外の結果は 1 段目の順序とスコアのまま、再採点された結果の後に続きます。順序の規則と類似度の詳細は [ベクトル検索 → late interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore) を参照してください。

**エラー**: `query` が String でも数値の Array の Array でもない場合、コンストラクタが `TypeError` を発生させます。それ以外の値は検索時にエンジンが検査し、フィールドが存在しない・MultiVector フィールドでない、テキストクエリが空・フィールドにトークン単位のエンベダーが無い、クエリがフィールドの次元のトークンベクトルを 1〜1,024 個持たない、`window_size` が 1〜10,000 の範囲外、のいずれかの場合に、メッセージに `rescore: ...` を含む `ArgumentError` を発生させます。

```ruby
schema = Laurus::Schema.new
schema.add_text_field("title")
schema.add_multi_vector_field("tokens", 2, distance: "dot_product")

index = Laurus::Index.new(schema: schema)
index.put_document("a", { "title" => "rust", "tokens" => [[0.1, 0.0]] })
index.put_document("b", { "title" => "rust language", "tokens" => [[0.9, 0.2]] })
index.commit

rescore = Laurus::LateInteractionRescore.new("tokens", [[1.0, 0.0], [0.0, 1.0]], window_size: 50)
results = index.search("title:rust", rescore: rescore).results
results.map(&:id) # => ["b", "a"] -- "b" の MaxSim は 1.1、"a" は 0.1

# フィールドに "candle_colbert" のエンベダーがあれば、クエリをテキストで渡せる。
rescore = Laurus::LateInteractionRescore.new("body_colbert", "how do lifetimes work")
```

---

## GroupBy

検索結果をフィールドの値でグループ化し（Issue #1297）、1 つの文書の chunk がページを埋めないようにします。`Index#search`、`Index#search_batch`、`SearchRequest.new` の `group_by:` に渡します。

```ruby
Laurus::GroupBy.new(field, group_size: 1)
```

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `String` | -- | `_id`（`add_document` で登録した chunk は元の文書の `_id` を共有します）、または単一値で、stored で、`doc_values` が有効（いずれも既定値）なテキスト・整数・浮動小数点数・真偽値・日時のフィールド。 |
| `group_size:` | `Integer` | `1` | 各グループに残す hit の数。返す結果自身を含み、`1..=100`。 |

| メソッド | 説明 |
| :--- | :--- |
| `field -> String` | グループ化に使うフィールドを返します。 |
| `group_size -> Integer` | 各グループに残す hit の数を返します。 |
| `inspect -> String` | `GroupBy(field="_id", group_size=2)` のような要約を返します。 |

このとき、返る各 `SearchResult` はグループの最上位の hit です。`group_key` はグループが共有する値で、`inner_hits` にはグループの残りの hit が順位順に最大 `group_size - 1` 件入ります。`limit:` と `offset:` はグループの数を数えます。グループ化は、融合と再採点の後の最終的な順位に対して行い、lexical・vector・ハイブリッドのどの検索でも同じように動きます。並び順、候補の数、グループの hit が `group_size` 件に満たないことがある理由は、[検索結果のグループ化](../concepts/search/result_grouping.md) を参照してください。

**エラー**: `group_size:` が負の場合、コンストラクタが `RangeError` を発生させます。それ以外の値は検索時に、検索を始める前にエンジンが検査し、フィールドが存在しない・対象外の型・複数値・stored でない・`doc_values` がない、`group_size` が 1〜100 の範囲外、`offset + limit` が 10,000 を超える、のいずれかの場合に、メッセージに `group_by: ...` を含む `ArgumentError` を発生させます。

```ruby
schema = Laurus::Schema.new
schema.add_text_field("body")

index = Laurus::Index.new(schema: schema)
index.add_document("manual", { "body" => "Lifetimes tie a reference to its owner." })
index.add_document("manual", { "body" => "Elided lifetimes follow three rules." })
index.add_document("faq", { "body" => "Why do lifetimes appear in signatures?" })
index.commit

results = index.search("body:lifetimes", group_by: Laurus::GroupBy.new("_id", group_size: 2)).results
results.map { |r| [r.group_key, r.inner_hits.map { |hit| hit.document["body"] }] }
# => [["faq", []], ["manual", ["Elided lifetimes follow three rules."]]]
```

---

## SortBy

検索結果を、スコアの代わりに、フィールドの値か、フィールドの点と基準点との距離の順に並べます（Issue #2143）。`Index#search`、`Index#search_batch`、`SearchRequest.new` に `sort_by:` で渡します。

```ruby
Laurus::SortBy.new(field, order: "asc", center: nil)
```

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `String` | -- | `center:` を渡さない場合は、`_id` か、点でもベクトルでもない stored のフィールド。渡す場合は、stored の Geo か Geo3d のフィールド。 |
| `order:` | `String` | `"asc"` | `"asc"`（`center:` を渡した場合は近い順）か `"desc"`。大文字と小文字は区別しません。 |
| `center:` | `Hash` | `nil` | 距離を測る基準点。文書に書く形と同じ String のキーで、Geo フィールドには `"lat"` と `"lon"`、Geo3d フィールドには `"x"`、`"y"`、`"z"`。 |

| メソッド | 説明 |
| :--- | :--- |
| `field -> String` | 並べるフィールドを返します。 |
| `order -> String` | `"asc"` か `"desc"` を返します。 |
| `center -> Hash\|nil` | 距離を測る基準点を返します。 |
| `inspect -> String` | `SortBy(field='year', order='asc', center=nil)` のような要約を返します。 |

フィールドの値の無い文書は、昇順でも降順でも最後になります。

`center:` を渡すと、各 `SearchResult` は `distance` に距離をメートルで持ちます。複数の点を持つ文書は、最も近い点で測ります。点の無い文書は、昇順でも降順でも最後になり、距離を持ちません。ベクトルのクエリを含む検索は、スコアの順に並ぶので、並べ替えられません。距離の測り方と、[`GeoNearestQuery`](#geonearestquery) のほうが向く場合は、[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)を参照してください。

**エラー**: コンストラクタは、`order:` がほかの値の場合と、`center:` のキーが足りないか範囲の外の場合に `ArgumentError` を、`center:` が Hash でないか座標が数でない場合に `TypeError` を発生させます。フィールドは検索時に、検索を始める前にエンジンが検査します。存在しないか stored でない、点のフィールドなのに `center:` が無い、`center:` の種類と合わない、検索がベクトルのクエリを含む場合は、`sort_by: ...` を含むメッセージの `ArgumentError` になります。

```ruby
schema = Laurus::Schema.new
schema.add_text_field("category")
schema.add_integer_field("opened")
schema.add_geo_field("location")

index = Laurus::Index.new(schema: schema)
index.put_document("ginza", { "category" => "cafe", "opened" => 2023, "location" => { "lat" => 35.6717, "lon" => 139.765 } })
index.put_document("ueno", { "category" => "cafe", "opened" => 2019, "location" => { "lat" => 35.7141, "lon" => 139.7774 } })
index.put_document("online", { "category" => "cafe", "opened" => 2021 })
index.put_document("marunouchi", { "category" => "cafe", "opened" => 2015, "location" => { "lat" => 35.682, "lon" => 139.765 } })
index.commit

# 東京駅に近い順。
tokyo_station = { "lat" => 35.6812, "lon" => 139.7671 }
nearest = Laurus::SortBy.new("location", center: tokyo_station)
index.search("category:cafe", sort_by: nearest).results.map { |r| [r.id, r.distance] }
# => [["marunouchi", 209.49688969506573], ["ginza", 1073.2472049841074], ["ueno", 3774.7006110803723], ["online", nil]]

# 新しい順。
newest = Laurus::SortBy.new("opened", order: "desc")
index.search("category:cafe", sort_by: newest).results.map(&:id)
# => ["ginza", "online", "ueno", "marunouchi"]
```

---

## DistanceFrom

検索結果のそれぞれについて、フィールドの点と基準点との距離を、メートルで `SearchResult#distance` に返します（Issue #2143）。結果の順は変えません。ベクトルのクエリを含む検索を含め、どの検索でも使えます。`Index#search`、`Index#search_batch`、`SearchRequest.new` に `distance:` で渡します。

```ruby
Laurus::DistanceFrom.new(field, center)
```

`field` は stored の Geo か Geo3d のフィールドです。`center` は [`SortBy`](#sortby) と同じ形の点で、エラーも同じです。`field`、`center`、`inspect` は、`SortBy` と同じようにそれらを返します。`center:` を渡した `SortBy` は、`DistanceFrom` が無くても距離を返します。両方を渡すと、結果は `DistanceFrom` で求めた距離を持ちます。

```ruby
# SortBy の例のインデックス。結果はスコアの順のまま。
from_station = Laurus::DistanceFrom.new("location", tokyo_station)
index.search("category:cafe", limit: 2, distance: from_station).results.map { |r| [r.id, r.distance] }
# => [["ginza", 1073.2472049841074], ["ueno", 3774.7006110803723]]
```

---

## SearchResponse

`Index#search` が返すクラスです。`Index#search_batch` は、クエリごとにこれを返します（Issue #1472）。

```ruby
response.results          # => Array          -- 結果のページ（SearchResult）
response.total_hits       # => TotalHits|nil  -- track_total_hits: を指定したときの総ヒット数
response.spell_correction # => SpellCorrectionResult|nil -- spell_correction: を指定したときの修正の結果
```

`inspect` は `SearchResponse(results=2, total_hits=TotalHits(value=3, relation='gte'))` です。

### SpellCorrectionResult

検索のスペル修正の結果です（Issue #1960）。検索が修正を求めたとき、`SearchResponse#spell_correction` に入ります。

```ruby
correction.suggestions          # => Array          -- 調べた各語。suggest のトークンの形で、クエリの中の順
correction.collations           # => Array          -- 文書を見つけた collation。よい順に、max_collations 個まで
correction.replaced             # => true|false     -- レスポンスの結果と件数が、最初の collation のものか
```

各 collation は String のキーを持つ Hash `{"query" => String, "total_hits" => TotalHits|nil, "corrections" => [{"token", "start_offset", "end_offset", "word"}]}` です。修正したクエリ文字列、`track_total_hits:` の求めに従って数えた総ヒット数（総数を求めないときは `nil`）、置き換えた各語（クエリ文字列の中のバイトの位置と、置き換えた候補）を持ちます（Issue #1991）。検索で十分な文書が見つかり、候補を求めなかったときは、`suggestions` は空です。`collations` は、候補を求めなかったとき、または試したどの collation も文書を見つけなかったときに空です。`inspect` は `SpellCorrectionResult(suggestions=2, collations=1, replaced=true)` です。[スペル修正](#スペル修正)と[結果](../laurus/spelling_correction.md#結果)を参照してください。

### TotalHits

```ruby
total.value    # => Integer -- 数えた一致する文書の数
total.relation # => String  -- value が正確な数なら "eq"、下限なら "gte"
```

relation は、HTTP gateway・MCP・CLI と同じ値です。[総ヒット数](#総ヒット数)を参照してください。

---

## SearchResult

検索の 1 件の結果で、`SearchResponse#results` の要素です。

```ruby
result.id         # => String   -- 外部ドキュメント識別子
result.score      # => Float    -- 関連性スコア
result.document   # => Hash|nil -- 取得されたフィールド値。削除済みの場合は nil
result.highlights # => Hash     -- 要求したフィールドごとのハイライト済みフラグメント
result.group_key  # => Object   -- group_by: を指定した場合、グループの値
result.inner_hits # => Array    -- group_by: を指定した場合、グループの残りの hit
result.distance   # => Float|nil -- distance: か、center のある sort_by: を指定した場合、距離（メートル）
```

`highlights` は `highlight:` で指定した各フィールドをハイライト済みフラグメント（最も良いものが先頭）にマッピングします。ハイライトされなかったフィールドは Hash に現れず、`highlight:` を要求しなかった場合 `highlights` は `{}` になります。詳細は[ハイライト](#ハイライト)を参照してください。

`group_by:` を指定した場合、`group_key` は結果のグループが共有する値です（String、Integer、Float、`true`/`false`、または日時を表す RFC 3339 の String。値を持たない hit では `nil`）。`inner_hits` はグループの残りの `SearchResult` を順位順に並べた Array で、それぞれ同じ `group_key` を持ち、自身の inner hits は持ちません。グループ化しない検索では、`nil` と `[]` を返します。詳細は [GroupBy](#groupby) を参照してください。

`distance:` か、`center:` のある `sort_by:` を指定した場合、`distance` は文書の最も近い点と基準点との距離（メートル）です。グループの inner hits も持ちます。点の無い文書と、どちらも指定しなかった検索では `nil` です。詳細は [DistanceFrom](#distancefrom) と [SortBy](#sortby) を参照してください。

---

## フュージョンアルゴリズム

### RRF

```ruby
Laurus::RRF.new(k: 60.0)
```

逆順位フュージョン（Reciprocal Rank Fusion）。Lexical と Vector の結果リストを順位位置によってマージします。`k` は平滑化定数で、値が大きいほど上位ランクの影響が小さくなります。`k` は有限で 0 以上でなければならず、それ以外の値では検索が `ArgumentError` を送出します（Issue #1540）。

### WeightedSum

```ruby
Laurus::WeightedSum.new(lexical_weight: 0.5, vector_weight: 0.5)
```

両スコアリストをそれぞれ正規化した後、`lexical_weight * lexical_score + vector_weight * vector_score` として結合します。各重みは `[0.0, 1.0]` の範囲で、少なくとも一方が 0 より大きくなければなりません。それ以外の重みは丸めずに、検索が `ArgumentError` を送出します（Issue #1540）。

---

## テキスト解析

### SynonymDictionary

```ruby
dict = Laurus::SynonymDictionary.new
dict.add_synonym_group(["fast", "quick", "rapid"])
```

同義語グループの辞書です。グループ内のすべての語句は互いの同義語として扱われます。

### WhitespaceTokenizer

```ruby
tokenizer = Laurus::WhitespaceTokenizer.new
tokens = tokenizer.tokenize("hello world")
```

空白で分割してテキストをトークン化し、`Token` オブジェクトの配列を返します。

### SynonymGraphFilter

```ruby
filter = Laurus::SynonymGraphFilter.new(dictionary, keep_original: true, boost: 1.0)
expanded = filter.apply(tokens)
```

`SynonymDictionary` の同義語でトークンを展開するトークンフィルターです。`boost:` は同義語ごとの重みで、同義語の最初の語のトークンに付きます。複数語の同義語のほかの語は `1` のままです。デフォルトの `1.0` では同義語に重みを付けません。

### Token

```ruby
token.text                # => String  -- トークンテキスト
token.position            # => Integer -- トークンストリーム内の位置
token.start_offset        # => Integer -- 元テキスト内の UTF-8 バイト開始オフセット
token.end_offset          # => Integer -- 元テキスト内の UTF-8 バイト終了オフセット
token.boost               # => Float   -- スコアブースト係数（1.0 = 調整なし）
token.stopped             # => Boolean -- ストップフィルターによって除去されたかどうか
token.position_increment  # => Integer -- 前のトークンの位置との差分
token.position_length     # => Integer -- このトークンがカバーする位置数
token.token_type          # => String または nil -- トークン種別（例: "alphanum"）
```

オフセットは文字数ではなくバイト数です。非 ASCII のテキストではバイト単位で切り出します: `text.byteslice(token.start_offset...token.end_offset)`。

`token_type` は `"alphanum"`、`"num"`、`"cjk"`、`"katakana"`、`"hiragana"`、`"hangul"`、`"punctuation"`、`"whitespace"`、`"synonym"`、`"email"`、`"url"`、`"other"` のいずれか、または `nil` です。`SynonymGraphFilter#apply` は各トークンのオフセットと種別を保ち、挿入する同義語には種別 `"synonym"` と、置き換える語のオフセットを付けます。

---

## フィールド値の型マッピング

Ruby の値は自動的に Laurus の `DataValue` 型に変換されます：

| Ruby 型 | Laurus 型 | 備考 |
| :--- | :--- | :--- |
| `nil` | `Null` | |
| `true` / `false` | `Bool` | |
| `Integer` | `Int64` | |
| `Float` | `Float64` | |
| `String` | `Text` | |
| `Array`（`Integer`） | `Int64Array` | 多値整数フィールド。ベクトルフィールドでは配列を `f32` にキャスト。空の `Array` は空の `Int64Array` |
| `Array`（数値） | `Float64Array` | 多値浮動小数点フィールド（整数は拡張）。ベクトルフィールドでは配列を `f32` にキャスト |
| `Array`（数値の `Array` の配列） | `VectorArray` | MultiVector フィールド（`add_multi_vector_field`）のトークンベクトル。トークンごとにフィールドの次元の `Array` を 1 つ持つ（Issue #1351）。`Integer` の要素も可。`true` や `String` などそれ以外の要素は `TypeError`。`get_documents` や検索結果には返されない |
| `Hash`（`"lat"`, `"lon"`） | `Geo` | 2 つの `Float` 値 |
| `Hash`（`"x"`, `"y"`, `"z"`） | `GeoEcef` | 3 つの `Float` 値（メートル単位、3D ECEF 直交座標） |
| `Array`（`"lat"`, `"lon"` を持つ `Hash` の配列） | `GeoArray` | フィールドに `multi_valued: true` が必要 |
| `Array`（`"x"`, `"y"`, `"z"` を持つ `Hash` の配列） | `GeoEcefArray` | フィールドに `multi_valued: true` が必要 |
| `Time` / `String`（`iso8601` に応答） | `DateTime` | `iso8601` 経由で変換 |
| `Array`（`Time`、または `iso8601` に応答する他のオブジェクトを含む） | `DateTimeArray` | 各要素を RFC 3339 としてパース（`iso8601` に応答するオブジェクトは先に変換）。日時でない要素は `ArgumentError`。フィールドに `multi_valued: true` が必要 |
| `Array`（`String`） | `DateTimeArray` または `TextArray` | 全要素が RFC 3339 としてパースできれば `DateTimeArray`、そうでなければ `TextArray`（Issue #1175。String の Array として読み戻される）。フィールドに `multi_valued: true` が必要。宣言済みの多値 `Bytes` フィールドでは、同じ base64 String の Array が要素ごとにデコードされる（Issue #1176） |
| `Array`（`true` / `false`） | `BoolArray` | 全要素が `true` または `false` であること。`[true, 1]` のような混在 Array は `TypeError`。フィールドに `multi_valued: true` が必要 |

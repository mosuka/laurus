# API リファレンス

## Index

Laurus 検索エンジンをラップするメインクラスです。

```python
class Index:
    def __init__(
        self,
        path: str | None = None,
        schema: Schema | None = None,
        wal_sync_policy: WalSyncPolicy | None = None,
        commit_policy: CommitPolicy | None = None,
        query_cache_limits: QueryCacheLimits | None = None,
    ) -> None: ...
```

### コンストラクタ

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `path` | `str \| None` | `None` | 永続ストレージのディレクトリパス。`None` の場合はインメモリインデックスを作成します。指定した場合、そのディレクトリは `laurus-cli create index`/`--index-dir` と同じ `<path>/schema.toml` + `<path>/store/` というレイアウトに従うため、ここで作成したインデックスは CLI からも開けます（逆も同様）。詳細は下記を参照してください。 |
| `schema` | `Schema \| None` | `None` | スキーマ定義。新規にファイルベース（またはインメモリ）インデックスを*作成*する場合のみ意味を持ちます。既存のファイルベースインデックスを再オープンする場合は省略（`None`）する必要があり、永続化済みのスキーマが代わりに読み込まれます。新規インデックスで省略した場合は空のスキーマが使用されます。 |
| `wal_sync_policy` | `WalSyncPolicy \| None` | `None` | WAL の永続性ポリシー。`None` の場合はデフォルトのレコードごとの `fsync` を使用します。[WAL 同期ポリシー / 永続性](#wal-同期ポリシー--永続性)を参照してください。 |
| `commit_policy` | `CommitPolicy \| None` | `None` | 自動コミットポリシー。`None` の場合はデフォルトの手動コミット（自動コミットなし）を使用します。[コミットポリシー / 自動コミット](#コミットポリシー--自動コミット)を参照してください。 |
| `query_cache_limits` | `QueryCacheLimits \| None` | `None` | クエリのキャッシュが使うメモリの上限。`None` の場合はデフォルトを使用します。[クエリのキャッシュの上限](#クエリのキャッシュの上限)を参照してください。 |

**ファイルベースインデックスの作成 vs 再オープン**（`path` を指定した場合）: `<path>/schema.toml` がまだ存在しない場合、この呼び出しは新規インデックスを**作成**し、`schema`（省略時は空のスキーマ）をそこに永続化します。`<path>/schema.toml` が既に存在する場合、この呼び出しは既存インデックスを**再オープン**します -- `schema` は省略しなければならず、指定すると `ValueError` になります（どちらのスキーマを優先すべきか曖昧になるため）。`path` がこの規約導入以前のレイアウト（`schema.toml` が無く、セグメントファイルが `path` 直下にある）のインデックスを含んでいる場合も `ValueError` になります。`path` に `store/` があり `schema.toml` がない場合も `ValueError` になります（Issue #1560）。`store/` に以前のインデックスのドキュメントが残っている可能性があるため、何も書き込まず何も削除しません。そのインデックスを開くには `schema.toml` を戻し、新しいインデックスを作るには `store/` を削除してください。このチェックより前の版は、そのような `store/` を新しいインデックスのストレージとして開き、そのドキュメントを返していました。同じ時に、ほかの呼び出し（同じプロセスでも、別のプロセスでも）が `path` のインデックスを作成または open している場合は、待たずにすぐ `RuntimeError` が発生します。その呼び出しが終わってからやり直してください（Issue #1665）。

### メソッド

| メソッド | 説明 |
| :--- | :--- |
| `put_document(id, doc)` | ドキュメントをアップサート（upsert）します。同じ ID の既存バージョンをすべて置換します。 |
| `add_document(id, doc)` | 既存バージョンを削除せずにドキュメントチャンクを追記します。 |
| `put_documents(docs)` | バッチ upsert。`docs` は `(id, dict)` ペアのイテラブルで、バッチごとに WAL fsync 1 回で順に適用します（重複 ID はデデュープ、最後が勝ち）。最初の不正エントリで fail-fast し、適用済みの prefix はロールバックされません。エンジンが断った文書は、その文書を `put_document` に渡したときと同じ例外（予約名のフィールドなど呼び出し側の誤りなら `ValueError`）を送出し、メッセージで文書の位置と ID を示します: `batch ingest failed at doc 1 (id 'b') after 1 documents were applied: ...`（Issue #1627）。`(str, dict)` のタプルでない組は `TypeError`（要素が 2 つでないタプルは `ValueError`）を送出し、中身を変換できない文書は `put_document` がその文書に送出するのと同じ例外を送出します。どちらもメッセージの先頭に位置が付きます: `documents[1]: ...`（Issue #1630）。 |
| `add_documents(docs)` | バッチチャンク追記。エラーも含めて `put_documents` と同様ですが、繰り返した ID は別バージョンとして蓄積されます。 |
| `get_documents(id) -> list[dict]` | 指定 ID の全保存バージョンを返します。 |
| `delete_documents(id)` | 指定 ID の全バージョンを削除します。 |
| `commit()` | バッファリングされた書き込みをフラッシュし、すべての保留中の変更を検索可能にします。 |
| `flush_wal()` | WAL の永続性バリアを強制します。[WAL 同期ポリシー / 永続性](#wal-同期ポリシー--永続性)を参照してください。 |
| `search(query, *, limit=10, offset=0, highlight=None, rescore=None, group_by=None, track_total_hits=None, spell_correction=None, sort_by=None, distance=None) -> SearchResponse` | 検索クエリを実行し、結果のページを `results` に持つ [`SearchResponse`](#searchresponse) を返します。`track_total_hits` で総ヒット数を求められます（Issue #1472、[総ヒット数](#総ヒット数)を参照）。`rescore` には、MultiVector フィールドに対する late interaction で上位の結果を並べ替える [`LateInteractionRescore`](#lateinteractionrescore) を渡します（Issue #1351）。`group_by` には、結果をフィールドの値でグループ化する [`GroupBy`](#groupby) を渡します（Issue #1297）。このとき `limit` と `offset` はグループの数を数えます。`spell_correction` は、検索で見つかる文書が少ないときに、クエリ文字列のスペルを修正します（Issue #1960、[スペル修正](#スペル修正)を参照）。`sort_by` には結果をフィールドの値か距離の順に並べる [`SortBy`](#sortby) を、`distance` には各結果のある点からの距離を返す [`DistanceFrom`](#distancefrom) を渡します（Issue #2143）。`query` が `SearchRequest` の場合はリクエスト自身の `rescore`、`group_by`、`track_total_hits`、`spell_correction`、`sort_by`、`distance` を使い、これらのキーワードは無視されます。 |
| `search_batch(queries, *, limit=10, offset=0, highlight=None, group_by=None, track_total_hits=None, spell_correction=None, sort_by=None, distance=None) -> list[SearchResponse]` | 独立した複数の検索を 1 回の呼び出しで実行します。各クエリは内部の tokio ランタイム上で並列に dispatch されます。`responses[i]` は `queries[i]` の [`SearchResponse`](#searchresponse) で、自分の `total_hits` と `spell_correction` を持ちます。入力が空のリストの場合は `[]` を返します。`highlight`、`group_by`、`track_total_hits`、`spell_correction`、`sort_by`、`distance` はバッチ内のすべてのクエリに同一に適用されます。ただし `SearchRequest` の要素には、その要素自身の値を使います。`rescore` キーワードはありません。再採点が必要なクエリには、`rescore=` を指定した `SearchRequest` を渡してください。変換できないクエリやエンジンが断ったクエリは、`search` がそのクエリに送出するのと同じ例外を送出し、メッセージの先頭にクエリの位置が付きます: `queries[1]: ...`（Issue #1627）。 |
| `stats() -> dict` | インデックス統計（`document_count`、`vector_fields`）を返します。 |
| `suggest(field, text, *, num_sug=None, suggest_mode=None, ...) -> dict` | 文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します（Issue #1945）。[スペル修正の候補](#スペル修正の候補)を参照してください。 |
| `suggest_phrase(field, text, *, size=None, smoothing=None, ...) -> dict` | Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を shingle のフィールドから提案します（Issue #2004）。[句の修正候補](#句の修正候補)を参照してください。 |

### `search` の query 引数

`query` パラメータは以下のいずれかを受け付けます：

- **DSL 文字列**（例: `"title:hello"`、`"content:\"memory safety\""`)
- **Lexical クエリオブジェクト**（`TermQuery`、`PhraseQuery`、`BooleanQuery` など）
- **Vector クエリオブジェクト**（`VectorQuery`、`VectorTextQuery`）
- **`SearchRequest`**（完全な制御が必要な場合）

`search_batch` の `queries` リストの各要素も同じ種類の値を受け付けます。DSL 文字列・クエリオブジェクト・`SearchRequest` を 1 つのバッチ内で混在させることもできます。

### 総ヒット数

`search`・`search_batch`・`SearchRequest` は `track_total_hits` を受けます（Issue #1472）。一致する文書の数を、レスポンスの `total_hits` に入れるよう求める引数で、HTTP gateway の `"track_total_hits"` と同じ値を受けます。

| 値 | 数えるもの |
| :--- | :--- |
| `None` または `False`（既定） | 何も数えません。`total_hits` は `None` です。 |
| 1 以上の `int` | 一致がその数より少なければ正確に数えます。数がその数に届くと、`total_hits` はその数で、relation は `"gte"` です。 |
| `True` | すべての一致を数えます。 |

数えるにはコストがかかります。数が上限に届くまで、block-max pruning が飛ばすはずの文書を飛ばせないためです。ベクトル・ハイブリッド・グループ化の検索で総数が何を数えるかは、エンジンが決めます。[総ヒット数](../laurus/engine.md#総ヒット数)を参照してください。`0` はエンジンが `ValueError`（`track_total_hits must count at least 1 match, got UpTo(0)`）で断ります。負の `int` と `u64::MAX` を超える `int` は `ValueError`、ほかの型の値（`"1000"`、`1.5`）は `TypeError`（`track_total_hits must be True, False or an integer from 0 to 18446744073709551615, got '1000'`）を送出します。`True` は `int` の 1 ではなく、すべての一致として読みます。

`body:rust` に一致する 5 つの文書に対して実行すると、次のようになります。

```python
response = index.search("body:rust", limit=2, track_total_hits=3)
print(len(response.results))  # 2
print(response.total_hits)    # TotalHits(value=3, relation='gte')

response = index.search("body:rust", limit=2, track_total_hits=True)
print(response.total_hits)    # TotalHits(value=5, relation='eq')

print(index.search("body:rust", limit=2).total_hits)  # None
```

### ハイライト

`search`/`search_batch` の `highlight` パラメータ（Issue #1134）は、各ヒットの `SearchResult.highlights` にフィールドごとのハイライト済みフラグメントを要求します。以下のいずれかを受け付けます。

- **フィールド名のリスト**: `highlight=["body"]`
- **辞書**: 必須の `"fields"` キーに加えて、`HighlightConfig` の任意の設定（`max_fragments`、`fragment_size`、`tag`、`css_class`、`require_field_match`、`max_analyzed_chars`、`return_entire_field_if_no_highlight`）を指定 — 例: `highlight={"fields": ["body"], "tag": "em", "max_fragments": 2}`

```python
results = index.search("body:rust", highlight=["body"]).results
print(results[0].highlights)  # {"body": ["<mark>Rust</mark> is a systems programming language."]}
```

ハイライトは `search`/`search_batch` に渡したクエリ（または `SearchRequest.query`/`lexical_query`、下記参照）に従い、`stored: true` のテキストフィールドのみハイライト可能です。存在しない、保存されていない、テキスト型でないフィールドは黙ってスキップされます。`highlight` を省略すると、すべての結果の `highlights` は空のままになります。同じ `highlight=` キーワードは `SearchRequest` でも使用できます。

### スペル修正の候補

`suggest(field, text, ...)` は、文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します。Elasticsearch の term suggester と同じ働きです（Issue #1945）。文字列をフィールドのアナライザーで解析し、すべてのトークンを commit 済みの索引の 1 つのスナップショットで確かめます。[文字列の修正候補](../laurus/spelling_correction.md#文字列の修正候補)を参照してください。[HTTP ゲートウェイのグループ化の例](../laurus-server/http_gateway.md#グループ化付き検索)の 4 つの chunk に対しては、次のようになります。

```python
index.suggest("body", "Rust ownrship ruls")
# {'tokens': [{'field': 'body', 'token': 'rust', 'start_offset': 0, 'end_offset': 4, 'suggestions': []}, {'field': 'body', 'token': 'ownrship', 'start_offset': 5, 'end_offset': 13, 'suggestions': [{'word': 'ownership', 'score': 0.875, 'freq': 1}]}, {'field': 'body', 'token': 'ruls', 'start_offset': 14, 'end_offset': 18, 'suggestions': [{'word': 'rules', 'score': 0.75, 'freq': 1}, {'word': 'rust', 'score': 0.5, 'freq': 3}]}]}
```

結果は、アナライザーが返す順に、トークンごとに 1 つの要素を持ちます。各要素は、フィールド（Issue #1960）、解析後のトークン、文字列の中のバイトの位置（UTF-8）、良い順の候補を持ち、候補はそれぞれ語、スコア、文書頻度を持ちます。候補の無いトークンは空のリストを持ちます。"rust" は索引にあるので、既定のモードでは候補が出ません。トークンそのものが候補になることはありません。

キーワード引数は `SuggestRequest` の設定で、[要求](../laurus/spelling_correction.md#要求)で説明しています。省いたもの、`None` にしたものは既定値になります。

| キーワード | 既定値 | 説明 |
| :--- | :--- | :--- |
| `num_sug` | `5` | 1 トークンあたりの候補の最大数。1 以上 |
| `suggest_mode` | `"when_not_in_index"` | どのトークンに候補を出すか。`"when_not_in_index"`（どの文書にも無いトークンだけ）、`"more_popular"`（トークンより多くの文書にある語だけ）、`"always"` のいずれか。ASCII の大文字・小文字は区別しない |
| `max_edits` | `2` | 候補とトークンの編集距離の上限。1 か 2 |
| `min_prefix` | `1` | 候補がトークンと共有する先頭のコードポイントの数 |
| `max_inspections` | `5` | 求める候補 1 つあたりに残す候補の数。1 以上 |
| `accuracy` | `0.5` | 候補のスコアの下限。スコアは文字列の距離による（既定では `1 - 編集距離 / 長さ`） |
| `threshold_frequency` | `0` | 候補が含まれていなければならない文書の数。1 以上なら、その数を超える文書の数（整数）。1 未満なら、文書の数に対する割合 |
| `min_query_length` | `4` | 候補を出すトークンの最短の長さ（コードポイント） |
| `max_query_length` | 上限なし | 候補を出すトークンの最長の長さ（コードポイント）。`min_query_length` 以上 |
| `max_query_frequency` | `0.01` | 候補を出すトークンを含んでよい文書の数の上限。1 以上なら文書の数（整数）、1 未満なら文書の数に対する割合 |
| `comparator` | `"noisy_channel"` | 候補の順序。`"noisy_channel"`（文書頻度と編集距離による noisy channel のスコアの順）、`"score"`（スコア、次に文書頻度の順。Lucene の既定）か `"frequency"`（文書頻度、次にスコアの順） |
| `string_distance` | `"internal"` | 候補に点を付ける文字列の距離（Issue #1994）。`"internal"`（`1 - 編集距離 / 長さ`。長さは短いほうのコードポイントの数）、`"damerau_levenshtein"`（同じ値）、`"levenshtein"`（`1 - 編集距離 / 長さ`。長さは長いほうの UTF-16 の code unit の数で、入れ替えは 2 回の編集）、`"jaro_winkler"` か `"ngram"`。Elasticsearch の `string_distance` と同じで、ASCII の大文字小文字を区別しない |

索引済みの Text フィールドでないフィールド、範囲外の設定、laurus が読まないモード・順序・文字列の距離の名前は、`ValueError` になります。

```python
index.suggest("body", "ruls", suggest_mode="missing")
# ValueError: Invalid argument: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
```

サーバーが件数を 32 ビットで読むのと同じく、負の数と 4294967295 を超える数は `OverflowError` になります。`int` でない件数と、メソッドが受けないキーワードは `TypeError` になります。

### 句の修正候補

`suggest_phrase(field, text, ...)` は、Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を提案します（Issue #2004）。単語ごとの候補は索引済みの Text フィールドのタームから取り、候補の組み合わせのそれぞれに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、2 つの候補のうち、次の単語に合うほうが選ばれます。[句の修正候補](../laurus/spelling_correction.md#句の修正候補)を参照してください。フィールドは、unigram も出す `shingle` フィルターで解析します。こうすると、フィールドのタームが、単語と、2〜3 語の並びを持ちます。同じ文字列をこのフィールドにもう一度入れます。HTTP ゲートウェイの[句の修正候補の例](../laurus-server/http_gateway.md#句の修正候補)では、次のようになります。

```python
schema = laurus.Schema()
schema.add_analyzer("words", {"type": "regex"}, token_filters=[{"type": "lowercase"}])
schema.add_analyzer(
    "shingles",
    {"type": "regex"},
    token_filters=[
        {"type": "lowercase"},
        {"type": "shingle", "min_shingle_size": 2, "max_shingle_size": 3},
    ],
)
schema.add_text_field("title", analyzer="words")
schema.add_text_field("title_shingles", analyzer="shingles", stored=False)
schema.set_default_fields(["title"])
index = laurus.Index(schema=schema)
titles = ["noble warriors", "nobel prize", "ball game", "bell tower", "bell tower", "bell tower"]
for i, title in enumerate(titles, start=1):
    index.put_document(str(i), {"title": title, "title_shingles": title})
index.commit()

index.suggest_phrase(
    "title_shingles", "noble prize", suggest_mode="always", pre_tag="<em>", post_tag="</em>"
)
# {'suggestions': [{'text': 'nobel prize', 'score': 0.2738218307495117, 'highlighted': '<em>nobel</em> prize'}]}
index.suggest_phrase("title_shingles", "noble prize", suggest_mode="always", confidence=0)
# {'suggestions': [{'text': 'nobel prize', 'score': 0.2738218307495117, 'highlighted': None}, {'text': 'noble prize', 'score': 0.06113471835851669, 'highlighted': None}]}
```

「noble prize」は実在する単語の誤りです。「noble」はフィールドにある単語なので、`suggest_mode="always"` のときだけ候補を受けます。結果は良い順の修正候補を持ち、それぞれ、文字列（解析した単語を空白でつないだもの）、点、`highlighted`（変えた単語の連なりを `pre_tag` と `post_tag` で囲んだ文字列。タグが無ければ `None`）を持ちます。返すのは、元の文字列の点の `confidence` 倍（既定は 1.0）を上回るものだけです。`confidence` を 0 にすると、元の文字列が後に続きます。既定のモードでは、フィールドに無い単語が候補を受けます。`index.suggest_phrase("title_shingles", "nobl prize")` は「nobel prize」、続いて「noble prize」を返します。

キーワード引数は `PhraseSuggestRequest` の設定で、[句の要求](../laurus/spelling_correction.md#句の要求)で説明しています。省いたもの、`None` にしたものは既定値になります。

| キーワード | 既定値 | 説明 |
| :--- | :--- | :--- |
| `size` | `5` | 返す修正候補の最大数。1〜100 |
| `gram_size` | フィールドの shingle フィルターの `max_shingle_size`。無ければ `1` | 点を付ける n-gram の最大の長さ。1 以上 |
| `real_word_error_likelihood` | `0.95` | 元の単語を残したときの channel の点。0 より大きい |
| `confidence` | `1.0` | 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。0 以上。`0` なら点にかかわらず良いものを返す |
| `max_errors` | `0.5` | 修正候補が変える単語の最大数。0 より大きい。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1 |
| `separator` | `" "` | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。空は不可 |
| `token_limit` | `10` | 単語がこの数以上の文字列には修正候補を返さない。1〜1000 |
| `smoothing` | stupid backoff、`0.4` | フィールドにまれにしか無い、または無い n-gram に確率を与える方法。キー `"stupid_backoff"`（`{"discount": 0.4}`）、`"laplace"`（`{"alpha": 0.5}`）、`"linear_interpolation"`（`{"trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1}`）のどれか 1 つだけを持つ辞書。`discount` と `alpha` は省くと示した値になる。3 つの lambda は必須で、和が 1 でなければならない |
| `pre_tag`、`post_tag` | なし | 修正候補の `highlighted` で、変えた単語の連なりごとに前後に置くタグ。両方を指定するか、どちらも指定しない |
| `num_sug` | `5` | 単語ごとの候補の最大数。1 以上 |
| `suggest_mode` | `"when_not_in_index"` | 単語が候補を受けるとき。`suggest` と同じ。`"when_not_in_index"` では、フィールドにある単語は候補を受けないので、実在する単語の誤りを直すには `"always"` が要る |
| `comparator` | `"score"` | 有望な候補を残す前の、単語の候補の並べ方。`"score"`、`"noisy_channel"`、`"frequency"` のいずれか |
| `max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`string_distance` | `suggest` と同じ | 候補を出すチェッカーの設定。型も同じ |
| `readings` | `False` | 各単語に、フィールドで同じ読みの語も候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |

索引済みの Text フィールドでないフィールド、範囲外の設定、laurus が読まないモード・順序・文字列の距離の名前、`post_tag` の無い `pre_tag` とその逆、不正な `smoothing` は `ValueError` になります。不正な `smoothing` のメッセージはキーを示します。辞書でない `smoothing` やモデルの値、型の違う数は `TypeError` になります。数の設定は `suggest` と同じように読みます。

```python
index.suggest_phrase("title_shingles", "nobl prize", smoothing={"laplace": {}, "stupid_backoff": {}})
# ValueError: smoothing must have exactly one of 'stupid_backoff', 'laplace' and 'linear_interpolation'
index.suggest_phrase("title_shingles", "nobl prize", smoothing={"laplace": {"beta": 1}})
# ValueError: smoothing['laplace']: unknown key 'beta', expected one of alpha
index.suggest_phrase("title_shingles", "nobl prize", size=0)
# ValueError: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

### スペル修正

`search`、`search_batch`、`SearchRequest` は `spell_correction` を受けます（Issue #1960）。検索で見つかる文書が少ないときに、Solr の spell-check コンポーネントの collation と同じく、クエリ文字列のスペルを修正する引数です。各語が候補を得て、候補の組み合わせでよい順に collation を作り、その collation で検索します。[検索の中のスペル修正](../laurus/spelling_correction.md#検索の中のスペル修正)を参照してください。値は、HTTP ゲートウェイの `"spell_correction"` のキーを任意に持つ辞書です。省いたキー、`None` にしたキーは既定値になり、`{}` は既定値で修正します。

| キー | 既定値 | 説明 |
| :--- | :--- | :--- |
| `field` | スキーマの最初のデフォルトのフィールド | クエリの中のフィールドの無い語を調べるフィールド。索引済みの Text フィールドでなければならない |
| `suggest_below` | `10` | 検索の件数がこれ未満のとき、各語が候補を得る。`0` では候補を求めない |
| `replace_below` | `0` | 検索の件数がこれ未満で、collation で文書が見つかったとき、レスポンスの結果と件数を、最初に見つかった collation のものにする |
| `max_collations` | `1` | 返す collation の最大数。1 以上。どれも文書を見つけたもの |
| `max_collation_tries` | `1` | collation を探すために、候補の組み合わせを、よい順にいくつ取り出すか。1 以上で、エンジンの上限（既定値は 100）以下。クエリ文字列を変える組み合わせは、それぞれ検索する。組み合わせを増やすには、`num_sug` を 2 以上にする |
| `break_words` | `False` | 語を、そのフィールドのターム 2 つに分ける候補も出すか（"icecream" を "ice cream" に。collation では句にする）。Solr の `WordBreakSolrSpellChecker` と同じ（Issue #1998。[語の分割と結合](../laurus/spelling_correction.md#語の分割と結合)） |
| `combine_words` | `False` | 隣り合う 2 語を、そのフィールドのターム 1 つにつなぐ候補も出すか（"ice cream" を "icecream" に。Issue #1998） |
| `language_model` | なし（Solr の順） | 試す collation を、shingle のフィールドの n-gram の言語モデルで並べる（Issue #2004。[言語モデルの順](../laurus/spelling_correction.md#言語モデルの順)）。辞書は、必須の `field`（n-gram を数える shingle の索引済みの Text フィールド）と、`smoothing`（[`suggest_phrase`](#句の修正候補) と同じ）、`real_word_error_likelihood`（`0.95`）、`max_errors`（1 以上なら数、1 未満ならクエリの単語の数に対する割合。既定ではすべての単語）、`gram_size`（フィールドの shingle フィルターの `max_shingle_size`。無ければ 1）、`separator`（`" "`）、`confidence`（Issue #2019。書いたままのクエリの点にこれを掛けた値を超える collation だけを試す。既定は制限なし、`readings` のときは 1）を持つ。省いたキーと `None` は既定値になる |
| `readings` | `False` | `language_model` があるとき、各単語に、そのフィールドで同じ読みの語も修正候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |
| `num_sug` | `1` | 1 語あたりの候補の最大数。1 以上。`"always"` モードでは、索引にある語は、これらの候補の前に、それ自身を最初の候補にする |
| `suggest_mode`、`max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`comparator`、`string_distance` | `suggest` と同じ | [`suggest`](#スペル修正の候補) の設定。型も同じ |

クエリは DSL 文字列でなければなりません。クエリオブジェクトを渡すと、エンジンが `ValueError` を送出します。候補の例と同じ 4 つの chunk に対しては、次のようになります。

```python
response = index.search(
    "body:ownrship body:ruls",
    spell_correction={"replace_below": 1},
    track_total_hits=True,
)
correction = response.spell_correction
print(correction.collations)
# [{'query': 'body:ownership body:rules', 'total_hits': TotalHits(value=1, relation='eq'), 'corrections': [{'token': 'ownrship', 'start_offset': 5, 'end_offset': 13, 'word': 'ownership'}, {'token': 'ruls', 'start_offset': 19, 'end_offset': 23, 'word': 'rules'}]}]
print(correction.replaced)              # True
print([r.id for r in response.results]) # ['manual']
print(correction.suggestions[1])
# {'field': 'body', 'token': 'ruls', 'start_offset': 19, 'end_offset': 23, 'suggestions': [{'word': 'rules', 'score': 0.75, 'freq': 1}]}
print(correction)                       # SpellCorrectionResult(suggestions=2, collations=1, replaced=True)
```

クエリに一致する文書は無いので、各語が、クエリ文字列の中のバイトの位置とともに候補を得ます。collation は 1 件の文書を見つけ、`replace_below` が 1 なので、その結果がレスポンスの結果になります。各 collation は、修正したクエリ `query`、`track_total_hits` の求めに従って数えた総ヒット数 `total_hits`（総数を求めないときは `None`）、collation を作った修正 `corrections` を持つ辞書です。`response.spell_correction` は [`SpellCorrectionResult`](#spellcorrectionresult) で、検索が修正を求めなかったときは `None` です。`search_batch` は各クエリ文字列を修正します。ただし `SearchRequest` の要素には、その要素自身の値を使います。

`num_sug` を 2 にすると、「ruls」は「rules」と「rust」を候補に得て、2 つの組み合わせがどちらも文書を見つけます（Issue #1991）。

```python
several = index.search(
    "body:ownrship body:ruls",
    spell_correction={"num_sug": 2, "max_collation_tries": 4, "max_collations": 3},
)
print([c["query"] for c in several.spell_correction.collations])
# ['body:ownership body:rules', 'body:ownership body:rust']
```

`language_model` は、collation を、Solr の順の代わりに、shingle のフィールドの n-gram の言語モデルの点の順に試します（Issue #2004）。[句の修正候補](#句の修正候補)の索引では、「bxll」は、3 つの文書にある「bell」を、1 つの文書にある「ball」より先に受けるので、Solr の順では「bell game」を先に試します。shingle のフィールドは「ball game」を持つので、言語モデルではこちらを先に試します。

```python
correction = {"num_sug": 2, "max_collations": 2, "max_collation_tries": 2}
plain = index.search("bxll game", spell_correction=correction)
print([c["query"] for c in plain.spell_correction.collations])
# ['bell game', 'ball game']
modeled = index.search(
    "bxll game",
    spell_correction={**correction, "language_model": {"field": "title_shingles"}},
)
print([c["query"] for c in modeled.spell_correction.collations])
# ['ball game', 'bell game']
```

辞書でない値は `TypeError`、受けないキーは `ValueError` になります。型の違う値は `TypeError`（範囲外の `int` は `OverflowError`）になり、メッセージはキーを `spell_correction['num_sug']` の形で、言語モデルの中では `spell_correction['language_model']['field']` の形で示します。言語モデルの `field` を省くと `ValueError` になります。数の設定（`num_sug` など）は `suggest` と同じように読み、`suggest_below` と `replace_below` は 0 から `u64::MAX` までの `int` を受けます。エンジンの検査に通らない値は `ValueError` になります。

```python
index.search("body:ownrship", spell_correction={"size": 3})
# ValueError: spell_correction: unknown key 'size', expected one of field, suggest_below, replace_below, num_sug, suggest_mode, max_edits, min_prefix, max_inspections, accuracy, threshold_frequency, min_query_length, max_query_length, max_query_frequency, comparator, max_collations, max_collation_tries, string_distance, break_words, combine_words, language_model, readings
index.search("body:ownrship", spell_correction={"num_sug": 0})
# ValueError: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

### WAL 同期ポリシー / 永続性

永続インデックスでは、すべての書き込みが先行書き込みログ（WAL）に追記されます。
デフォルトでは**すべての**書き込みが自分のレコードの `fsync` を待つため、呼び出しが
返った時点で各書き込みは完全に永続化されます。コンストラクタはオプションの
`wal_sync_policy` を受け付け、永続性を一部犠牲にして書き込みスループットを
向上させることができます。また `flush_wal()` で必要なときに永続性バリアを
強制できます。

```python
class WalSyncPolicy:
    @staticmethod
    def per_record() -> WalSyncPolicy: ...
    @staticmethod
    def group(
        max_records: int | None = None,
        max_bytes: int | None = None,
        max_interval_ms: int | None = None,
    ) -> WalSyncPolicy: ...
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `WalSyncPolicy.per_record()` | デフォルト。書き込みは、返る前に `fsync` されます。同時に待つ書き込みは 1 回の `fsync` を分け合います。 |
| `WalSyncPolicy.group(...)` | グループコミット。複数の書き込みにまたがって `fsync` をまとめます。 |

`group()` のパラメータ（いずれもキーワード指定可。`None` はデフォルトを維持）:

| パラメータ | デフォルト | 説明 |
| :--- | :--- | :--- |
| `max_records` | `1024` | この件数のレコードが蓄積されたらフラッシュします。 |
| `max_bytes` | `1048576`（1 MiB） | この量の未同期バイトが蓄積されたらフラッシュします。 |
| `max_interval_ms` | `None` | 任意の定期フラッシュタイマー（ミリ秒）。`None` でタイマー無効。`0` はタイマーを動かさず、append ごとに sync します。 |

グループコミットでは、`max_records` または `max_bytes` の**いずれか**に達した
時点で WAL がフラッシュされ、`commit()` 時にも必ずフラッシュされます。
クラッシュ時には最後の未同期バッチまでを失う可能性があります — これは
SQLite の `synchronous = NORMAL` と同じトレードオフです。完全な `commit()` を
行わずにこれまで書き込んだ内容をディスクへ強制するには `flush_wal()` を
呼び出します。

| メソッド | 説明 |
| :--- | :--- |
| `flush_wal()` | 今すぐ WAL の永続性バリアを強制します。同期メソッドで `None` を返します。 |

```python
import laurus

# 1 秒の定期フラッシュタイマー付きでグループコミットを有効化します。
policy = laurus.WalSyncPolicy.group(max_records=4096, max_interval_ms=1000)
index = laurus.Index(path="./myindex", wal_sync_policy=policy)

for i in range(10_000):
    index.put_document(f"doc{i}", {"title": f"Document {i}"})

# まだコミットせずに永続性バリアを強制します。
index.flush_wal()

index.commit()  # WAL もフラッシュされます
```

`wal_sync_policy` を省略する（または `WalSyncPolicy.per_record()` を渡す）と、
デフォルトの完全に永続的な動作が維持されます。

### コミットポリシー / 自動コミット

コミットはバッファリングされた書き込みをストアへ materialize し、すべての
保留中の変更を検索可能にします。デフォルトでは `Index` は自動コミットを
行わないため、呼び出し側がすべての `commit()` を明示的に実行します。
コンストラクタはオプションの `commit_policy` を受け付け、一定件数の
ドキュメントを適用するごと、または一定時間ごとにエンジンが自動的に
コミットするようにできます。

```python
class CommitPolicy:
    @staticmethod
    def manual() -> CommitPolicy: ...
    @staticmethod
    def every_docs(n: int) -> CommitPolicy: ...
    @staticmethod
    def interval_ms(ms: int) -> CommitPolicy: ...
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `CommitPolicy.manual()` | デフォルト。自動コミットなし。呼び出し側がすべての `commit()` を実行します。 |
| `CommitPolicy.every_docs(n)` | `n` 件のドキュメントを適用するごとに自動コミットします。 |
| `CommitPolicy.interval_ms(ms)` | バックグラウンドタイマーにより、少なくとも `ms` ミリ秒ごとに自動コミットします（デフォルト: なし）。`0` で自動コミット無効。ネイティブ専用で、wasm では no-op です。 |

`every_docs(n)` は、単体（`put_document`、`add_document`）とバッチ
（`put_documents`、`add_documents`）の両方の取り込みにまたがって適用済み
ドキュメントを数え、`n` 件ごとに自動コミットします — 1 つのバッチの
**内部**でも同様です。`every_docs(0)` も有効で、自動コミットを無効化するため
`manual()` と等価になります。

`interval_ms(ms)` は `every_docs(n)` の時間ベースの対応版です。
バックグラウンドタイマーが少なくとも `ms` ミリ秒ごとにコミットするため、
取り込みがアイドル状態でも末尾の部分バッチがコミットされます。この
ファクトリは **ネイティブ専用** です — wasm にはバックグラウンドスレッドが
存在しないため、エンジンはこれを **no-op** として扱います。値の構築は
できますが、WebAssembly 上ではタイマーによるコミットは発生しません。

`commit_policy` は `wal_sync_policy` と直交します。`wal_sync_policy` は WAL の
`fsync` 永続性を制御するのに対し、`commit_policy` はストアが保留中の変更を
検索可能な状態へ materialize するタイミングを制御します。一方を設定しても
他方には影響しません。

```python
import laurus

# 100 件のドキュメントを適用するごとに自動コミットします。
index = laurus.Index(
    path="./myindex",
    commit_policy=laurus.CommitPolicy.every_docs(100),
)

for i in range(1_000):
    index.put_document(f"doc{i}", {"title": f"Document {i}"})
# エンジンはすでに 10 回コミットしています（100 件ごとに 1 回）。
```

`commit_policy` を省略する（または `CommitPolicy.manual()` を渡す）と、
デフォルトの手動コミットの動作が維持されます。

### クエリのキャッシュの上限

検索は、読んだものと計算したものを残し、次の検索で使い回します。`query_cache_limits` は、
それに使うメモリの上限をバイト数で指定します。どちらの上限も、セグメントがいくつ
あっても、インデックス全体に対するものです（Issue #2105）。

```python
class QueryCacheLimits:
    def __init__(
        self,
        max_cache_memory: int | None = None,
        max_filter_cache_memory: int | None = None,
    ) -> None: ...
```

| パラメータ | デフォルト | 説明 |
| :--- | :--- | :--- |
| `max_cache_memory` | `None` (512 MiB) | 検索した語の posting list と統計が使うメモリの上限。増やす目安は [Posting キャッシュ](../concepts/search/lexical_search.md#posting-キャッシュposting-cache) を参照してください。 |
| `max_filter_cache_memory` | `None` (128 MiB) | filter がマッチしたドキュメントが使うメモリの上限。入る filter の数は [フィルタ結果キャッシュ](../concepts/search/lexical_search.md#フィルタ結果キャッシュfilter-result-cache) を参照してください。 |

省略した上限はデフォルトのままです。`0` にするとキャッシュを使いません。検索で
見つかるドキュメントは同じですが、毎回すべてを読み、計算し直します。メモリを先に
確保することはありません。上限はインデックスに保存されないので、開くたびに渡して
ください。`reload()` の後も保たれます。

負の数を渡すと `OverflowError` が発生します。どちらの上限も、同じ名前の属性で
読めます。

```python
import laurus

# posting list と語の統計に 1 GiB まで使います。
limits = laurus.QueryCacheLimits(max_cache_memory=1024 * 1024 * 1024)
index = laurus.Index(path="./myindex", query_cache_limits=limits)

print(limits)
# QueryCacheLimits(max_cache_memory=1073741824, max_filter_cache_memory=134217728)
```

---

## Schema

`Index` のフィールドとインデックスタイプを定義します。

```python
class Schema:
    def __init__(self) -> None: ...
```

### フィールドメソッド

| メソッド | 説明 |
| :--- | :--- |
| `add_text_field(name, *, stored=True, indexed=True, term_vectors=True, doc_values=True, multi_valued=False, position_increment_gap=100, analyzer=None, highlight_offsets=False, readings=False)` | 全文フィールド（転置インデックス、BM25）。`term_vectors` はタームの位置を保存するかどうかを制御し、フレーズクエリ・スパンクエリが読み取ります。`doc_values` は値を DocValues（ソート・ファセット・集計が読み取る列指向ストア）にもコピーするかどうかを制御します（Issue #1047）。`stored=True` の場合のみ有効です。`multi_valued=True` で `list[str]` を受け付けます（Issue #1175）: term クエリはいずれかの要素がタームを含めばマッチし、フレーズクエリは slop が `position_increment_gap`（デフォルト 100。`0` にすると要素を連結したものとして付番）に達しない限り 2 つの要素をまたぎません。値は `list[str]` として読み戻されます。`analyzer` には組込名（`"standard"` / `"english"` / `"keyword"` / `"simple"` / `"noop"`、または `add_analyzer` で登録したカスタム名）か、`{"language": "japanese", "mode": "normal", "dict": "/var/lib/lindera/ipadic"}` のようなパラメータ付きプリセットの dict を渡せます。文字列単独の `"japanese"` は Lindera 辞書パスが必須なため拒否されます。`highlight_offsets=True` にすると、フィールドのトークンをハイライトのために保存し（Issue #1879）、検索は hit ごとに本文を解析し直さずにハイライトします。効くのは、indexed かつ stored のフィールドだけです。`readings=True` にすると、フィールドの語がどう読まれたかを記録し（Issue #2019）、綴りの訂正が、打った語と同じ読みの語を候補にできるようにします。アナライザが読みを出す必要があり（`"reading"` を指定した Japanese のプリセットの dict か `lindera` tokenizer）、効くのは indexed のフィールドだけです。 |
| `add_integer_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | 64 ビット整数フィールド。`multi_valued=True` で整数配列を受け付け（範囲クエリは "any match"）。`doc_values` は上記を参照。 |
| `add_float_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | 64 ビット浮動小数点フィールド。`multi_valued=True` で浮動小数点配列を受け付け（範囲クエリは "any match"）。`doc_values` は上記を参照。 |
| `add_boolean_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | ブールフィールド。`multi_valued=True` で `list[bool]` を受け付け（`flags:true` のような term クエリはいずれかの要素が値と等しければマッチ。値は `list[bool]` として読み戻されます）。`doc_values` は上記を参照。 |
| `add_bytes_field(name, *, stored=True, multi_valued=False)` | 生バイトフィールド。`doc_values` オプションはありません —— `Bytes` の値は設定にかかわらず DocValues に一切書き込まれないためです。`multi_valued=True` で `list[bytes]` を受け付けます（Issue #1176）。`Bytes` はそもそもインデックスされないため、他の `multi_valued` オプションと異なりクエリ一致の意味論はなく、保存時の形と取り込み時の許容個数を変えるだけです。値は `list[bytes]` として読み戻されます（MIME は保持されません）。 |
| `add_geo_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | 地理座標フィールド（緯度/経度）。値は dict `{"lat": ..., "lon": ...}` です。`multi_valued=True` でそのリストを受け付け（距離 / バウンディングボックスクエリはいずれかのポイントが条件を満たせばマッチ。値は dict のリストとして読み戻されます）。`doc_values` は上記を参照。 |
| `add_geo3d_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | 3D ECEF カルテシアン座標フィールド（x, y, z はメートル）。値は dict `{"x": ..., "y": ..., "z": ...}` です。`multi_valued=True` でそのリストを受け付け（距離 / バウンディングボックス / nearest クエリはいずれかのポイントが条件を満たせばマッチ。値は dict のリストとして読み戻されます）。詳細は [Geo3d の概念](../concepts/geo3d.md)。`doc_values` は上記を参照。 |
| `add_datetime_field(name, *, stored=True, indexed=True, multi_valued=False, doc_values=True)` | UTC 日時フィールド。`multi_valued=True` で `datetime.datetime` / `str` のリストを受け付け（範囲クエリはいずれかの時刻が条件を満たせばマッチ。値は UTC の RFC 3339 文字列の `list[str]` として読み戻されます）。`doc_values` は上記を参照。 |
| `add_hnsw_field(name, dimension, *, distance="cosine", m=16, ef_construction=200, quantizer=None, subvector_count=None, rerank_storage=None, embedder=None, pq_codebook_path=None, base_weight=1.0)` | HNSW 近似最近傍ベクトルフィールド。`base_weight` は他の vector フィールドと同時に検索されたときの相対的なスコアリング優先度（Issue #1084）。[ウェイト](../concepts/search/vector_search.md#ウェイト)を参照。 |
| `add_flat_field(name, dimension, *, distance="cosine", quantizer=None, embedder=None, base_weight=1.0)` | Flat（総当たり）ベクトルフィールド。 |
| `add_ivf_field(name, dimension, *, distance="cosine", n_clusters=100, n_probe=1, quantizer=None, embedder=None, base_weight=1.0)` | IVF 近似最近傍ベクトルフィールド。 |
| `add_multi_vector_field(name, dimension, *, distance="cosine", storage="f32", embedder=None, pool_factor=1)` | 文書ごとに可変個のトークンベクトル（ColBERT の埋め込みなど）を保持する MultiVector フィールド。[late interaction による再採点](#lateinteractionrescore)だけが読み取ります（Issue #1351）。ANN 索引は持たず、ベクトル検索の対象にはなりません。`distance` は `"cosine"`（デフォルト。書き込み時にベクトルを L2 正規化）か `"dot_product"` のどちらかで、`dimension` は 0 より大きい必要があります。どちらもこのメソッドの呼び出し時に検査し、不正なら `ValueError` を送出します。`storage` はトークンベクトルのディスク上の要素種別を指定します — `"f32"`（デフォルト、正確）、`"f16"`（2倍小さい）、`"int8"`（約4倍小さいが非可逆圧縮）、`"binary"`（32倍小さい、要素あたり 1 bit。`"cosine"` が必要）のいずれかで、認識できない値や `"dot_product"` との `"binary"` も `ValueError` を送出します。`pool_factor` は、インデックス時に似たトークンベクトルを平均して、各文書のトークンベクトルを約 `1 / pool_factor` に減らします（デフォルトの `1` はすべて保存、`0` は `ValueError`）。[Token pooling](../concepts/indexing/vector_indexing.md#token-pooling) を参照。`embedder` にはトークン単位のエンベダー（`"candle_colbert"`。[エンベダータイプ](#エンベダータイプ)を参照）の名前を指定し、テキストの値と再採点のテキストクエリを埋め込みます。文書はこのフィールドに float のリストのリスト（[フィールド値の型マッピング](#フィールド値の型マッピング)を参照）か、`embedder` がある場合はテキストを与えます。トークンベクトルはベクトルストアにだけ保持されるため、`get_documents` や検索結果には含まれません。詳細は [MultiVector フィールド](../concepts/schema_and_fields.md#multivector-フィールド)を参照。 |

**ベクトル量子化とリランクストレージ**（HNSW フィールド。`quantizer` は Flat・IVF フィールドでも指定可）:

- `quantizer` — `"scalar_8bit"`（デフォルト、4 倍圧縮）、`"float16"`（IEEE 754 半精度、2 倍圧縮、学習不要。Issue #623）、または高圧縮率の `"product_quantization"`。Product quantization では `subvector_count`（`dimension` を割り切れる値）が必須です。`add_flat_field` と `add_ivf_field` が受け付けるのは `"scalar_8bit"` と `"float16"` です。`"product_quantization"` は HNSW 専用で、これらのメソッドでは `ValueError` を送出します。
- `rerank_storage` — `"f32"` を指定すると完全精度の `*.hnsw.f32` サイドカーを書き出し、厳密な Stage-2 リランクを有効化します。省略すると int8 のみのセグメントを維持します。
- `pq_codebook_path` — 共有 PQ codebook のストレージ相対ファイル名（Issue #631）。`laurus train pq-codebook` CLI コマンドで一度だけ学習します。`quantizer="product_quantization"` との組み合わせでのみ意味を持ち、以後の commit は segment ごとの k-means 再学習の代わりに学習済み codebook で encode します。省略すると segment ごとの学習を維持します。

上記のどの `add_*_field` メソッドも、`name` が `_`（`_id` を除く）で始まる場合と、`:` を含む場合は `ValueError` を送出し、フィールドを追加しない。`from_toml` / `from_toml_file` で読み込むスキーマは引き続きそのようなフィールドを受け付けるため、永続化済みのスキーマは読み込めるが、そのスキーマから新しい `Index` を作成すると `ValueError` になる。`:` を含むフィールド名をスキーマかセグメントに持つ既存のインデックスを開くときも、`ValueError` になる。詳細は[フィールド命名規則](../laurus-cli/schema_format.md#フィールド命名規則)を参照。

### その他のメソッド

| メソッド | 説明 |
| :--- | :--- |
| `add_embedder(name, config)` | 名前付きエンベダー定義を登録します。`config` は `"type"` キーを持つ辞書で（下記参照）、スキーマ TOML の `[embedders]` テーブルと同じ規則で読み取ります。`config` が辞書でない場合、`"type"` が無いか未知の場合、必須キーが無い場合は `ValueError`（`invalid embedder config: ...`）を送出します。 |
| `add_analyzer(name, tokenizer, *, char_filters=None, token_filters=None)` | カスタムアナライザ定義を登録します。`tokenizer` は必須、`char_filters`/`token_filters` は省略可能な辞書のリストです。各辞書はスキーマ TOML/JSON 形式と同じ `{"type": "..."}` 形式です（下記参照）。組み込みアナライザ用に予約された名前（`standard`、`keyword`、`english`、`simple`、`noop`）は `ValueError` になり、その名前を定義したスキーマ（`from_toml` で読み込んだものなど）から新しい `Index` を作る場合も同じです。正規表現の妥当性など意味的な検証は、このメソッド呼び出し時点ではなく `Index` 構築時に行われます。 |
| `analyzer_names()` | `add_analyzer` で登録された、または TOML から読み込まれたカスタムアナライザの名前一覧を返します。 |
| `Schema.from_toml(toml_str)` *(静的メソッド)* | `laurus-cli create index --schema` と同じ形式の TOML 文字列からスキーマを読み込みます。 |
| `Schema.from_toml_file(path)` *(静的メソッド)* | TOML ファイルからスキーマを読み込みます（`path` は `str` または `os.PathLike` を受け付けます）。 |
| `to_toml()` | このスキーマを `laurus-cli` と同じ形式の TOML 文字列にシリアライズします。 |
| `to_toml_file(path)` | このスキーマを TOML ファイルに書き込みます。 |
| `set_default_fields(fields)` | デフォルト検索フィールドを設定（文字列のリスト）。 |
| `set_dynamic_field_policy(policy)` | 未宣言フィールドの扱いを設定。`policy` は `"strict"` / `"dynamic"`（デフォルト）/ `"ignore"`。詳細は下記を参照。 |
| `dynamic_field_policy()` | 現在のポリシーを小文字の文字列で返す。 |
| `field_names()` | 全フィールド名を返す。 |

スキーマのフォーマットが宣言していないキーは、黙ってデフォルト値のままにされるのではなく、キーを名指しする `ValueError` になります（Issue #1700）。`add_analyzer` のコンポーネント（`{"type": "lowercase", "words": ["the"]}` のように、引数を取らないコンポーネントも同じ）、`add_embedder` の `config`、`add_text_field` の `analyzer` の dict、`from_toml` / `from_toml_file` の TOML が対象で、エラーは ``invalid tokenizer: unknown field `gap` ...`` のようになります。`analyzer` の dict はスキーマの TOML と同じ読み方をするので、数値の `mode` のように型の違う値も `ValueError` になります（以前は `TypeError` でした）。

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

`"candle_colbert"` はトークン単位のエンベダーです。トークンごとに 1 本のベクトルを生成し、MultiVector フィールド（`add_multi_vector_field`）でだけ使えます。省略可能なキーとして `"revision"`（モデルリポジトリのブランチ・タグ・コミット）、`"query_maxlen"`、`"doc_maxlen"` も受け付けます。各キーのデフォルトは [スキーマフォーマットリファレンス → エンベダー](../laurus-cli/schema_format.md#エンベダー) を参照してください。

```python
schema = laurus.Schema()
schema.add_text_field("body")
schema.add_embedder("colbert", {"type": "candle_colbert", "model": "colbert-ir/colbertv2.0"})
schema.add_multi_vector_field("body_colbert", dimension=128, embedder="colbert")
```

### アナライザコンポーネント

`add_analyzer(name, tokenizer, *, char_filters=None, token_filters=None)` と
`[analyzers.<name>]` TOML セクションで使用します。`tokenizer` は単一の辞書、
`char_filters`/`token_filters` は辞書のリストで、リストの順序どおりに適用されます。

各コンポーネントの説明を含む正規のリファレンスは [スキーマフォーマットリファレンス → アナライザ](../laurus-cli/schema_format.md#アナライザ) を参照してください。

**トークナイザ**（`tokenizer`、必ず1つ）:

| `"type"` | 必須キー | 省略可能キー |
| :--- | :--- | :--- |
| `"whitespace"` | -- | -- |
| `"unicode_word"` | -- | -- |
| `"regex"` | -- | `"pattern"`（デフォルト `\w+`）、`"gaps"`（デフォルト `false`） |
| `"ngram"` | `"min_gram"`、`"max_gram"` | -- |
| `"lindera"` | `"mode"`、`"dict"` | `"user_dict"`、`"reading"` |
| `"whole"` | -- | -- |

**文字フィルタ**（`char_filters`、トークン化前の生テキストに適用）:

| `"type"` | 必須キー | 省略可能キー |
| :--- | :--- | :--- |
| `"unicode_normalization"` | `"form"`（`"nfc"`/`"nfd"`/`"nfkc"`/`"nfkd"`） | -- |
| `"pattern_replace"` | `"pattern"`、`"replacement"` | -- |
| `"mapping"` | `"mapping"`（文字列置換の辞書） | -- |
| `"japanese_iteration_mark"` | -- | `"kanji"`（デフォルト `true`）、`"kana"`（デフォルト `true`） |

**トークンフィルタ**（`token_filters`、トークン化後のトークン列に適用）:

| `"type"` | 必須キー | 省略可能キー |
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

```python
schema = laurus.Schema()
schema.add_analyzer(
    "ja_ipadic",
    {"type": "lindera", "mode": "normal", "dict": "/var/lib/lindera/ipadic"},
    char_filters=[
        {"type": "unicode_normalization", "form": "nfkc"},
        {"type": "japanese_iteration_mark"},
    ],
    token_filters=[{"type": "lowercase"}],
)
schema.add_text_field("title", analyzer="ja_ipadic")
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

```python
TermQuery(field: str, term: str)
```

指定フィールドに完全一致する語句を含むドキュメントを検索します。

### PhraseQuery

```python
PhraseQuery(field: str, terms: list[str])
```

指定した語句が順序どおりに含まれるドキュメントを検索します。

### FuzzyQuery

```python
FuzzyQuery(field: str, term: str, *, max_edits: int = 2)
```

編集距離が `max_edits` 以内の近似一致を検索します。`max_edits` はキーワード専用引数です。

### WildcardQuery

```python
WildcardQuery(field: str, pattern: str)
```

ワイルドカードパターン検索。`*` は任意の文字列、`?` は任意の1文字に、改行も含めて一致します。バックスラッシュは次の1文字をそのままの文字にするので、`r"te\*"` は `te*` に一致します。

### NumericRangeQuery

```python
NumericRangeQuery(field: str, *, min: int | float | None = None, max: int | float | None = None)
```

`[min, max]` の範囲内の数値を検索します。開いた境界には `None` を指定する
（または省略する）と開放されます。`min` と `max` はキーワード専用引数です。
数値型（整数または浮動小数点）は `min`/`max` の Python 型から推論されます。
境界は数として比べるので、`max=float("inf")` は `max=None` と同じ文書に
一致します。`float("nan")` の境界はどの値にも一致しないので、検索が
`ValueError` を送出します。範囲の型の数として読めない境界（数と並べた
`str` や、符号付き 64 ビット整数に収まらない `int` など）は、クエリを
作る時点で `ValueError` を送出します。

### DateTimeRangeQuery

```python
DateTimeRangeQuery(
    field: str, *,
    min: str | datetime.datetime | datetime.date | None = None,
    max: str | datetime.datetime | datetime.date | None = None,
)
```

`[min, max]` の範囲内（両端を含む）の `DateTime` 値を検索します。開いた境界には
`None` を指定する（または省略する）と開放されます。`min` と `max` はキーワード
専用引数です。境界は Query DSL が受け付ける任意の形式の `str` リテラル（RFC 3339 の
`"2024-01-01T09:00:00+09:00"`（UTC に正規化）、オフセットなしの
`"YYYY-MM-DDTHH:MM:SS[.fff]"`（UTC）、`"YYYY-MM-DD"`（その日の 0 時 UTC））、
または `datetime.datetime` / `datetime.date`（`isoformat()` で変換。naive な
`datetime` は UTC として扱われます）です。不正な境界は構築時に `ValueError` を
送出します。クエリオブジェクトを受け付ける場所（`Index.search`、`BooleanQuery`、
`SearchRequest`）ならどこでも使用できます。例:
`index.search(laurus.DateTimeRangeQuery("created_at", min="2024-01-01", max="2024-12-31"))`

### GeoDistanceQuery

```python
GeoDistanceQuery.within_radius(
    field: str, lat: float, lon: float, distance_m: float,
)
```

地理的距離検索（半径指定）。指定した地点から `distance_m` メートル以内の
`(lat, lon)` 座標を持つドキュメントを返します。

### GeoBoundingBoxQuery

```python
GeoBoundingBoxQuery.within_bounding_box(
    field: str,
    min_lat: float, min_lon: float,
    max_lat: float, max_lon: float,
)
```

地理的範囲（バウンディングボックス）検索。軸並行 `[min_lat, max_lat] ×
[min_lon, max_lon]` 内の `(lat, lon)` 座標を持つドキュメントを返します。

`min_lon > max_lon` のときは、ボックスが日付変更線（±180°）をまたぎます。`min_lon` から東へ、
±180° を通って `max_lon` までの範囲です（GeoJSON、RFC 7946 と同じ規約）。端がちょうど
±180° のときは、もう一方の符号で保存された点にもマッチします。

### GeoNearestQuery

```python
GeoNearestQuery.k_nearest(
    field: str, lat: float, lon: float, k: int,
    *,
    max_radius_m: float | None = None,
)
```

`Geo` フィールドへの k 最近傍検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_nearest` と同じです（Issue #2142）。`(lat, lon)` に最も近い `k` 件を返します。
Boolean クエリでほかの句と並べると、それらの句に合うドキュメントの中から選びます
（[どの句が効くか](../concepts/search/lexical_search.md#geonearestquery)）。
`max_radius_m` メートルより遠いドキュメントは返しません。`d` メートル離れた
ドキュメントの点数は `1 / (1 + d / 1000)` です。

緯度か経度が範囲外のときは、クエリを作る時点で `ValueError` を送出します。

```python
# 東京駅に近いカフェ 10 件。5 km より遠いものは含まない
q = laurus.BooleanQuery()
q.must(laurus.TermQuery("category", "cafe"))
q.must(laurus.GeoNearestQuery.k_nearest(
    "location", 35.6812, 139.7671, 10, max_radius_m=5_000.0,
))
results = index.search(q, limit=10).results
```

### GeoPolygonQuery

```python
GeoPolygonQuery.within_polygon(
    field: str,
    exterior: list[dict],
    holes: list[list[dict]] | None = None,
)
```

`Geo` フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_polygon` と同じです。外周の中にあり、どの穴の中にもない点を持つドキュメントを
返します。外周の上の点はマッチし、穴の辺の上の点はマッチしません。どの一致も点数は
1.0 です。

頂点は、ほかのバインディングと同じく鍵付きで、鍵 `"lat"` と `"lon"` を持つ dict です。
`(lat, lon)` の tuple は頂点として受け付けません。環は、最後の頂点が最初の頂点と違えば閉じられます。辺は 2 つの
頂点の間の近いほう（経度の差が 180° 以下のほう）を通るので、多角形は日付変更線を
またげます。

頂点が点でない、環の異なる頂点が 3 つ未満、緯度か経度が範囲外、経度の差がちょうど
180° の辺がある、環が極を囲む、のどれかのときは、クエリを作る時点で `ValueError` を
送出します。

```python
q = laurus.GeoPolygonQuery.within_polygon(
    "location",
    [{"lat": 35.0, "lon": 139.0}, {"lat": 35.0, "lon": 140.0},
     {"lat": 36.0, "lon": 140.0}, {"lat": 36.0, "lon": 139.0}],
    holes=[[{"lat": 35.4, "lon": 139.4}, {"lat": 35.4, "lon": 139.6},
            {"lat": 35.6, "lon": 139.6}, {"lat": 35.6, "lon": 139.4}]],
)
results = index.search(q, limit=10).results
```

### GeoPolylineQuery

```python
GeoPolylineQuery.within_distance(
    field: str, vertices: list[dict], distance_m: float,
)
```

`Geo` フィールドへの、折れ線からの距離の検索で、[クエリ DSL](../concepts/query_dsl.md)
の `geo_polyline` と同じです。折れ線から `distance_m` メートル以内の点を持つドキュ
メントを返します。距離は `GeoDistanceQuery` と同じく地表の距離（半径 6,371,000 m）
です。各辺は 2 つの頂点の間の短いほうの大円の弧で、頂点が 1 つなら点です。点数は、
最も近い点の距離を `d` として `1 - d / distance_m` です。

頂点の書き方は `GeoPolygonQuery` と同じです。頂点が点でない、頂点がない、緯度か経度が
範囲外、対蹠点（とそこから約 640 m 以内の点）を結ぶ辺がある、のどれかのときは、
クエリを作る時点で `ValueError` を送出します。対蹠点を結ぶ辺には、間に頂点を置いて
ください。

```python
q = laurus.GeoPolylineQuery.within_distance(
    "location",
    [{"lat": 35.68, "lon": 139.76}, {"lat": 35.71, "lon": 139.81}],
    1000.0,
)
```

### Geo3dDistanceQuery

```python
Geo3dDistanceQuery.within_sphere(
    field: str, x: float, y: float, z: float, distance_m: float,
)
```

3D ECEF 座標フィールドへの球距離検索。中心 `(x, y, z)` から `distance_m` メートル以内
の座標を持つドキュメントを返します。ECEF の理論については
[Geo3d の概念](../concepts/geo3d.md) を参照。

### Geo3dBoundingBoxQuery

```python
Geo3dBoundingBoxQuery.within_box(
    field: str,
    min_x: float, min_y: float, min_z: float,
    max_x: float, max_y: float, max_z: float,
)
```

軸並行 3D 範囲（AABB）検索。`[min_x, max_x] × [min_y, max_y] × [min_z, max_z]` 内
にある ECEF 座標を持つドキュメントを返します。

### Geo3dNearestQuery

```python
Geo3dNearestQuery.k_nearest(
    field: str,
    x: float, y: float, z: float,
    k: int,
    *,
    max_radius_m: float | None = None,
)
```

3D ECEF 座標フィールドへの k 最近傍検索。`(x, y, z)` に最も近い `k` 件を返します。
Boolean クエリでほかの句と並べると、それらの句に合うドキュメントの中から選びます
（[どの句が効くか](../concepts/search/lexical_search.md#geonearestquery)）。
`max_radius_m` メートルより遠いドキュメントは返しません。

### Geo3dPolylineQuery

```python
Geo3dPolylineQuery.within_distance(
    field: str, vertices: list[dict], distance_m: float,
)
```

3D ECEF 座標フィールドへの、折れ線からの距離の検索で、
[クエリ DSL](../concepts/query_dsl.md) の `geo3d_polyline` と同じです。折れ線から
`distance_m` メートル以内の点を持つドキュメントを返します。各辺は 2 つの頂点を結ぶ
線分で、地表の下を通る弦です（[Geo3d の概念](../concepts/geo3d.md) を参照）。頂点が
1 つなら点です。点数は、最も近い点の距離を `d` として `1 - d / distance_m` です。

頂点は、鍵 `"x"`・`"y"`・`"z"`（メートル）を持つ dict です。`(x, y, z)` の tuple は
頂点として受け付けません。頂点が点でない、頂点がない、座標が有限でない、の
どれかのときは、クエリを作る時点で `ValueError` を送出します。

```python
q = laurus.Geo3dPolylineQuery.within_distance(
    "position",
    [{"x": -3955182.0, "y": 3350553.0, "z": 3700276.0},
     {"x": -3961178.0, "y": 3346187.0, "z": 3702490.0}],
    500.0,
)
```

### Geo3dPolygonQuery

```python
Geo3dPolygonQuery.within_polygon(
    field: str,
    exterior: list[dict],
    holes: list[list[dict]] | None = None,
)
```

3D ECEF 座標フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo3d_polygon` と同じです。地球の中心から見た点の方向が、外周の中にあり、どの穴の
中にもないドキュメントを、高さによらず返します。外周の上の点はマッチし、穴の辺の上の
点はマッチしません。各辺は中心と 2 つの頂点を通る平面なので、多角形は日付変更線を
またげ、極を囲めます（[Geo3d の概念](../concepts/geo3d.md) を参照）。どの一致も点数は
1.0 です。

頂点は、鍵 `"x"`・`"y"`・`"z"`（メートル）を持つ dict です。`(x, y, z)` の tuple は
頂点として受け付けません。環は、最後の頂点が最初の頂点と違えば閉じられます。多角形は
半球に収まる必要があります。頂点が点でない、座標が有限でない、頂点が中心にある、環の
頂点の中心から見た異なる方向が 3 つ未満、多角形が半球に収まらない、のどれかのときは、
クエリを作る時点で `ValueError` を送出します。

```python
q = laurus.Geo3dPolygonQuery.within_polygon(
    "position",
    [{"x": -3947453.0, "y": 3431469.0, "z": 3637867.0},
     {"x": -4006739.0, "y": 3362054.0, "z": 3637867.0},
     {"x": -3957385.0, "y": 3320640.0, "z": 3728192.0},
     {"x": -3898829.0, "y": 3389200.0, "z": 3728192.0}],
)
results = index.search(q, limit=10).results
```

### BooleanQuery

```python
bq = BooleanQuery()
bq.must(query)
bq.should(query)
bq.must_not(query)
```

複合ブールクエリ。引数なしでコンストラクタを呼び出し、`must` / `should` /
`must_not` メソッドで節を一つずつ追加します。各メソッドは任意のクエリ
オブジェクト（ネストされた `BooleanQuery` も含む）を受け付けます。

`must` 節はすべて一致する必要があり、`must_not` 節は一致してはなりません。
`should` 節はスコアリングに寄与し、`must` 節が無い場合は少なくとも1つが
一致する必要があります。

### SpanQuery

```python
# 単一語句
SpanQuery.term(field: str, term: str)

# Near: slop 位置以内の語句
SpanQuery.near(field: str, terms: list[str], *, slop: int = 0, ordered: bool = True)

# ネストされた SpanQuery 句を使った Near
SpanQuery.near_spans(field: str, clauses: list[SpanQuery], *, slop: int = 0, ordered: bool = True)

# Containing: big スパンが little スパンを含む
SpanQuery.containing(field: str, big: SpanQuery, little: SpanQuery)

# Within: 最大距離での include スパンと exclude スパン
SpanQuery.within(field: str, include: SpanQuery, exclude: SpanQuery, distance: int)
```

位置・近接スパンクエリ。静的ファクトリメソッドで構築します。`near` は語句
文字列のリストを受け取り、`near_spans` はネスト式のために `SpanQuery`
オブジェクトのリストを受け取ります。`slop` と `ordered` はキーワード専用
引数です。

### VectorQuery

```python
VectorQuery(field: str, vector: list[float])
```

事前計算済みエンベディングベクトルを使った近似最近傍検索を行います。`vector` の成分はすべて有限で、32 ビットの浮動小数点数に収まる値でなければならず、それ以外では検索が `ValueError` を送出します（Issue #1573）。長さはフィールドの次元と同じでなければならず、違えば、インデックスの中身によらず検索が `ValueError` を送出します（Issue #1575）。

### VectorTextQuery

```python
VectorTextQuery(field: str, text: str)
```

クエリ時に `text` をエンベディングに変換してベクトル検索を行います。インデックスにエンベダーの設定が必要です。

---

## SearchRequest

高度な制御が必要な場合の完全なリクエストクラスです。

```python
class SearchRequest:
    def __init__(
        self,
        *,
        query=None,
        lexical_query=None,
        vector_query=None,
        filter_query=None,
        fusion=None,
        limit: int = 10,
        offset: int = 0,
        highlight=None,
        rescore: LateInteractionRescore | None = None,
        group_by: GroupBy | None = None,
        track_total_hits: int | bool | None = None,
        spell_correction: dict | None = None,
        sort_by: SortBy | None = None,
        distance: DistanceFrom | None = None,
    ) -> None: ...
```

| パラメータ | 説明 |
| :--- | :--- |
| `query` | DSL 文字列または単一クエリオブジェクト。DSL 文字列は `vector_query` と組み合わせられます。両方で検索し、`vector_query` は DSL のベクトル部分に加わります（融合は `fusion`、デフォルトは `RRF(k=60)`）。それ以外で `lexical_query` / `vector_query` と組み合わせると `ValueError` になります（Issue #1372）。Lexical の句は DSL に書くか、クエリオブジェクトを `lexical_query` / `vector_query` として渡してください。クエリオブジェクトは `lexical_query` と同じく検証されます。 |
| `lexical_query` | 明示的なハイブリッド検索の Lexical コンポーネント。読めるのはスキーマの lexical フィールドと `_id` だけで、それ以外のフィールド（typo やベクトルフィールドなど）は `ValueError` を送出します（Issue #1635）。 |
| `vector_query` | 明示的なハイブリッド検索の Vector コンポーネント。 |
| `filter_query` | スコアリング後に適用する Lexical フィルター。読めるのはスキーマの lexical フィールドと `_id` だけで、それ以外のフィールド（typo やベクトルフィールドなど）は `ValueError` を送出します（Issue #1635）。 |
| `fusion` | フュージョンアルゴリズム（`RRF` または `WeightedSum`）。両コンポーネント指定時のデフォルトは `RRF(k=60)`。それ以外を渡すと `TypeError`（`fusion must be a laurus.RRF or a laurus.WeightedSum`）を送出します（Issue #1555）。 |
| `limit` | 最大結果件数（デフォルト 10）。 |
| `offset` | ページネーションオフセット（デフォルト 0）。 |
| `highlight` | `Index.search` の `highlight` パラメータと同じリストまたは辞書の形式（Issue #1134）。[ハイライト](#ハイライト)を参照。 |
| `rescore` | このリクエストの上位の結果に適用する [`LateInteractionRescore`](#lateinteractionrescore)（Issue #1351）。どのクエリの形を指定した場合でも適用されます。`SearchRequest` を渡すと `Index.search` の `rescore` キーワードは無視され、こちらが使われます。 |
| `group_by` | このリクエストの結果をグループ化する [`GroupBy`](#groupby)（Issue #1297）。`SearchRequest` を渡すと `Index.search` と `Index.search_batch` の `group_by` キーワードは無視され、こちらが使われます。 |
| `track_total_hits` | レスポンスの `total_hits` のために数える一致の数（Issue #1472）。`Index.search` と同じように読みます（[総ヒット数](#総ヒット数)を参照）。`SearchRequest` を渡すと `Index.search` と `Index.search_batch` の `track_total_hits` キーワードは無視され、こちらが使われます。ほかの型の値は、リクエストを作るときに `TypeError` か `ValueError` になります。 |
| `spell_correction` | DSL 文字列の `query` のスペルを修正します（Issue #1960）。`Index.search` と同じように読みます（[スペル修正](#スペル修正)を参照）。`SearchRequest` を渡すと `Index.search` と `Index.search_batch` の `spell_correction` キーワードは無視され、こちらが使われます。読めない辞書は、リクエストを作るときに例外を送出します。 |
| `sort_by` | このリクエストの結果を並べる [`SortBy`](#sortby)（Issue #2143）。`SearchRequest` を渡すと `Index.search` と `Index.search_batch` の `sort_by` キーワードは無視され、こちらが使われます。 |
| `distance` | 各結果のある点からの距離を返す [`DistanceFrom`](#distancefrom)（Issue #2143）。`SearchRequest` を渡すと `Index.search` と `Index.search_batch` の `distance` キーワードは無視され、こちらが使われます。 |

---

## LateInteractionRescore

検索の上位の結果を late interaction（ColBERT の MaxSim）で再採点します（Issue #1351）。`Index.search` または `SearchRequest` の `rescore=` に渡します。

```python
class LateInteractionRescore:
    def __init__(
        self,
        field: str,
        query: str | list[list[float]],
        *,
        window_size: int | None = None,
    ) -> None: ...

    @property
    def window_size(self) -> int: ...
```

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `str` | -- | MultiVector フィールド（`add_multi_vector_field` を参照）。 |
| `query` | `str \| list[list[float]]` | -- | クエリのテキスト、またはクエリのトークンベクトル。テキストはフィールドのトークン単位のエンベダー（`"candle_colbert"`）が埋め込みます。トークンベクトルは、文書のトークンベクトルと同じモデルで計算したものを渡します。ベクトルの要素には整数も使えます。 |
| `window_size` | `int \| None` | `None`（100） | 再採点する 1 段目の上位の結果の件数。`1..=10,000`。キーワード専用引数です。 |

`window_size` プロパティは、再採点で使う window の件数を返します（省略時は `100`）。

1 段目（lexical・vector・ハイブリッド）の上位 `window_size` 件を、フィールドに対する MaxSim の降順に並べ替えます。再採点した結果の `score` は MaxSim の値です。フィールドにトークンベクトルを持たない window 内の結果は 1 段目の順で続き、window の外の結果は 1 段目の順とスコアのまま最後に続きます。`offset` と `limit` は、この再採点済みの順位から切り出されます。並び順・類似度・コストの詳細は [ベクトル検索 → Late Interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore) を参照してください。

**エラー**:

- `query` が `str` でもリストのリストでもない場合、またはトークンベクトルに `bool` か `str` が含まれる場合は、構築時に `TypeError` を送出します。
- それ以外の不正な値は、`Index.search` が検索を始める前に検査し、`ValueError`（`Invalid argument: rescore: ...`）を送出します。対象は、`field` が MultiVector フィールドでない場合、クエリがフィールドの次元で有限値のベクトルを 1〜1,024 本持たない場合、`window_size` が `1..=10,000` の範囲外の場合、テキストのクエリが空かフィールドにトークン単位のエンベダーがない場合です。

```python
import laurus

schema = laurus.Schema()
schema.add_text_field("title")
schema.add_multi_vector_field("tokens", dimension=2, distance="dot_product")

index = laurus.Index(schema=schema)
index.put_document("a", {"title": "rust", "tokens": [[0.1, 0.0]]})
index.put_document("b", {"title": "rust language", "tokens": [[0.9, 0.2]]})
index.commit()

rescore = laurus.LateInteractionRescore("tokens", [[1.0, 0.0], [0.0, 1.0]], window_size=50)
results = index.search("title:rust", rescore=rescore).results  # "b"（MaxSim 1.1）が "a"（0.1）より先

# 同じ再採点を SearchRequest で指定する（search_batch でも使える）
request = laurus.SearchRequest(query="title:rust", rescore=rescore, limit=5)
results = index.search(request).results
```

フィールドに `"candle_colbert"` のエンベダーがあれば、文書はフィールドにテキストを与えられ、クエリもテキストで渡せます: `laurus.LateInteractionRescore("body_colbert", "how do lifetimes work")`。

---

## GroupBy

検索結果をフィールドの値でグループ化し（Issue #1297）、1 つの文書の chunk がページを埋めないようにします。`Index.search`、`Index.search_batch`、`SearchRequest` の `group_by=` に渡します。

```python
class GroupBy:
    def __init__(self, field: str, *, group_size: int = 1) -> None: ...

    @property
    def field(self) -> str: ...
    @property
    def group_size(self) -> int: ...
```

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `str` | -- | `_id`（`add_document` で登録した chunk は元の文書の `_id` を共有します）、または単一値で、stored で、`doc_values` が有効（いずれも既定値）なテキスト・整数・浮動小数点数・真偽値・日時のフィールド。 |
| `group_size` | `int` | `1` | 各グループに残す hit の数。返す結果自身を含み、`1..=100`。キーワード専用引数です。 |

このとき、返る各 `SearchResult` はグループの最上位の hit です。`group_key` はグループが共有する値で、`inner_hits` にはグループの残りの hit が順位順に最大 `group_size - 1` 件入ります。`limit` と `offset` はグループの数を数えます。グループ化は、融合と再採点の後の最終的な順位に対して行い、lexical・vector・ハイブリッドのどの検索でも同じように動きます。並び順、候補の数、グループの hit が `group_size` 件に満たないことがある理由は、[検索結果のグループ化](../concepts/search/result_grouping.md) を参照してください。

**エラー**:

- `group_by` が `GroupBy` でない場合、`Index.search`、`Index.search_batch`、`SearchRequest` は `TypeError` を送出します。`group_size` が負の場合は、構築時に `OverflowError` を送出します。
- `Index.search` と `Index.search_batch` は、検索を始める前に次の値を検査し、`ValueError`（`Invalid argument: group_by: ...`）を送出します。対象は、`field` が未知のフィールド、対象外の型、複数値、stored でない、または `doc_values` がない場合、`group_size` が `1..=100` の範囲外の場合、`offset + limit` が 10,000 を超える場合です。

```python
import laurus

schema = laurus.Schema()
schema.add_text_field("body")

index = laurus.Index(schema=schema)
index.add_document("manual", {"body": "Lifetimes tie a reference to its owner."})
index.add_document("manual", {"body": "Elided lifetimes follow three rules."})
index.add_document("faq", {"body": "Why do lifetimes appear in signatures?"})
index.commit()

for result in index.search("body:lifetimes", group_by=laurus.GroupBy("_id", group_size=2)).results:
    print(result.group_key, [hit.document["body"] for hit in result.inner_hits])
# faq []
# manual ['Elided lifetimes follow three rules.']
```

---

## SortBy

検索結果を、スコアの代わりに、フィールドの値か、フィールドの点と基準点との距離の順に並べます（Issue #2143）。`Index.search`、`Index.search_batch`、`SearchRequest` に `sort_by=` で渡します。

```python
class SortBy:
    def __init__(self, field: str, *, order: str = "asc", center: dict | None = None) -> None: ...

    @property
    def field(self) -> str: ...
    @property
    def order(self) -> str: ...
    @property
    def center(self) -> dict | None: ...
```

| パラメータ | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | `str` | -- | `center` を渡さない場合は、`_id` か、点でもベクトルでもない stored のフィールド。渡す場合は、stored の `Geo` か `Geo3d` のフィールド。 |
| `order` | `str` | `"asc"` | `"asc"`（`center` を渡した場合は近い順）か `"desc"`。大文字と小文字は区別しません。キーワード専用。 |
| `center` | `dict \| None` | `None` | 距離を測る基準点。文書に書く形と同じで、`Geo` フィールドには `{"lat": ..., "lon": ...}`、`Geo3d` フィールドには `{"x": ..., "y": ..., "z": ...}`。キーワード専用。 |

フィールドの値の無い文書は、昇順でも降順でも最後になります。

`center` を渡すと、各 `SearchResult` は `distance` に距離をメートルで持ちます。複数の点を持つ文書は、最も近い点で測ります。点の無い文書は、昇順でも降順でも最後になり、距離を持ちません。ベクトルのクエリを含む検索は、スコアの順に並ぶので、並べ替えられません。距離の測り方と、[`GeoNearestQuery`](#geonearestquery) のほうが向く場合は、[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)を参照してください。

**エラー**:

- 作るときに、`order` がほかの値の場合と、`center` のキーが足りない、範囲の外、または座標が数でない場合は `ValueError`、`center` が辞書でない場合は `TypeError` を送出します。
- `sort_by` が `SortBy` でない場合、`Index.search`、`Index.search_batch`、`SearchRequest` は `TypeError` を送出します。
- `Index.search` と `Index.search_batch` は、検索を始める前に次の場合を検査し、`ValueError`（`Invalid argument: sort_by: ...`）を送出します。`field` が存在しないか stored でない、点のフィールドなのに `center` が無い、`center` の種類と合わない、検索がベクトルのクエリを含む。

```python
import laurus

schema = laurus.Schema()
schema.add_text_field("category")
schema.add_integer_field("opened")
schema.add_geo_field("location")

index = laurus.Index(schema=schema)
index.put_document("ginza", {"category": "cafe", "opened": 2023, "location": {"lat": 35.6717, "lon": 139.765}})
index.put_document("ueno", {"category": "cafe", "opened": 2019, "location": {"lat": 35.7141, "lon": 139.7774}})
index.put_document("online", {"category": "cafe", "opened": 2021})
index.put_document("marunouchi", {"category": "cafe", "opened": 2015, "location": {"lat": 35.682, "lon": 139.765}})
index.commit()

# 東京駅に近い順。
tokyo_station = {"lat": 35.6812, "lon": 139.7671}
nearest = laurus.SortBy("location", center=tokyo_station)
for result in index.search("category:cafe", sort_by=nearest).results:
    print(result.id, result.distance)
# marunouchi 209.49688969506573
# ginza 1073.2472049841074
# ueno 3774.7006110803723
# online None

# 新しい順。
newest = laurus.SortBy("opened", order="desc")
print([result.id for result in index.search("category:cafe", sort_by=newest).results])
# ['ginza', 'online', 'ueno', 'marunouchi']
```

---

## DistanceFrom

検索結果のそれぞれについて、フィールドの点と基準点との距離を、メートルで `SearchResult.distance` に返します（Issue #2143）。結果の順は変えません。ベクトルのクエリを含む検索を含め、どの検索でも使えます。`Index.search`、`Index.search_batch`、`SearchRequest` に `distance=` で渡します。

```python
class DistanceFrom:
    def __init__(self, field: str, center: dict) -> None: ...

    @property
    def field(self) -> str: ...
    @property
    def center(self) -> dict: ...
```

`field` は stored の `Geo` か `Geo3d` のフィールドです。`center` は [`SortBy`](#sortby) と同じ形の点で、エラーも同じです。`center` を渡した `SortBy` は、`DistanceFrom` が無くても距離を返します。両方を渡すと、結果は `DistanceFrom` で求めた距離を持ちます。

```python
# SortBy の例のインデックス。結果はスコアの順のまま。
from_station = laurus.DistanceFrom("location", tokyo_station)
for result in index.search("category:cafe", limit=2, distance=from_station).results:
    print(result.id, result.distance)
# ginza 1073.2472049841074
# ueno 3774.7006110803723
```

---

## SearchResponse

`Index.search()` が返すクラスです。`Index.search_batch()` は、クエリごとにこれを返します（Issue #1472）。

```python
class SearchResponse:
    results: list[SearchResult]    # 結果のページ
    total_hits: TotalHits | None   # track_total_hits を指定したときの総ヒット数
    spell_correction: SpellCorrectionResult | None  # spell_correction を指定したときの修正の結果
```

`repr` は `SearchResponse(results=2, total_hits=TotalHits(value=3, relation='gte'))` です。

### SpellCorrectionResult

検索のスペル修正の結果です（Issue #1960）。検索が修正を求めたとき、`SearchResponse.spell_correction` に入ります。

```python
class SpellCorrectionResult:
    suggestions: list[dict]  # 調べた各語。suggest() のトークンの形で、クエリの中の順
    collations: list[dict]   # 文書を見つけた collation。よい順に、max_collations 個まで
    replaced: bool           # レスポンスの結果と件数が、最初の collation のものか
```

各 collation は辞書 `{"query": str, "total_hits": TotalHits | None, "corrections": [{"token", "start_offset", "end_offset", "word"}]}` です。修正したクエリ文字列、`track_total_hits` の求めに従って数えた総ヒット数（総数を求めないときは `None`）、置き換えた各語（クエリ文字列の中のバイトの位置と、置き換えた候補）を持ちます（Issue #1991）。検索で十分な文書が見つかり、候補を求めなかったときは、`suggestions` は空です。`collations` は、候補を求めなかったとき、または試したどの collation も文書を見つけなかったときに空です。`repr` は `SpellCorrectionResult(suggestions=2, collations=1, replaced=True)` です。[スペル修正](#スペル修正)と[結果](../laurus/spelling_correction.md#結果)を参照してください。

### TotalHits

```python
class TotalHits:
    value: int     # 数えた一致する文書の数
    relation: str  # value が正確な数なら "eq"、下限なら "gte"
```

relation は、HTTP gateway・MCP・CLI と同じ値です。[総ヒット数](#総ヒット数)を参照してください。

---

## SearchResult

検索の 1 件の結果で、`SearchResponse.results` の要素です。

```python
class SearchResult:
    id: str          # 外部ドキュメント識別子
    score: float     # 関連性スコア
    document: dict | None  # 取得されたフィールド値。stored=False の場合は None
    highlights: dict[str, list[str]]  # 要求したフィールドごとのハイライト済みフラグメント
    group_key: str | int | float | bool | None  # group_by を指定した場合、グループの値
    inner_hits: list[SearchResult]  # group_by を指定した場合、グループの残りの hit
    distance: float | None  # distance か、center のある sort_by を指定した場合、距離（メートル）
```

`highlights` は `highlight` で指定した各フィールドをハイライト済みフラグメント（最も良いものが先頭）にマッピングします。ハイライトされなかったフィールドは辞書に現れず、`highlight` を要求しなかった場合 `highlights` は `{}` になります。詳細は[ハイライト](#ハイライト)を参照してください。

`rescore` を指定した場合、再採点した結果の `score` は MaxSim の値になり、再採点の window の外の結果は 1 段目のスコアのままです。詳細は [LateInteractionRescore](#lateinteractionrescore) を参照してください。

`group_by` を指定した場合、`group_key` は結果のグループが共有する値です（日時の値は RFC 3339 の文字列、値を持たない hit では `None`）。`inner_hits` にはグループの残りの hit が順位順に入り、それぞれ同じ `group_key` を持ち、自身の inner hits は持ちません。グループ化しない検索では、`group_key` は `None`、`inner_hits` は空です。詳細は [GroupBy](#groupby) を参照してください。

`distance` か、`center` のある `sort_by` を指定した場合、`distance` は文書の最も近い点と基準点との距離（メートル）です。グループの inner hits も持ちます。点の無い文書と、どちらも指定しなかった検索では `None` です。詳細は [DistanceFrom](#distancefrom) と [SortBy](#sortby) を参照してください。

---

## フュージョンアルゴリズム

### RRF

```python
RRF(k: float = 60.0)
```

逆順位フュージョン（Reciprocal Rank Fusion）。Lexical と Vector の結果リストを順位位置によってマージします。`k` は平滑化定数で、値が大きいほど上位ランクの影響が小さくなります。`k` は有限で 0 以上でなければならず、それ以外の値では検索が `ValueError` を送出します（Issue #1540）。

### WeightedSum

```python
WeightedSum(lexical_weight: float = 0.5, vector_weight: float = 0.5)
```

両スコアリストをそれぞれ正規化した後、`lexical_weight * lexical_score + vector_weight * vector_score` として結合します。各重みは `[0.0, 1.0]` の範囲で、少なくとも一方が 0 より大きくなければなりません。それ以外の重みは丸めずに、検索が `ValueError` を送出します（Issue #1540）。

---

## テキスト解析

### SynonymDictionary

```python
class SynonymDictionary:
    def __init__(self) -> None: ...
    def add_synonym_group(self, synonyms: list[str]) -> None: ...
```

### WhitespaceTokenizer

```python
class WhitespaceTokenizer:
    def __init__(self) -> None: ...
    def tokenize(self, text: str) -> list[Token]: ...
```

### SynonymGraphFilter

```python
class SynonymGraphFilter:
    def __init__(
        self,
        dictionary: SynonymDictionary,
        keep_original: bool = True,
        boost: float = 1.0,
    ) -> None: ...
    def apply(self, tokens: list[Token]) -> list[Token]: ...
```

`boost` は同義語ごとの重みで、同義語の最初の語のトークンに付きます。複数語の同義語のほかの語は `1` のままです。デフォルトの `1.0` では同義語に重みを付けません。

### Token

```python
class Token:
    text: str
    position: int
    start_offset: int
    end_offset: int
    boost: float
    stopped: bool
    position_increment: int
    position_length: int
    token_type: str | None
```

`start_offset` と `end_offset` は、元テキストの UTF-8 バイトオフセットです。非 ASCII のテキストでは `str` の添字と一致しないため、エンコードしたバイト列を切り出します: `text.encode()[tok.start_offset:tok.end_offset].decode()`。

`token_type` は `"alphanum"`、`"num"`、`"cjk"`、`"katakana"`、`"hiragana"`、`"hangul"`、`"punctuation"`、`"whitespace"`、`"synonym"`、`"email"`、`"url"`、`"other"` のいずれか、または `None` です。`SynonymGraphFilter.apply` は各トークンのオフセットと種別を保ち、挿入する同義語には種別 `"synonym"` と、置き換える語のオフセットを付けます。

---

## フィールド値の型マッピング

Python の値は自動的に Laurus の `DataValue` 型に変換されます：

| Python 型 | Laurus 型 | 備考 |
| :--- | :--- | :--- |
| `None` | `Null` | |
| `bool` | `Bool` | `int` より先にチェック |
| `int` | `Int64` | |
| `float` | `Float64` | |
| `str` | `Text` | |
| `bytes` | `Bytes` | |
| `list[bool]` | `BoolArray` | 多値ブールフィールド。`bool` は `int` のサブクラスのため `list[int]` の規則より先にチェック。フィールドに `multi_valued=True` が必要 |
| `list[bytes]` | `BytesArray` | 多値バイトフィールド（Issue #1176）。各要素は単一の `bytes` 値と同じ直接バイト経路をたどるため、MIME は常に `None`。`Bytes` はそもそもインデックスされないため、クエリ一致の意味論はなく保存時の形を変えるだけ。フィールドに `multi_valued=True` が必要 |
| `list[int]` | `Int64Array` | 多値整数フィールド（`bool` のリストは代わりに `BoolArray` になり、多値の Float / Integer フィールドではコアが 0/1 に拡張する）。ベクトルフィールドではリストを `f32` にキャスト。空リストは空の `Int64Array` |
| `list[float \| int]` | `Float64Array` | 多値浮動小数点フィールド（整数は拡張）。ベクトルフィールドではリストを `f32` にキャスト |
| `list[list[float \| int]]` | `VectorArray` | MultiVector フィールドのトークンベクトル（Issue #1351）。内側のリストが 1 トークンに対応する（例: `{"tokens": [[0.1, 0.2], [0.3, 0.4]]}`）。整数は拡張し、`bool` や `str` の要素は `TypeError`。ベクトルの本数と次元はドキュメントの書き込み時にフィールドと照合する（長さの揃わないリストなどは `ValueError`）。`get_documents` や検索結果には含まれない |
| `{"lat": float, "lon": float}` | `Geo` | ほかのバインディングと同じく、鍵 `"lat"` と `"lon"` を持つ dict（Issue #1771）。ほかの鍵は読まない。同じ dict として読み戻される |
| `{"x": float, "y": float, "z": float}` | `Geo3d` | 鍵 `"x"`・`"y"`・`"z"` を持つ dict（ECEF 直交座標系、メートル単位）。`"lat"` と `"lon"` の両方がないときに使う。同じ dict として読み戻される |
| `list[{"lat", "lon"}]` | `GeoArray` | `Geo` の dict のリスト。フィールドに `multi_valued=True` が必要 |
| `list[{"x", "y", "z"}]` | `GeoEcefArray` | `Geo3d` の dict のリスト。フィールドに `multi_valued=True` が必要。`Geo` と `Geo3d` の dict が混ざったリストは `ValueError` |
| `(lat, lon)`・`(x, y, z)` タプル | — | 点ではない。dict での書き方を示す `ValueError` を送出する。例: `a geo point is a dict: write {"lat": 35.68, "lon": 139.76}, not the tuple (35.68, 139.76) (Issue #1771)` |
| `datetime.datetime` | `DateTime` | `isoformat()` 経由で変換 |
| `list[datetime.datetime \| str]`（`datetime` を 1 つ以上含む） | `DateTimeArray` | 各要素を単一の日時と同じ規則でパース（オフセット付き RFC 3339 / ISO 8601、または naive な `YYYY-MM-DDTHH:MM:SS` を UTC として扱う。`isoformat()` を持つオブジェクトは先に変換）。日時でない要素は `ValueError`。フィールドに `multi_valued=True` が必要 |
| `list[str]` | `DateTimeArray` または `TextArray` | 全要素が日時としてパースできれば（上記と同じ形式）`DateTimeArray`、そうでなければ `TextArray`（Issue #1175。`list[str]` として読み戻される）。フィールドに `multi_valued=True` が必要 |

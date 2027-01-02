# gRPC API リファレンス

すべてのサービスは `laurus.v1` protobuf パッケージで定義されています。

## サービス一覧

| サービス | RPC | 説明 |
| :--- | :--- | :--- |
| `HealthService` | `Check` | ヘルスチェック |
| `IndexService` | `CreateIndex`, `GetIndex`, `GetSchema`, `AddField`, `DeleteField`, `UpdateField` | インデックスのライフサイクルとスキーマ |
| `DocumentService` | `PutDocument`, `AddDocument`, `PutDocuments`, `AddDocuments`, `GetDocuments`, `DeleteDocuments`, `Commit`, `FlushWal` | ドキュメント CRUD・バルクインジェスト・コミット・WAL flush |
| `SearchService` | `Search`, `SearchStream`, `SearchBatch`, `Suggest`, `SuggestPhrase` | 単発検索、ストリーミング検索、バッチ検索、スペル修正の候補、句の修正候補 |

---

## HealthService

### `Check`

サーバーの現在のサービング状態を返します。

```protobuf
rpc Check(HealthCheckRequest) returns (HealthCheckResponse);
```

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `status` | `ServingStatus` | サーバーの準備が完了している場合は `SERVING_STATUS_SERVING` |

---

## IndexService

### `CreateIndex`

指定されたスキーマで新しいインデックスを作成します。インデックスが既に開いている場合、データディレクトリにすでにインデックスがある場合（ほかのプロセスが作成したものなど）、同じ時にほかのプロセスがそこでインデックスを作成または open している場合（Issue #1665）は `ALREADY_EXISTS` エラーを返します。データディレクトリに `store/` があり `schema.toml` がない場合は `FAILED_PRECONDITION` エラーを返します（Issue #1560）。`store/` に以前のインデックスのドキュメントが残っている可能性があるため、何も書き込まず何も削除しません。そのインデックスを開くには `schema.toml` を戻してサーバーを再起動し、新しいインデックスを作るには `store/` を削除してください。このチェックより前のサーバーは、そのような `store/` を新しいインデックスのストレージとして開き、そのドキュメントを返していました。

エンジンが使えないスキーマは、`AddField` と同じく `INVALID_ARGUMENT` エラーになり、何も作りません。定義のないアナライザー、設定の誤ったアナライザー（誤った正規表現など）、宣言のない、またはフィールドに合わないエンベッダーが当たります。読み込めない Lindera 辞書は `INTERNAL` エラーです。Issue #1730 より古いサーバーは、これらすべてに `INTERNAL` を返していました。

```protobuf
rpc CreateIndex(CreateIndexRequest) returns (CreateIndexResponse);
```

**リクエストフィールド:**

| フィールド | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `schema` | `Schema` | はい | インデックスのスキーマ定義 |

**Schema 構造:**

```protobuf
message Schema {
  map<string, FieldOption> fields = 1;
  repeated string default_fields = 2;
  map<string, AnalyzerDefinition> analyzers = 3;
  map<string, EmbedderConfig> embedders = 4;
  DynamicFieldPolicy dynamic_field_policy = 5;
}

enum DynamicFieldPolicy {
  DYNAMIC_FIELD_POLICY_UNSPECIFIED = 0;
  DYNAMIC_FIELD_POLICY_STRICT = 1;
  DYNAMIC_FIELD_POLICY_DYNAMIC = 2;
  DYNAMIC_FIELD_POLICY_IGNORE = 3;
}
```

- **`fields`** — フィールド名をキーとしたフィールド定義。
- **`default_fields`** — クエリでフィールドを指定しない場合のデフォルト検索対象フィールド名。
- **`analyzers`** — 名前をキーとしたカスタムアナライザーパイプライン。`TextOption.analyzer` で参照。
- **`embedders`** — 名前をキーとしたエンベッダー設定。ベクトルフィールドオプション（`HnswOption.embedder` など）で参照。
- **`dynamic_field_policy`** — 投入されたドキュメントに含まれるが `fields` に**宣言されていない**フィールドの扱い。`UNSPECIFIED`（値 0）は後方互換のため `DYNAMIC` として解釈されます。サーバーが知らない値は、`DYNAMIC` として扱わずに `CreateIndex` が `INVALID_ARGUMENT` で拒否します（Issue #1473）。挙動マトリクスおよび `DYNAMIC` での情報損失警告は [スキーマとフィールド](../concepts/schema_and_fields.md#動的スキーマ) を参照してください。

**AnalyzerDefinition:**

```protobuf
message AnalyzerDefinition {
  repeated ComponentConfig char_filters = 1;
  ComponentConfig tokenizer = 2;
  repeated ComponentConfig token_filters = 3;
}
```

**ComponentConfig**（文字フィルター、トークナイザー、トークンフィルターに使用）:

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `config` | `google.protobuf.Struct` | `schema.toml` と同じ形のコンポーネント。`type` とパラメータを持ちます（例: `{"type": "stop", "words": ["new,york", "the"]}`、`{"type": "ngram", "min_gram": 2, "max_gram": 3}`）。タイプごとのキーは [スキーマフォーマット → アナライザ](../laurus-cli/schema_format.md#アナライザ) を参照してください |
| `type`、`params` | `string`、`map<string, string>` | 非推奨。空でなければなりません（下記を参照） |

`config` は `schema.toml` と同じ規則で読まれます。必須のキーがない、`type` が未知、コンポーネントが取らないキーがある（引数を取らないコンポーネントも同じで、`lowercase` フィルターの `"words"` などが当たります。Issue #1700）、値の型が違う（`min_gram` に文字列の `"2"`、真偽値に `"False"` など）といった場合は `INVALID_ARGUMENT` で拒否され、メッセージはアナライザーとコンポーネントを名指しします（例: ``Analyzer 'a': token_filters[0]: unknown field `words`, there are no fields``）。ストップワードや mapping のキーなどの文字列は、送ったとおりに保存されます。`config` は protobuf の `Struct` なので、`schema.toml` と違う点が 2 つあります。数値は double なので、`2.0` のような整数値も整数のパラメータに使えます。また、一番上の階層の `null` はキーの省略と同じです。そのため、コンポーネントが取らないキーでも、値が `null` なら報告しません（何も設定しないためです）。`GetSchema` も同じ形でコンポーネントを返します。デフォルト値は埋めて返し、設定されていない省略可能なパラメータは含めません。

Issue #1478 より前のコンポーネントは、`type` と、文字列のマップの `params` でした。ストップフィルターの `words` はカンマ区切りの 1 つの文字列だったので、カンマを含む語は送れず、各語の前後の空白は削られました。また、`form`・`replacement`・Lindera の `mode` は、省略すると補われていました。それ以降のサーバーは、`type` か `params` を設定したコンポーネントを `INVALID_ARGUMENT` で拒否し、それ以降のクライアント（`laurus-mcp` など）は、`GetSchema` の応答に含まれるそうしたコンポーネントを拒否します。それより前のサーバーは、`type` が空のコンポーネントを未知のタイプとして拒否します。そのため、この変更の前後の版のサーバーとクライアントを組み合わせると、デフォルト値でコンポーネントを作らずに失敗します。

**EmbedderConfig:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `config` | `google.protobuf.Struct` | `schema.toml` と同じ形のエンベッダー。`type` とパラメータを持ちます（例: `{"type": "precomputed"}`、`{"type": "candle_colbert", "model": "colbert-ir/colbertv2.0", "query_maxlen": 32}`）。各タイプのキーは [スキーマフォーマット → エンベダー](../laurus-cli/schema_format.md#エンベダー) を参照 |
| `type`, `params` | `string`, `map<string, string>` | 非推奨。空でなければなりません（下記） |

`config` は、コンポーネントと同じく `schema.toml` と同じ規則で読みます（Issue #1702）。必須のキーがない、`type` が未知、タイプが取らないキーがある（`precomputed` のエンベッダーの `"model"` など）、値の型が違う（`query_maxlen` に文字列の `"32"`）、といった場合は `INVALID_ARGUMENT` で拒否され、メッセージはエンベッダーを名指しします（例: ``Embedder 'e': unknown field `model`, there are no fields``）。`32.0` のような整数値も `query_maxlen` と `doc_maxlen` に使え、一番上の階層の `null` はキーの省略と同じです。`GetSchema` は、同じ形で各エンベッダーを返し、設定されていない任意のパラメータは含めません。

Issue #1702 より前のエンベッダーは、`type` と、キーごとに読む文字列のマップの `params` でした。`query_maxlen` と `doc_maxlen` は 10 進の文字列で、タイプが取らないパラメータは捨てられていました。それ以降のサーバーは、`type` か `params` を設定したエンベッダーを `INVALID_ARGUMENT` で拒否し、それ以降のクライアント（`laurus-mcp` など）は、`GetSchema` の応答に含まれるそうしたエンベッダーを拒否します。それより前のサーバーは、`type` が空のエンベッダーを未知のタイプとして拒否します。そのため、この変更の前後の版のサーバーとクライアントを組み合わせると、別のエンベッダーを作らずに失敗します。

各 `FieldOption` は以下のフィールドタイプのいずれかを持つ `oneof` です。

| Lexical フィールド | Vector フィールド |
| :--- | :--- |
| `TextOption` (`indexed`, `stored`, `multi_valued`, `position_increment_gap`, `term_vectors`, `doc_values`, `analyzer`, `highlight_offsets`, `readings`) | `HnswOption` (`dimension`, `distance`, `m`, `ef_construction`, `base_weight`, `quantizer`, `embedder`, `default_ef_search`, `rerank_storage`, `pq_codebook_path`) |
| `IntegerOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | `FlatOption` (`dimension`, `distance`, `base_weight`, `quantizer`, `embedder`, `rerank_storage`) |
| `FloatOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | `IvfOption` (`dimension`, `distance`, `n_clusters`, `n_probe`, `base_weight`, `quantizer`, `embedder`, `rerank_storage`) |
| `BooleanOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | `MultiVectorOption` (`dimension`, `distance`, `embedder`, `storage`) |
| `DateTimeOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | |
| `GeoOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | |
| `Geo3dOption` (`indexed`, `stored`, `multi_valued`, `doc_values`) | |
| `BytesOption` (`stored`, `multi_valued`) | |

ベクトルフィールドオプションの `embedder` フィールドには、`Schema.embedders` で定義したエンベッダー名を指定します。設定すると、インデックス時にドキュメントのテキストフィールドからベクトルを自動生成します。事前計算済みのベクトルを直接供給する場合は空のままにします。

**Indexed と stored:** `indexed` と `stored` は、上記の全ての lexical オプションで `optional bool` です（`BytesOption` は `stored` だけ。Issue #1709）。クライアントが省略するとエンジンのデフォルト（`true`）になり、`schema.toml` で省略したときと同じになります。明示的な `false` とは区別されます。`UpdateField` はオプション全体を置き換えるので、そこで省略した値も、フィールドの今の値ではなく `true` になります。この変更より前は plain な `bool` だったので、これより古いサーバーは省略した値を `false` として読み、検索にもかからず値も返らないフィールドを作ります。古いサーバーを相手にするときは両方を明示してください。その古い proto から生成したクライアントは、明示的な `false` をワイヤ上に載せないため、このサーバーは未設定として読み、フィールドをインデックス・保存します。どちらかを無効にするには、そうしたクライアントを今の proto から生成し直してください。サーバーより古い MCP（`laurus-mcp`）も、そうしたクライアントです。

**Doc values:** `doc_values`（Issue #1047）は、上記の `BytesOption` を除く全ての lexical オプションで `optional bool` であり、`term_vectors` と同じ tri-state の契約に従います。クライアントが省略するとエンジンのデフォルト（`true`）になり、明示的な `false` とは区別されます。フィールドの値を DocValues（ソート・ファセット・集計が読み取る列指向ストア）にもコピーするかどうかを制御し、DocValues 列が書き込まれるのは `stored` と `doc_values` の両方が `true` の場合のみです。`BytesOption` にはこのフィールドがありません —— `Bytes` の値は設定にかかわらず DocValues に一切書き込まれないためです。ソートにもファセットにも使わないフィールドで `doc_values` を無効にするとセグメントの使用容量が削減されます。フィールド自体は引き続き完全に検索・取得可能です。

**ハイライトのためのトークンの保存:** `highlight_offsets`（`TextOption` のフィールド `8`、Issue #1879）は `optional bool` で、`term_vectors` と同じ tri-state の契約に従います。クライアントが省略するとエンジンのデフォルト（`false`）になります。フィールドのトークンを保存し、検索は hit ごとに本文を解析し直さずにハイライトします。効くのは、indexed かつ stored のフィールドだけです。[ハイライトのためのトークンの保存](../concepts/schema_and_fields.md#ハイライトのためのトークンの保存)を参照してください。`UpdateField` はオプション全体を置き換えるので、`highlight_offsets` を省くと無効になります。無効にする変更はトークンを読まなくなるだけなので、`reindex` なしで適用され、有効に戻すにはフィールドを作り直します。この変更より古いサーバーはこのフィールドを無視し、保存したトークンを持たないテキストフィールドを作ります。

**読み:** `readings`（`TextOption` のフィールド `9`、Issue #2019）は `optional bool` で、`term_vectors` と同じ tri-state の契約に従います。クライアントが省略するとエンジンのデフォルト（`false`）になります。フィールドの語がどう読まれたかを記録し、綴りの訂正が、打った語と同じ読みの語を候補にできるようにします。効くのは、アナライザが読みを出す indexed のフィールドだけです。たとえば `reading` を設定した Japanese のプリセットです（`JapaneseAnalyzerSpec` のフィールド `4`。読みを取る辞書の欄の名前で、IPADIC は `reading`、UniDic は `phonological_surface_form`。空文字列は無し）。[読みの回数](../concepts/schema_and_fields.md#読みの回数)を参照してください。`UpdateField` はオプション全体を置き換えるので、`readings` を省くと無効になります。無効にする変更は回数を読まなくなるだけなので、`reindex` なしで適用され、有効にするとフィールドを作り直します。この変更より古いサーバーは、どちらのフィールドも無視します。

**多値地理・多値日時・多値ブール・多値テキスト・多値バイト（multi-valued geo, datetime, boolean, text and bytes）:** `GeoOption` / `Geo3dOption`（Issue #1174）、`DateTimeOption`（Issue #1184）、および `BooleanOption`（Issue #1180）の `multi_valued` は proto のフィールド番号 `4` です（`IntegerOption` / `FloatOption` と異なり、`3` は既に `doc_values` が使用しているため）。`TextOption`（Issue #1175）ではフィールド番号 `6` です（Text は `3`〜`5` を既に `term_vectors`・`analyzer`・`doc_values` に使用しているため）。`BytesOption`（Issue #1176）ではフィールド番号 `2` です（`1` は既に `stored` が使用しており、`BytesOption` には `indexed` も `doc_values` もありません）。`true` にすると地理フィールドは `GeoArrayValue` / `Geo3dArrayValue`（後述の `Value` 表を参照）を受け付け、距離 / バウンディングボックスクエリ（および `geo3d_nearest`）は**いずれかのポイント**が条件を満たせばドキュメントにマッチし、最も近いポイントでスコアリングされます。日時フィールドは `DatetimeArrayValue`（`repeated int64`。`datetime_value` と同じ UTC の Unix マイクロ秒）を受け付け、範囲クエリは**いずれかの時刻**が範囲内にあればドキュメントにマッチします（スコアは constant。複数の時刻がマッチしてもドキュメントは 1 回だけ報告されます）。ブールフィールドは `BoolArrayValue`（`repeated bool`）を受け付け、term クエリは**いずれかの要素**がクエリの値と等しければドキュメントにマッチします。各要素はそれぞれ独立した `true` / `false` の term posting としてインデックスされ（ブールに BKD ポイントはありません）、要素の重複はヒット数ではなく term frequency（したがって BM25 スコア）を増やします。テキストフィールドは `TextArrayValue`（`repeated string`）を受け付け、term クエリは**いずれかの要素**がタームを含めばドキュメントにマッチします。`position_increment_gap`（フィールド `7`、`optional uint32`）は連続する要素の間に挿入される位置数で、slop がこの値に達しない限りフレーズクエリが 2 つの要素をまたがないようにします。`term_vectors` / `doc_values` と同じ理由で `optional` になっており、省略時は `0` ではなくエンジンのデフォルト（`100`）を意味します。バイトフィールドは `BytesArrayValue`（`repeated bytes`）を受け付けますが、`Bytes` の値はそもそもレキシカルインデックスされないため "any match" のクエリ意味論は一切なく、保存時・ワイヤ上の形と取り込み時の許容個数を変えるだけです。また、スカラーの `bytes_value` と同じく、`DataValue::BytesArray` が持つ要素ごとの MIME タイプはワイヤ上に表現されません。

**MultiVector フィールド:** `MultiVectorOption`（`FieldOption` のフィールド番号 `12`、Issue #1177）は、文書ごとのトークンベクトル（ColBERT 型のトークンごとの埋め込みなど）を late interaction の再採点のために保持するフィールドを宣言します。ANN 索引は持たず、ベクトル検索の対象にはなりません。`query_vectors` でこのフィールドを指定すると拒否されます。`distance` は `COSINE`（書き込み時に L2 正規化する）か `DOT_PRODUCT` でなければなりません。値は `VectorArrayValue`（下の `Value` の表を参照）です。このフィールドは保存されないため、サーバーが返す文書には含まれません。`embedder`（フィールド番号 `3`、Issue #1349）には、`Schema.embedders` で宣言したトークン単位のエンベッダー（`"candle_colbert"`）の名前を指定します。指定すると、文書はこのフィールドに `text_value` を与えられ、テキストはトークンベクトルに埋め込まれます。MultiVector フィールドに置けるのは `"candle_colbert"` か `"precomputed"` のエンベッダーだけで、他のベクトルフィールドには `"candle_colbert"` を置けません。

**MultiVector のストレージ:** オプションの `storage` フィールド（フィールド番号 `4`、enum `MultiVectorStorage`、Issue #1346）は、トークンベクトルのディスク上の要素形式を選びます。`UNSPECIFIED` は `F32` と同じ、`F32`（デフォルト。4 バイト/要素、誤差なし）、`F16`（2 バイト/要素、要素あたり相対誤差 ~2⁻¹¹）、`INT8`（約 1 バイト/要素に加えてベクトルごとの小さなスケールのオーバーヘッド — 1 行あたり `dimension + 2` バイト — ベクトルごとのスケール `max(abs(vector)) / 127` を使用し、セグメント単位やコーパス全体で学習するものではありません）、`BINARY`（1 bit/要素 — 1 行あたり `ceil(dimension / 8)` バイト — フィールドが一度だけ学習する中心に対して符号化。`distance` は `COSINE` が必要）のいずれかです。300 トークン × 128 次元（`F32` で約 150 KB/文書）の場合、`F16` は約 75 KB/文書、`INT8` は約 38 KB/文書、`BINARY` は約 4.7 KB/文書になります。未設定時は `F32` のままです。`CreateIndex`・`AddField`・`UpdateField` は、サーバーが知らない値を、フィールドを `F32` として保存せずに `INVALID_ARGUMENT` で拒否します（Issue #1473）。この検査より古いサーバーは、そうしたフィールドをエラーにせず `F32` として保存するので、古いサーバーを相手にするときは返ってきたスキーマを確かめてください。

**MultiVector の Token pooling:** オプションの `pool_factor` フィールド（フィールド番号 `5`、`uint32`、Issue #1346）は、各文書のトークンベクトルを約 `1 / pool_factor` に減らします（先頭の 1 本と、ほかを Ward でまとめたクラスタの平均）。未設定は `1`（pooling なし）で、`0` は拒否されます。既存のフィールドで有効にするのは reindex、使用中の factor を変える、または無効にするのは破壊的な変更です。詳細は [Token pooling](../concepts/indexing/vector_indexing.md#token-pooling) を参照してください。

**距離メトリクス:** `COSINE`（ゼロ値なので、`distance` が未設定のときのデフォルト）, `EUCLIDEAN`, `MANHATTAN`, `DOT_PRODUCT`, `ANGULAR`。`CreateIndex`・`AddField`・`UpdateField` は、サーバーが知らない値を、フィールドを `COSINE` で作らずに `INVALID_ARGUMENT` で拒否します（Issue #1473）。この検査より古いサーバーは、エラーにせず `COSINE` を使います。

**量子化手法:** `SCALAR_8BIT`（デフォルト）, `PRODUCT_QUANTIZATION`（Issue #481 Stage 3。HNSW インデックスだけがサポート — Flat / IVF のフィールドに指定すると、`CreateIndex`・`AddField`・`UpdateField` が `INVALID_ARGUMENT` で拒否。Issue #1457）, `FLOAT16`（Issue #623。IEEE 754 半精度で 1 次元あたり 2 バイト、学習は不要。HNSW / Flat / IVF がサポート — [Float16](../concepts/indexing/vector_indexing.md#float16issue-623) を参照）, `PRODUCT_QUANTIZATION_FASTSCAN`（Issue #695。実験的で HNSW だけがサポート。`pq-fastscan` feature 付きでビルドしたサーバーだけが受け付ける）。`CreateIndex`・`AddField`・`UpdateField` は、サーバーが知らない値と、`pq-fastscan` なしでビルドしたサーバーへの `PRODUCT_QUANTIZATION_FASTSCAN` を、フィールドを `SCALAR_8BIT` として保存せずに `INVALID_ARGUMENT` で拒否します（Issue #1459）。`FLOAT16` を知らない古いサーバーはこの検査も持たず、そうしたフィールドをエラーにせず `SCALAR_8BIT` として保存するので、古いサーバーを相手にするときは返ってきたスキーマを確かめてください。

`NONE`（量子化なし）は Issue #481 Stage 1 で廃止されました。proto enum 値 0（`QUANTIZATION_METHOD_NONE`）は、`method` を設定しないクライアントが送る値なので残してあり、サーバーはそのフィールドをデフォルトの `SCALAR_8BIT` として保存します。

**Rerank storage:** オプションの `rerank_storage` フィールド（enum `RerankStorageKind`: `UNSPECIFIED` = サイドカーなし、`F32`）は Stage-2 rerank サイドカー（Issue #481 / #793）を有効化します。HNSW フィールドで `F32` を設定すると、commit 時に完全精度の `.hnsw.f32` サイドカーを追加で書き出し、`rerank_factor` を指定した検索が int8 候補を元のベクトルで再スコアします。フィールドを省略（または `UNSPECIFIED`）すると Stage-1 の int8 のみのランキングになります。サーバーが知らない値は、サイドカーなしとして扱わずに `CreateIndex`・`AddField`・`UpdateField` が `INVALID_ARGUMENT` で拒否します（Issue #1473）。#932 以降、サイドカーは 3 つのベクトルインデックスタイプ（HNSW / Flat / IVF）すべてで出力・利用されます。セグメントが単一フィールドしか持たない場合はフィールド指定なしのクエリでも再スコアされます（Issue #1388）。

**共有 PQ codebook:** `HnswOption` のオプションフィールド `pq_codebook_path`（Issue #631）は、`laurus train pq-codebook` CLI コマンドで一度だけ学習するストレージ相対の共有 PQ codebook ファイルを指定します。設定すると segment は commit / merge のたびに k-means を再学習する代わりに、学習済み codebook で encode されます。`PRODUCT_QUANTIZATION` quantizer との組み合わせでのみ意味を持ち、設定済みで未学習の場合、commit は学習コマンドを示すエラーで失敗します（per-segment 学習への無言のフォールバック無し）。未設定なら per-segment 学習のままです。

**Base weight:** `HnswOption`/`FlatOption`/`IvfOption` の `base_weight` は `optional float`（Issue #1084）です。クライアントが省略するとエンジンのデフォルト（`1.0`）が使われ、これは明示的な `0.0` とは区別されます。他の vector フィールドと同時にクエリ対象になったときの、そのフィールドの相対的なスコアリング優先度を設定します。何に効いて何に効かないかは[ウェイト](../concepts/search/vector_search.md#ウェイト)を参照してください。

**グラフとクラスタのパラメータ:** `HnswOption` の `m`・`ef_construction` と、`IvfOption` の `n_clusters`・`n_probe` は `optional uint32` です（Issue #1479）。クライアントが省略するとエンジンのデフォルト（`m` は `16`、`ef_construction` は `200`、`n_clusters` は `100`、`n_probe` は `1`）が使われ、TOML のスキーマで省略したときと同じになります。`CreateIndex`・`AddField`・`UpdateField` は、`2` 未満の `m`、`0` の `ef_construction`・`n_clusters`・`n_probe`、どの vector オプションでも `0` の `dimension` を `INVALID_ARGUMENT` で拒否します。gRPC では `dimension` にデフォルトはありません。plain な `uint32` なので、省略すると `0` になって拒否されます。`UpdateField` はオプション全体を置き換えるので、そこで省略したキーも、フィールドの今の値ではなくデフォルトになります。この変更より古いサーバーは、省略した値を `0` として読みます。`m` が `0` だとすべてのドキュメントの書き込みが失敗し、`n_probe` が `0` だとすべての検索が 0 件になるので、古いサーバーを相手にするときはこれらを明示してください。そうしたサーバーが作ったインデックスも開けますが、サーバーのログに警告が出ます。フィールドは `UpdateField` で直します（新しい `m`・`ef_construction`・`n_clusters` には `reindex` が要り、新しい `n_probe` は `laurus serve` を再起動しなくてもすぐ効きます）。ドキュメントの書き込みが失敗したためにインデックスが開けない場合、その書き込みは write-ahead log に残っています。インデックスの `schema.toml` に有効な `m` を書いてサーバーを起動し直すと、その書き込みが適用されます。

**`ef_search` のデフォルト:** `HnswOption` の `default_ef_search`（フィールド番号 `8`、`optional uint32`、Issue #644）は、リクエストが `VectorParams.ef_search` を指定しないときに、そのフィールドの検索で使う候補リストの大きさです。未設定のときはエンジンが決めます。[スキーマとフィールドの `default_ef_search`](../concepts/schema_and_fields.md#default_ef_search-検索時の-recall-調整パラメータ) を参照してください。`GetSchema` は、設定されているときに返します。HTTP gateway は `0` から `4294967295` までの JSON の整数として受け取ってそれ以外を 400 で拒否し、設定されているときはスキーマのレスポンスに出します。Issue #1490 より古い gateway は、不正な値を未設定として読み、そのレスポンスにキーを出しませんでした（[HTTP Gateway](http_gateway.md) を参照）。

**直積量子化の `subvector_count`:** `PRODUCT_QUANTIZATION` か `PRODUCT_QUANTIZATION_FASTSCAN` のとき、`CreateIndex`・`AddField`・`UpdateField` は、`0` の `subvector_count`（クライアントが省略したときに送られる値）、`dimension` を割り切らない値、`subvector_count` か `dimension / subvector_count` が `65535` を超える値を `INVALID_ARGUMENT` で拒否します（Issue #1491）。この検査より古いサーバーはそうしたフィールドを受け付け、後の commit が `INTERNAL` で失敗します。`dimension` を割り切らない値では、そのフィールドのベクトルを含む最初の commit で、`0` では、フィールドのセグメントが 256 件（FastScan は 16 件）に達した時点で失敗し、以後の commit もすべて失敗します。そうしたサーバーが作ったインデックスも開けますが、サーバーのログに警告が出て、フィールドを直すまではすべてのドキュメントの書き込みが、適用されずに失敗します。フィールドは `UpdateField` で有効な `subvector_count` を指定して直します（`reindex` が要り、フィールドはそのセグメントから作り直されます）。直すまでは、フィールドの compaction（フィールドのドキュメントを多く削除すると起きる）が commit のたびに失敗します。commit 自体は成功し、失敗をフィールド名付きの警告としてログに出します（Issue #1500）。削除したベクトルは、検索から隠されたままフィールドに残ります。commit が失敗したためにインデックスが開けない場合は、インデックスの `schema.toml` に有効な `subvector_count` を書いてサーバーを起動し直してください。

**直積量子化の距離:** `PRODUCT_QUANTIZATION` と `PRODUCT_QUANTIZATION_FASTSCAN` が対応する距離は `Euclidean` と `Cosine` のみです（Issue #1458）。それ以外の距離は `CreateIndex`・`AddField`・`UpdateField` で `INVALID_ARGUMENT` として拒否されます。既存インデックスは警告付きで開けます。ベクトルを保って再 index するには、同じ距離の非 PQ quantizer で `UpdateField` してください。距離を変更するとベクトルは破棄されます。

**QuantizationConfig 構造:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `method` | `QuantizationMethod` | 量子化手法（`QUANTIZATION_METHOD_SCALAR_8BIT`、`QUANTIZATION_METHOD_PRODUCT_QUANTIZATION`、`QUANTIZATION_METHOD_PRODUCT_QUANTIZATION_FASTSCAN` = `3`、`QUANTIZATION_METHOD_FLOAT16` = `4` のいずれか）。0（`NONE`、`method` が未設定）は `SCALAR_8BIT` として扱い、ほかの値は `INVALID_ARGUMENT` で拒否。 |
| `subvector_count` | `uint32` | サブベクトルの数（`method` が `PRODUCT_QUANTIZATION` か `PRODUCT_QUANTIZATION_FASTSCAN` の場合のみ使用。`1` 以上で `dimension` を均等に割り切れる値を指定し、そうでなければフィールドを `INVALID_ARGUMENT` で拒否。`SCALAR_8BIT` と `FLOAT16` では無視）。 |

**例:**

```json
{
  "schema": {
    "fields": {
      "title": {"text": {"indexed": true, "stored": true, "term_vectors": true}},
      "embedding": {"hnsw": {"dimension": 384, "distance": "DISTANCE_METRIC_COSINE", "m": 16, "ef_construction": 200}}
    },
    "default_fields": ["title"]
  }
}
```

### `GetIndex`

インデックスの統計情報を取得します。

```protobuf
rpc GetIndex(GetIndexRequest) returns (GetIndexResponse);
```

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `document_count` | `uint64` | インデックス内のドキュメント総数 |
| `vector_fields` | `map<string, VectorFieldStats>` | フィールドごとのベクトル統計情報 |

各 `VectorFieldStats` には `vector_count` と `dimension` が含まれます。

### `GetSchema`

現在のインデックススキーマを取得します。

```protobuf
rpc GetSchema(GetSchemaRequest) returns (GetSchemaResponse);
```

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `schema` | `Schema` | インデックスのスキーマ |

インデックスが開いていないとき、`GetSchema` は、インデックスを必要とするほかの呼び出しと同じく `FAILED_PRECONDITION`（`No index is open`）を返します。サーバーの起動の後に、別のプロセスがデータディレクトリに `schema.toml` を書いた場合も同じです（Issue #1724）。この修正より古いサーバーは `INTERNAL` を返し、無い `schema.toml` の OS のエラーを 2 回重ねていました。

### `AddField`

稼働中のインデックスにフィールドを動的に追加します。

```protobuf
rpc AddField(AddFieldRequest) returns (AddFieldResponse);
```

**リクエストフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `name` | `string` | フィールド名 |
| `field_option` | `FieldOption` | フィールド設定 |

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `schema` | `Schema` | フィールド追加後の更新済みスキーマ |

**HTTP ゲートウェイ:** `POST /v1/schema/fields`

### `DeleteField`

稼働中のインデックスからフィールドを動的に削除します。lexical フィールドのデータはすべてのセグメントから捨てられ、インデックスの大きさに比例して時間がかかります。ベクトルフィールドのファイルは、同じ名前のフィールドを追加し直すまで残ります。あとで同じ名前のフィールドを追加すると、空の状態から始まります（[フィールドの削除](../concepts/schema_and_fields.md#フィールドの削除)を参照）。

```protobuf
rpc DeleteField(DeleteFieldRequest) returns (DeleteFieldResponse);

message DeleteFieldRequest {
  string name = 1;
}

message DeleteFieldResponse {
  Schema schema = 1;
}
```

**リクエストフィールド:**

| フィールド | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `name` | `string` | はい | 削除するフィールド名 |

**レスポンス:** 更新後の `Schema` を返します。

### `UpdateField`

稼働中のインデックスで、既存のフィールドの型やオプションを変更します。

```protobuf
rpc UpdateField(UpdateFieldRequest) returns (UpdateFieldResponse);
```

**リクエストフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `name` | `string` | 変更するフィールド。既に存在している必要があります |
| `field_option` | `FieldOption` | フィールドの新しい設定。オプション全体を置き換えるので、設定しなかった値はフィールドの今のオプションから引き継がれません（設定しなかった値がどうなるかは、[`CreateIndex`](#createindex) の「グラフとクラスタのパラメータ」を参照） |
| `reindex` | `bool` | `REINDEX` か `DESTRUCTIVE` の変更を適用するには `true` が必要。`METADATA_ONLY` の変更では無視されます |
| `dry_run` | `bool` | `true` のときは、何も適用せずに変更の分類だけを返します |

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `classification` | `FieldChangeKind` | 変更の分類 |
| `schema` | `Schema` | 変更後のスキーマ。`dry_run` が `true` のときは変更前のまま |

`FieldChangeKind` の値:

| 値 | 意味 |
| :--- | :--- |
| `FIELD_CHANGE_KIND_METADATA_ONLY` | 既存のデータに影響せず、常に適用されます（例: HNSW フィールドの `default_ef_search`） |
| `FIELD_CHANGE_KIND_REINDEX` | フィールドを、インデックスにあるデータから作り直します（例: HNSW フィールドの `m`・`ef_construction`、ベクトルフィールドの HNSW・Flat・IVF の間でのインデックスの種類）。データを持つ生きたドキュメントが無ければ、空から作り直します（例: ベクトルを持つ生きたドキュメントが無いベクトルフィールドの `dimension`） |
| `FIELD_CHANGE_KIND_DESTRUCTIVE` | フィールドの既存のデータを捨て（例: 生きているドキュメントがベクトルを持つベクトルフィールドの `dimension`・`distance`・`embedder`、MultiVector との間でのインデックスの種類）、フィールドを `Schema.pending_reindex` に載せます |

規則の全体は[フィールドの変更](../concepts/schema_and_fields.md#フィールドの変更)を参照してください。`reindex` なしで送った `REINDEX` か `DESTRUCTIVE` の変更は `INVALID_ARGUMENT` で拒否され、何も適用されません。

**HTTP ゲートウェイ:** `PATCH /v1/schema/fields/{name}`

---

## DocumentService

### `PutDocument`

ID を指定してドキュメントを挿入または置換します。同じ ID のドキュメントが既に存在する場合は置換されます。

```protobuf
rpc PutDocument(PutDocumentRequest) returns (PutDocumentResponse);
```

**リクエストフィールド:**

| フィールド | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `id` | `string` | はい | 外部ドキュメント ID。空の ID は `INVALID_ARGUMENT` で拒否されます |
| `document` | `Document` | はい | ドキュメントの内容 |

**Document 構造:**

```protobuf
message Document {
  map<string, Value> fields = 1;
}
```

各 `Value` は以下の型のいずれかを持つ `oneof` です。

| 型 | Proto フィールド | 説明 |
| :--- | :--- | :--- |
| Null | `null_value` | Null 値 |
| Boolean | `bool_value` | ブール値 |
| Integer | `int64_value` | 64 ビット符号付き整数 |
| Float | `float64_value` | 64 ビット浮動小数点数 |
| Text | `text_value` | UTF-8 文字列 |
| Bytes | `bytes_value` | バイト列 |
| Vector | `vector_value` | `VectorValue`（浮動小数点数のリスト） |
| DateTime | `datetime_value` | Unix マイクロ秒（UTC） |
| Geo | `geo_value` | `GeoPoint`（緯度、経度） |
| Int64Array | `int64_array_value` | `Int64ArrayValue`（多値整数。`IntegerOption.multi_valued = true` を要求） |
| Float64Array | `float64_array_value` | `Float64ArrayValue`（多値浮動小数点数。`FloatOption.multi_valued = true` を要求） |
| Geo3d | `geo3d_value` | `Geo3dPoint`（x, y, z メートル単位、ECEF 直交座標系） |
| GeoArray | `geo_array_value` | `GeoArrayValue`（`repeated GeoPoint`。多値 2D ポイント。`GeoOption.multi_valued = true` を要求） |
| Geo3dArray | `geo3d_array_value` | `Geo3dArrayValue`（`repeated Geo3dPoint`。多値 3D ポイント。`Geo3dOption.multi_valued = true` を要求） |
| DateTimeArray | `datetime_array_value` | `DatetimeArrayValue`（`repeated int64` Unix マイクロ秒。多値の時刻。`DateTimeOption.multi_valued = true` を要求） |
| BoolArray | `bool_array_value` | `BoolArrayValue`（`repeated bool`。多値ブール。`BooleanOption.multi_valued = true` を要求） |
| TextArray | `text_array_value` | `TextArrayValue`（`repeated string`。多値テキスト。`TextOption.multi_valued = true` を要求） |
| BytesArray | `bytes_array_value` | `BytesArrayValue`（`repeated bytes`。多値バイト列。MIME はワイヤ上に含まれない。`BytesOption.multi_valued = true` を要求） |
| VectorArray | `vector_array_value` | `VectorArrayValue`（`uint32 dimension` と `repeated float values`。トークンベクトルを行優先で詰めたもので、`values.len() / dimension` 本のベクトル。`MultiVectorOption` のフィールドを要求） |

**Geo3dPoint:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `x` | `double` | X 座標（メートル単位、ECEF: 赤道面、+X 方向は経度 0°） |
| `y` | `double` | Y 座標（メートル単位、ECEF: 赤道面、+Y 方向は東経 90°） |
| `z` | `double` | Z 座標（メートル単位、ECEF: +Z 方向は北極） |

座標系の詳細および `wgs84_to_ecef` / `ecef_to_wgs84` の変換ユーティリティについては [3D 地理検索 (ECEF)](../concepts/geo3d.md) を参照してください。

### `AddDocument`

ドキュメントを追加します。`PutDocument` と異なり、同じ ID の既存ドキュメントを置換しません。複数のドキュメントが同じ ID を共有できます（チャンキングパターン）。

```protobuf
rpc AddDocument(AddDocumentRequest) returns (AddDocumentResponse);
```

リクエストフィールドは `PutDocument` と同じです。

### `PutDocuments`

バッチ Upsert。エントリは入力順に逐次適用され、バッチ全体で WAL fsync は 1 回です — ドキュメントごとに `PutDocument` を呼ぶよりはるかに高速です。1 バッチ内で重複した ID は、同じ put を 1 件ずつ発行した場合とまったく同じようにデデュープされます（最後の出現が勝ち）。

```protobuf
rpc PutDocuments(PutDocumentsRequest) returns (PutDocumentsResponse);

message DocumentEntry {
  string id = 1;
  Document document = 2;
}

message PutDocumentsRequest {
  repeated DocumentEntry documents = 1;
}

message PutDocumentsResponse {
  uint32 applied = 1; // 成功時はリクエストサイズと一致
}
```

適用できない最初のエントリで fail-fast します。適用済みエントリはロールバック**されず**（次のコミットで永続化）、エラーステータスのメッセージに失敗位置・その ID・適用済み件数が含まれるため、バッチ（またはその suffix）の再試行は冪等です。呼び出し側の誤り（スキーマ違反や空の ID など）で失敗したバッチは `INVALID_ARGUMENT`、ストレージ障害は `INTERNAL` を返します。

### `AddDocuments`

バッチチャンク追加。`PutDocuments` と同様ですが既存ドキュメントを削除しないため、同一論理ドキュメントの複数チャンクを追加する目的で ID をバッチ内で繰り返せます。

```protobuf
rpc AddDocuments(AddDocumentsRequest) returns (AddDocumentsResponse);
```

リクエスト/レスポンスのフィールドは `PutDocuments` と対になります。

### `GetDocuments`

指定された外部 ID に一致するすべてのドキュメントを取得します。

```protobuf
rpc GetDocuments(GetDocumentsRequest) returns (GetDocumentsResponse);
```

**リクエストフィールド:**

| フィールド | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `id` | `string` | はい | 外部ドキュメント ID。空の ID は `INVALID_ARGUMENT` で拒否されます |

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `documents` | `repeated Document` | 一致するドキュメント |

### `DeleteDocuments`

指定された外部 ID に一致するすべてのドキュメントを削除します。空の ID は `INVALID_ARGUMENT` で拒否されます。

```protobuf
rpc DeleteDocuments(DeleteDocumentsRequest) returns (DeleteDocumentsResponse);
```

### `Commit`

保留中の変更（追加および削除）をインデックスにコミットします。コミットされるまで、変更は検索に反映されません。

```protobuf
rpc Commit(CommitRequest) returns (CommitResponse);
```

### `FlushWal`

バッファされた WAL レコードを full commit なしで durable 化します。両メッセージとも空です。デフォルトの per-record sync ポリシーでは near no-op です（各書き込みは既に fsync 済み）。グループコミットポリシーでは、現在の partial batch をオンデマンドで flush し、クラッシュ時の損失窓を抑えます。`Commit` と異なりセグメントを materialize しないため、バッファされた変更は後続の `Commit` まで検索に反映されません。

```protobuf
rpc FlushWal(FlushWalRequest) returns (FlushWalResponse);

message FlushWalRequest {}

message FlushWalResponse {}
```

WAL の耐久性ポリシーはサーバ側の `[index.wal]` 設定セクションで構成します。[設定 → `[index.wal]` セクション](configuration.md#indexwal-セクション) および [永続化と WAL → WAL 耐久性ポリシー](../laurus/persistence.md#wal-耐久性ポリシー) を参照してください。

**HTTP ゲートウェイ:** `POST /v1/flush_wal`

---

## SearchService

### `Search`

検索クエリを実行し、結果を単一のレスポンスとして返します。

```protobuf
rpc Search(SearchRequest) returns (SearchResponse);
```

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `results` | `repeated SearchResult` | 関連度順の検索結果 |
| `total_hits` | `TotalHits` | 一致する文書の数。リクエストの `track_total_hits` が求めたときだけ入る（Issue #1472） |
| `spell_correction` | `SpellCorrectionResult` | スペル修正で見つかったもの。リクエストの `spell_correction` が求めたときだけ入る（Issue #1960。[SpellCorrectionResult](#spellcorrectionresult) を参照） |
| `partial` | `bool` | 要求が `allow_partial_results` を指定し、検索が時間の上限で切れたかどうか。切れたとき、結果はそれまでに集めたもの（Issue #1980。[部分の結果](#部分の結果) を参照） |
| `partial_reason` | `optional string` | `partial` のとき、上限と切れた段 |

フィールド番号 `2` は `uint64 total_hits` で、説明にあった一致件数ではなく返した結果の件数を入れていたため、削除しました（Issue #1455）。番号は予約したままで、件数はフィールド番号 `3` が持ちます。

### `SearchStream`

検索クエリを実行し、結果を 1 件ずつストリーミングで返します。

```protobuf
rpc SearchStream(SearchRequest) returns (stream SearchResult);
```

`group_by` を指定すると、各メッセージは 1 つのグループになります。グループの
最上位の結果で、グループの 2 番目以降の結果は `inner_hits` に入ります。

ストリームには総数を入れるメッセージがないため、`track_total_hits` で総数を求めるリクエスト（`up_to`、または `exact: true`）は、検索を実行する前に `INVALID_ARGUMENT` で断ります（Issue #1472）。総数は `Search` で求めてください。スペル修正を入れるメッセージもないので、`spell_correction` を指定したリクエストも同じく断ります（Issue #1960）。部分の結果の印を付ける場所もないので、`allow_partial_results` を指定したリクエストも同じく断ります（Issue #1980）。

### `SearchBatch`

独立した複数の検索を 1 回の呼び出しで実行します（Issue #714）。サーバーはそれらを並列に実行し、クエリごとの `SearchResponse` を `queries` の順に返します。

```protobuf
rpc SearchBatch(SearchBatchRequest) returns (SearchBatchResponse);

message SearchBatchRequest {
  repeated SearchRequest queries = 1;
}

message SearchBatchResponse {
  repeated SearchResponse results = 1;
}
```

**リクエストフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `queries` | `repeated SearchRequest` | 実行する検索。それぞれ `Search` のリクエストと同じ[フィールド](#searchrequest-フィールド)を持つ |

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `results` | `repeated SearchResponse` | クエリごとのレスポンス。`queries` の順 |

各レスポンスは、そのクエリの `track_total_hits` が求めた `total_hits` を持ちます。総数を求めなかったクエリのレスポンスは持ちません（Issue #1472）。

`queries` が空なら、空の `results` を返します。サーバーはどのクエリを実行するよりも先に全クエリを読み、読む段階で拒むクエリ（`offset + limit` が `max_result_window` を超えるクエリなど）があれば、その位置で始まるメッセージ（`queries[1]: ...`）で呼び出し全体を失敗させます。クエリの実行中のエンジンのエラー（クエリの未知のフィールド、範囲外の `group_by` など）も、同じように呼び出し全体を失敗させます。メッセージは位置の後にエンジンのメッセージが続き、ステータスコードはそのエラーのものです（Issue #1553）。たとえば `queries[1]: Invalid argument: query references unknown field(s) ["nosuch"]; ...` です。複数のクエリが失敗したときは、最初に失敗したものを示します。位置が最も小さいものとは限りません。どちらの場合も、結果は返りません。

[グループ化の例](#例-グループ化)の 4 つのチャンクに対して 2 つの検索をまとめて実行すると、それぞれのヒットが返ります。サーバーは reflection を持たないので、`grpcurl` には proto ファイルを渡します。`grpcurl` は proto3 の JSON の名前（`text_value` なら `textValue`）で出力します。

```bash
grpcurl -plaintext -import-path laurus-server/proto -proto laurus/v1/search.proto \
  -d '{"queries": [{"query": "body:ownership"}, {"query": "body:garbage", "limit": 1}]}' \
  localhost:50051 laurus.v1.SearchService/SearchBatch
```

```json
{
  "results": [
    {
      "results": [
        {
          "id": "manual",
          "score": 0.7456221,
          "document": {
            "fields": {
              "body": {
                "textValue": "Rust ownership rules for Rust programs"
              }
            }
          }
        }
      ]
    },
    {
      "results": [
        {
          "id": "faq",
          "score": 0.92279965,
          "document": {
            "fields": {
              "body": {
                "textValue": "Why Rust has no garbage collector"
              }
            }
          }
        }
      ]
    }
  ]
}
```

2 つ目のクエリに `"offset": 10000, "limit": 1` を付けると、バッチは失敗します。

```text
ERROR:
  Code: InvalidArgument
  Message: queries[1]: offset + limit (10001) exceeds the max result window (10000); page with a smaller offset, or raise server.max_result_window (--max-result-window)
```

### `Suggest`

文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します。Elasticsearch の term suggester と同じ働きです（Issue #1945）。文字列をフィールドのアナライザーで解析し、すべてのトークンを commit 済みの索引の 1 つのスナップショットで確かめます。[文字列の修正候補](../laurus/spelling_correction.md#文字列の修正候補)を参照してください。

```protobuf
rpc Suggest(SuggestRequest) returns (SuggestResponse);
```

**リクエストフィールド:**

設定は `laurus` クレートの `SuggestRequest` と同じ名前で、設定しないものは既定値になります。[要求](../laurus/spelling_correction.md#要求)を参照してください。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `field` | `string` | `text` を解析するアナライザーを持ち、そのタームを候補にする、索引済みの Text フィールド。`_id` は不可 |
| `text` | `string` | 修正する文字列。空の文字列にはトークンが無い |
| `num_sug` | `optional uint32` | 1 トークンあたりの候補の最大数。1 以上。未設定なら 5 |
| `suggest_mode` | `SuggestMode` | どのトークンに候補を出すか。`SUGGEST_MODE_WHEN_NOT_IN_INDEX`（どの文書にも無いトークンだけ）、`SUGGEST_MODE_MORE_POPULAR`（トークンより多くの文書にある語だけ）、`SUGGEST_MODE_ALWAYS` のいずれか。`SUGGEST_MODE_UNSPECIFIED` は `SUGGEST_MODE_WHEN_NOT_IN_INDEX` |
| `max_edits` | `optional uint32` | 候補とトークンの編集距離の上限。1 か 2。未設定なら 2 |
| `min_prefix` | `optional uint32` | 候補がトークンと共有する先頭のコードポイントの数。未設定なら 1 |
| `max_inspections` | `optional uint32` | 求める候補 1 つあたりに残す候補の数。1 以上。未設定なら 5 |
| `accuracy` | `optional float` | 候補のスコアの下限。有限であること。未設定なら 0.5 |
| `threshold_frequency` | `optional float` | 候補が含まれていなければならない文書の数。1 以上なら、その数を超える文書の数（整数）。1 未満なら、文書の数に対する割合。有限であること。未設定なら 0 |
| `min_query_length` | `optional uint32` | 候補を出すトークンの最短の長さ（コードポイント）。未設定なら 4 |
| `max_query_length` | `optional uint32` | 候補を出すトークンの最長の長さ（コードポイント）。`min_query_length` 以上。未設定なら上限なし |
| `max_query_frequency` | `optional float` | 候補を出すトークンを含んでよい文書の数の上限。1 以上なら文書の数（整数）、1 未満なら文書の数に対する割合。有限であること。未設定なら 0.01 |
| `comparator` | `SuggestWordComparator` | 候補の順序。`SUGGEST_WORD_COMPARATOR_NOISY_CHANNEL`（文書頻度と編集距離による noisy channel のスコアの順）、`SUGGEST_WORD_COMPARATOR_SCORE`（スコア、次に文書頻度の順。Lucene の既定）か `SUGGEST_WORD_COMPARATOR_FREQUENCY`（文書頻度、次にスコアの順）。`SUGGEST_WORD_COMPARATOR_UNSPECIFIED` は `SUGGEST_WORD_COMPARATOR_NOISY_CHANNEL` |
| `string_distance` | `StringDistance` | 候補に点を付ける文字列の距離（Issue #1994）。`STRING_DISTANCE_INTERNAL`（`1 - 編集距離 / 長さ`。長さは短いほうのコードポイントの数で、隣どうしの入れ替えは 1 回の編集）、`STRING_DISTANCE_DAMERAU_LEVENSHTEIN`（同じ値）、`STRING_DISTANCE_LEVENSHTEIN`（`1 - 編集距離 / 長さ`。長さは長いほうの UTF-16 の code unit の数で、入れ替えは 2 回の編集）、`STRING_DISTANCE_JARO_WINKLER` か `STRING_DISTANCE_NGRAM`。Elasticsearch の term suggester の `string_distance` と同じ（[文字列の距離](../laurus/spelling_correction.md#文字列の距離)）。`STRING_DISTANCE_UNSPECIFIED` は `STRING_DISTANCE_INTERNAL` |

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `tokens` | `repeated TokenSuggestions` | アナライザーが返す順に、トークンごとに 1 つ。候補の無いトークン、アナライザーが同じ位置に重ねたトークン、ストップフィルターが stopped の印を付けて残したトークンも含む |

`TokenSuggestions`:

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `token` | `string` | 解析後のトークン |
| `start_offset`, `end_offset` | `uint64` | 文字列の中のトークンのバイトの位置（UTF-8）。アナライザーが返すまま。文字列の長さを変える char filter の後では、文字の境目に来るとは限らない |
| `suggestions` | `repeated Suggestion` | 良い順の候補。候補が無ければ空。`SuggestResponse` では、トークンそのものが候補になることはない |
| `field` | `string` | トークンを調べたフィールド。ここでは要求の `field`、[`SpellCorrectionResult`](#spellcorrectionresult) では語ごとのフィールド（Issue #1960） |

`Suggestion`:

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `word` | `string` | 候補の語。フィールドのターム |
| `score` | `float` | 要求の `string_distance` による語の点。既定では `1 - 編集距離 / 長さ`で、長さはトークンと語の短いほうのコードポイントの数 |
| `freq` | `uint64` | その語を含む文書の数。削除した文書も、マージで消えるまでは数える |

スキーマに無いフィールド、`_id`、索引済みの Text フィールドでないフィールド、エンジンが拒否する設定、サーバーが知らない `suggest_mode`・`comparator`・`string_distance` の番号は、`INVALID_ARGUMENT` で拒否されます。索引が無いときは、検索と同じく `FAILED_PRECONDITION` で失敗します。処理の量はトークンの数とともに増えます。トークンごとにフィールドのタームをたどるためです。長い文字列がサーバーの非同期の worker を占有しないよう、この呼び出しはブロッキング用のスレッドで動きます。検索と同じく、終わるまでサーバーの engine の読み取りのロックを持つので、`CreateIndex` はその終わりを待ち、その `CreateIndex` の後に来る呼び出しも待ちます。サーバーは、メッセージの大きさのほかに、文字列の長さの上限を設けていません。HTTP ゲートウェイの [`POST /v1/suggest`](http_gateway.md#スペル修正の候補) は、同じフィールドを JSON で受け（モード・順序・文字列の距離は名前で受けます）、応答の例を示しています。

### `SuggestPhrase`

文字列全体の修正候補を、shingle で解析した索引済みの Text フィールドから提案します。Elasticsearch の phrase suggester と同じ働きです（Issue #2004）。単語ごとの候補はフィールドのタームから取り、候補の組み合わせのそれぞれに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、2 つの候補のうち、次の単語に合うほうが選ばれます。文字列をフィールドのアナライザーで解析し、すべての単語を commit 済みの索引の 1 つのスナップショットで確かめます。[句の修正候補](../laurus/spelling_correction.md#句の修正候補)を参照してください。

```protobuf
rpc SuggestPhrase(SuggestPhraseRequest) returns (SuggestPhraseResponse);
```

**リクエストフィールド:**

設定は `laurus` クレートの `PhraseSuggestRequest` と同じ名前と既定値で、Elasticsearch の phrase suggester の受け方に合わせています。設定しないものは既定値になります。[句の要求](../laurus/spelling_correction.md#句の要求)を参照してください。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `field` | `string` | 候補と n-gram の頻度を取る、索引済みの Text フィールド。unigram も出す shingle フィルターで解析する。`text` はこのフィールドのアナライザーで解析する。`_id` は不可 |
| `text` | `string` | 修正する文字列。単語の無い文字列には修正候補を返さない |
| `size` | `optional uint32` | 返す修正候補の最大数。1〜100。未設定なら 5 |
| `gram_size` | `optional uint32` | 点を付ける n-gram の最大の長さ。1 以上。未設定なら、フィールドの shingle フィルターの `max_shingle_size`。shingle フィルターが無ければ 1 |
| `real_word_error_likelihood` | `optional float` | 元の単語を残したときの channel の点。0 より大きい。未設定なら 0.95 |
| `confidence` | `optional float` | 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。0 以上。未設定なら 1.0。0 なら点にかかわらず良いものを返す |
| `max_errors` | `optional float` | 修正候補が変える単語の最大数。0 より大きい。1 以上なら数、1 未満なら単語の数に対する割合（丸めて、少なくとも 1）。未設定なら 0.5 |
| `separator` | `optional string` | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。空は不可。未設定なら空白 1 つ |
| `token_limit` | `optional uint32` | 単語がこの数以上の文字列には修正候補を返さない。1〜1,000。未設定なら 10 |
| `smoothing` | `Smoothing` | フィールドにまれにしか無い、または無い n-gram に確率を与える方法（下を参照）。未設定なら discount 0.4 の stupid backoff |
| `pre_tag`, `post_tag` | `optional string` | 修正候補の `highlighted` で、変えた単語の連なりごとに前後に置くタグ。両方を設定するか、どちらも設定しない。未設定なら `highlighted` は無い |
| `num_sug` | `optional uint32` | 単語ごとの候補の最大数。1 以上（Elasticsearch の direct generator の `size`）。未設定なら 5 |
| `suggest_mode` | `SuggestMode` | 単語が候補を受けるとき。[`Suggest`](#suggest) の要求と同じ。`SUGGEST_MODE_UNSPECIFIED` は `SUGGEST_MODE_WHEN_NOT_IN_INDEX` で、フィールドにある単語は候補を受けないので、実在する単語の誤り（「nobel」のつもりの「noble」）を直すには `SUGGEST_MODE_ALWAYS` が要る |
| `max_edits` … `max_query_frequency` | | 候補を出すチェッカーの設定。型と既定値は [`Suggest`](#suggest) の要求と同じ（フィールド 15〜22） |
| `comparator` | `SuggestWordComparator` | 有望な候補を残す前の、単語の候補の並べ方。`SUGGEST_WORD_COMPARATOR_UNSPECIFIED` は、Elasticsearch の phrase suggester と同じく `SUGGEST_WORD_COMPARATOR_SCORE`。`Suggest` の要求では `SUGGEST_WORD_COMPARATOR_NOISY_CHANNEL` になる |
| `string_distance` | `StringDistance` | 候補に点を付ける文字列の距離。[`Suggest`](#suggest) の要求と同じ |
| `readings` | `bool` | 各単語に、フィールドで同じ読みの語も候補に出すかどうか。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（フィールド 25、Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)）。既定は false |

`Smoothing` は、Elasticsearch の phrase suggester の `smoothing` と同じく、次のどれか 1 つを設定します。どれも設定しなければ、discount 0.4 の stupid backoff です。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `stupid_backoff` | `StupidBackoff` | フィールドに無い n-gram には、1 つ下の次数の確率の `discount` 倍を与える。`discount` は 0 より大きい `optional double`。未設定なら 0.4 |
| `laplace` | `Laplace` | すべての頻度に `alpha` を足す。`alpha` は 0 より大きい `optional double`。未設定なら 0.5 |
| `linear_interpolation` | `LinearInterpolation` | trigram・bigram・unigram の確率を、`trigram_lambda`・`bigram_lambda`・`unigram_lambda`（`double`）で重み付けする。3 つの和は 1 でなければならない |

**レスポンスフィールド:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `suggestions` | `repeated PhraseSuggestion` | 良い順の修正候補。点が同じなら、文字列が前に並ぶものが先。元の文字列の点の `confidence` 倍を上回るものが無ければ空 |

`PhraseSuggestion`:

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `text` | `string` | 修正した文字列の、解析した単語を空白でつないだもの |
| `score` | `float` | 修正候補の点。単語ごとの `exp(Σ log10(channel × P))`（[句の点の付け方](../laurus/spelling_correction.md#句の点の付け方)） |
| `highlighted` | `optional string` | 変えた単語の連なりごとに、要求の `pre_tag` と `post_tag` で囲んだ文字列。タグを設定しなければ未設定 |

スキーマに無いフィールド、`_id`、索引済みの Text フィールドでないフィールド、エンジンが拒否する設定（1〜100 の外の `size`、lambda の和が 1 でない平滑化など）、`post_tag` の無い `pre_tag` とその逆、サーバーが知らない `suggest_mode`・`comparator`・`string_distance` の番号は、`INVALID_ARGUMENT` で拒否されます。単語が [`max_suggest_tokens`](configuration.md#indexquery_limits-セクション) より多い文字列と、組み合わせの探索が 10,000,000 手を超えるもの（`max_errors` か `token_limit` を下げるよう求めます）も同じです。索引が無いときは、検索と同じく `FAILED_PRECONDITION` で失敗します。この呼び出しは、`Suggest` と同じく、サーバーの時間の上限の下でブロッキング用のスレッドで動き、終わるまでサーバーの engine の読み取りのロックを持ちます。HTTP ゲートウェイの [`POST /v1/suggest_phrase`](http_gateway.md#句の修正候補) は、同じフィールドを JSON で受け（モード・順序・文字列の距離は名前で、`smoothing` はオブジェクトで受けます）、応答の例を示しています。

### SearchRequest フィールド

| フィールド | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `query` | `string` | いいえ | [Query DSL](../concepts/query_dsl.md) による統合クエリ（lexical 句とベクトル句）。未知のフィールドは `INVALID_ARGUMENT` で拒否される。`lexical_params` と `field_boosts` はその lexical 部分に適用される |
| `query_vectors` | `repeated QueryVector` | いいえ | 埋め込み済みのクエリベクトル。`query` と一緒に送ると、そのベクトル部分に追加される。lexical 句だけの `query` はハイブリッド検索になる（Issue #1366） |
| `limit` | `uint32` | いいえ | 最大結果件数（`0` はエンジンの既定値 10）。`offset + limit` がサーバの [`max_result_window`](configuration.md)（既定 10,000）を超える検索は `INVALID_ARGUMENT` で拒否される（Issue #1367） |
| `offset` | `uint32` | いいえ | スキップする結果件数。`limit` と合わせて `max_result_window` の対象になる |
| `fusion` | `FusionAlgorithm` | いいえ | ハイブリッド検索の Fusion アルゴリズム。未指定なら `k` 60 の RRF。範囲外のパラメータ（[FusionAlgorithm](#fusionalgorithm) を参照）は、ハイブリッド部分のない要求でも `INVALID_ARGUMENT` で拒否される（Issue #1540） |
| `lexical_params` | `LexicalParams` | いいえ | Lexical 検索パラメータ |
| `vector_params` | `VectorParams` | いいえ | ベクトル検索パラメータ |
| `field_boosts` | `map<string, float>` | いいえ | lexical 部分のフィールドごとのスコアブースト。キーはスキーマの lexical フィールド（または `_id`）でなければならず、未知のフィールドやベクトルフィールドは `INVALID_ARGUMENT` で拒否される（Issue #1374）。クエリで使っていない lexical フィールドは受け付けられ、効果は無い。各ブーストはそのフィールドのスコアに掛かり、有限で `0` 以上でなければならない（`-0` は拒否される）。`0` では一致した文書が lexical スコア `0` で残る。それ以外のブーストは `INVALID_ARGUMENT` で拒否される。フィールドとブーストは、`query` のない要求でも検査される（Issue #1540） |
| `highlight` | `HighlightParams` | いいえ | フィールドごとのハイライト済みフラグメントを要求する（Issue #1134） |
| `rescore` | `RescoreParams` | いいえ | 1 段目の上位の結果を late interaction で再採点する（Issue #1351） |
| `group_by` | `GroupByParams` | いいえ | 結果をフィールド値でグループ化する。指定すると `limit` と `offset` はグループの数を数える（Issue #1297） |
| `track_total_hits` | `TrackTotalHits` | いいえ | 一致する文書を数え、その数を `SearchResponse.total_hits` で返す（Issue #1472）。未指定なら数えない（[TrackTotalHits](#tracktotalhits) を参照） |
| `spell_correction` | `SpellCorrectionParams` | いいえ | 検索で見つかった文書が少ないとき `query` のスペルを修正し、見つかったものを `SearchResponse.spell_correction` で返す（Issue #1960）。未指定なら修正しない（[SpellCorrectionParams](#spellcorrectionparams) を参照） |
| `allow_partial_results` | `bool` | いいえ | 時間の上限で切れた検索が、`DEADLINE_EXCEEDED` で失敗せずに、集めたものを `SearchResponse` の `partial` の印付きで返す（Issue #1980）。既定は `false`。`SearchStream` は断る（[部分の結果](#部分の結果) を参照） |
| `distance` | `DistanceFrom` | いいえ | 各結果の、ある点からの距離を `SearchResult.distance` で返す。どの種類の検索でも使え、結果の順は変えない（Issue #2143。[DistanceFrom](#distancefrom) を参照） |

`query` または `query_vectors` のいずれか 1 つ以上を指定する必要があります。

### 3D 地理クエリ

3D ECEF の地理クエリは `SearchRequest.query` に渡す Lexical DSL 文字列で表現します。専用のメッセージ型はなく、コアライブラリで使用される DSL 形式がそのまま gRPC 経由でも動作します。5 種類の形式があります（構文の詳細は [Query DSL → 3D 地理クエリ](../concepts/query_dsl.md#3d-地理クエリgeo3d_) を参照）:

- `position:geo3d_distance(x, y, z, distance_m)` — `(x, y, z)` を中心とした最大距離（メートル単位）の球
- `position:geo3d_bbox(min_x, min_y, min_z, max_x, max_y, max_z)` — 3D 軸並行バウンディングボックス
- `position:geo3d_nearest(x, y, z, k)` — クエリのほかの句に合うドキュメントのうち、`(x, y, z)` に最も近い `k` 件
- `position:geo3d_polyline((x, y, z, ...), distance_m)` — 頂点 `(x, y, z)` を順につないだ線分から `distance_m` メートル以内
- `position:geo3d_polygon((x, y, z, ...), (x, y, z, ...), ...)` — 地球の中心から見た方向が多角形の内側（高さは問わない）。外周の頂点 `(x, y, z)` を先に、続けて各穴の頂点

`position` はフィールド名で、スキーマで宣言した実際の `Geo3d` 型フィールドに置き換えてください。すべての数値引数は符号付きの `double` 値で、`k` は符号なし整数です。

### QueryVector

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `vector` | `repeated float` | クエリベクトル。`NaN` や無限大の成分は、データによらず `INVALID_ARGUMENT` で拒否される（Issue #1573）。検索の対象のフィールドと次元が違うベクトルも同じく拒否される（Issue #1575。`fields` を参照） |
| `weight` | `float` | このベクトルの重み（デフォルト: 1.0。proto3 では未指定と区別できないため、`0` と `-0` も 1.0 として扱う）。それ以外の負の値と非有限値は `INVALID_ARGUMENT` で拒否される（Issue #1552） |
| `fields` | `repeated string` | 対象のベクトルフィールド。空の場合は、`VectorParams.fields` があればそのフィールド、なければ次元の一致するすべてのベクトルフィールド。ここで指定したフィールドや `VectorParams.fields` が選んだフィールドは、ベクトルと同じ次元でなければならず、そうでなければ、データによらず `INVALID_ARGUMENT` で拒否される（Issue #1575） |

### FusionAlgorithm

以下の 2 つのオプションを持つ `oneof` です。

- **RRF** (Reciprocal Rank Fusion): 各結果リストが `1 / (k + rank)` を足します（`rank` は 1 始まり）。`k`（`optional double`）は有限で `0` 以上でなければなりません。未設定の `k` は、HTTP ゲートウェイや MCP と同じく、また `fusion` を未設定にしたときと同じく `60` です。明示した `0` はそのまま使われます（Issue #1551）。
- **WeightedSum**: min-max 正規化した lexical スコアとベクトルスコアに、それぞれ `lexical_weight` と `vector_weight`（どちらも `optional float`）を掛けて足します。各重みは `[0, 1]` の範囲で、少なくとも一方が `0` より大きくなければなりません。未設定の重みは、HTTP ゲートウェイや MCP と同じく `0.5` なので、空の `WeightedSum` は両方に `0.5` を掛けます。明示した `0` はそのまま使われます（Issue #1551）。

Issue #1551 より前は、この 3 つのフィールドが proto3 の素のスカラーだったため、未設定の `k` は `0` として融合され、空の `WeightedSum` は拒否されていました。その proto から作ったクライアントは明示の `0` を送れない（proto3 は送らない）ので、その `0` は `60` または `0.5` として扱われます。今の proto から作ったクライアントが明示した `0` は、そのまま使われます。

それ以外の値は `INVALID_ARGUMENT` で拒否されます（Issue #1540）。以前は重みを `[0, 1]` に丸めていました。

### LexicalParams

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `min_score` | `float` | lexical スコアの下限。`0`（未設定）は閾値なし。lexical スコアは負にならないので、負の値も同じ。非有限値は、`query` のない要求でも `INVALID_ARGUMENT` で拒否される（Issue #1540） |
| `timeout_ms` | `optional uint64` | lexical の検索の時間の上限（ミリ秒）。超えると `DEADLINE_EXCEEDED` で失敗する。`allow_partial_results` を指定した検索は、集めたものを返す（[部分の結果](#部分の結果) を参照）。multi-term のクエリを展開する、field の語をたどる繰り返しにも効く。未設定または `0` は上限無し |
| `parallel` | `bool` | 並列検索を有効化 |
| `sort_by` | `SortSpec` | スコアの代わりに、フィールドまたは距離でソート |

### SortSpec

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `field` | `string` | ソート対象のフィールド名。`_id` か、保存されたフィールドを指定する。`center` のない空文字列はスコアでソートすることを意味する。無いフィールド、保存しないフィールド、ベクトルのフィールドは `INVALID_ARGUMENT` で拒否される。古いサーバーは、書き込んだ順に結果を返していた（Issue #2143） |
| `order` | `SortOrder` | `SORT_ORDER_ASC`（昇順。`center` があれば近い順）または `SORT_ORDER_DESC`（降順）。ほかの値は、`field` が空のときも `INVALID_ARGUMENT` で拒否されます。古いサーバーは昇順に並べていました（Issue #1476） |
| `center` | `optional DistanceCenter` | `Geo`・`Geo3d` フィールドの点と、この基準点との距離でソートし、距離を `SearchResult.distance` で返す（Issue #2143）。点には大小の順がないので、これらのフィールドでは必須。規則は[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)を参照 |

`query` か `query_vectors` にベクトルの部分がある検索の結果は、スコア順に並びます。そのため、スコア順以外の `sort_by` は `INVALID_ARGUMENT` で拒否されます（Issue #2143）。古いサーバーは `sort_by` を無視し、スコア順に返していました。

### DistanceFrom

各結果の距離を、どこから測るかを表します（Issue #2143）。結果の順は変えません。距離の順に並べるのは `center` のある `sort_by` で、リクエストに `distance` がなければ、並べ替えに使った距離を返します。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `field` | `string` | 保存された `Geo` または `Geo3d` のフィールド。複数の点を持つドキュメントは、最も近い点で測る |
| `center` | `DistanceCenter` | 距離の基準点。必須 |

**DistanceCenter**（`oneof point`）:

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `geo` | `GeoPoint` | `Geo` フィールド用。`latitude` と `longitude`（度）。距離は地表に沿って測る |
| `geo3d` | `Geo3dPoint` | `Geo3d` フィールド用。`x`・`y`・`z`（メートル）。距離は直線で測る |

点を保存していないフィールド、フィールドと種類の違う基準点、`point` のない基準点、範囲の外か有限でない座標は、`sort_by` でも `INVALID_ARGUMENT` で拒否されます。

### VectorParams

`vector_params` は、リクエストのベクトル部分に適用されます。ベクトル部分とは、`query_vectors` と `query` に含まれるベクトル句です（Issue #1342、#1366）。`query_vectors` も `query` も無いリクエストは `INVALID_ARGUMENT` で拒否されます。`query` にベクトル句が含まれるかは、パースしないとサーバには分かりません。ベクトル部分になりうるのがベクトル句を含まない `query` だけのリクエストでは、`vector_params` は効果を持ちません。それ以外の値は、効くか `INVALID_ARGUMENT` で拒否されるかのどちらかです。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `fields` | `repeated string` | フィールドを指定していないクエリベクトルで検索するベクトルフィールド（完全一致の名前）。クエリベクトル自身の `fields` が優先され、DSL のベクトル句は必ず自分のフィールドを指定するため、検索に使われる `query_vectors` のうちフィールドを指定していないものが1本も無ければ拒否されます。未知の名前も、選ばれた先のクエリベクトルと次元の違うフィールドも拒否されます（Issue #1575）。空なら、次元の一致するすべてのベクトルフィールドを検索します。 |
| `score_mode` | `VectorScoreMode` | `WEIGHTED_SUM`, `MAX_SIM`, または `LATE_INTERACTION`。それ以外の値は拒否されます。 |
| `overfetch` | `float` | フィールドごとの index クエリは、スコアを結合する前に `ceil(limit * overfetch)` 件の候補を取得します。`0`（未指定）は既定値の `2.0`、`(0, 1]` の値は overfetch 無効を意味します。負の値や非有限値は拒否されます。 |
| `min_score` | `float` | フィールドごとの類似度の下限で、クエリやフィールドの重みを掛ける前の値と比べます。`0`（未指定）は閾値なしです。類似度は負にならないので、負の値も同じです。類似度の範囲はフィールドのメトリックによります（[Vector スコアリング](../laurus/scoring.md#vector-スコアリング)を参照）。非有限値は拒否されます。 |
| `rerank_factor` | `optional uint32` | Stage 2 rerank の widening 係数（Issue #481）。`rerank_storage` を有効にしたフィールドに対してこの値を設定すると、サーバは int8/PQ 候補取得を `top_k * rerank_factor` まで広げ、元の完全精度ベクトルで再スコアしてから上位 `top_k` を返します。#932 以降 3 つのベクトルインデックスタイプ（HNSW・Flat・IVF）すべてで反映されます。セグメントが単一フィールドしか持たない場合はフィールド指定なしのクエリでも適用されます（Issue #1388）。`rerank_storage = "F32"` を設定していないフィールドでは silent に int8 ランキングへフォールバックします — f32 情報を復元することはできません。`0` または省略で rerank 無効。 |
| `ef_search` | `optional uint32` | HNSW の `ef_search` 候補リストサイズをクエリ単位で上書き（Issue #644）。PQ → SQ → f32 の3段 rerank チェーン（Issue #673）も、この値がゲートとなります。`rerank_storage` を有効にした PQ フィールドで `ef_search` を `top_k * rerank_factor` より広く設定すると、グラフが計算した候補集合全体を安価な int8 段で再ランキングしてから exact 段の狭い予算を切り出すようになります（`rerank_storage` サイドカーから導出、追加設定不要）。`0` は拒否されます。HNSW 以外のフィールドでは無視されます。 |

### HighlightParams

指定したフィールドのハイライト済みフラグメントを要求します（Issue #1134）。ハイライトは `SearchRequest.query`（DSL クエリの lexical 節）— つまり lexical スコアリングを駆動するのと同じクエリ — によって行われます。`filter_query` はハイライト対象の語を提供せず、lexical クエリを持たない Vector-only のリクエストはハイライトを生成しません。`stored: true` のテキストフィールドのみハイライト可能で、それ以外のフィールド名は黙ってスキップされます。詳細な意味論は[ハイライト](../laurus/highlighting.md)を参照してください。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `fields` | `repeated string` | ハイライト対象の保存済みテキストフィールド。必須 — 未設定または空の場合は `INVALID_ARGUMENT` で拒否される |
| `max_fragments` | `optional uint32` | フィールドあたりの最大フラグメント数（デフォルト: 5）。`0` は拒否される |
| `fragment_size` | `optional uint32` | フラグメントの目標文字数（デフォルト: 150）。`0` は拒否される |
| `tag` | `optional string` | マッチを囲む HTML タグ（デフォルト: `"mark"`）。空文字列は未設定として扱われる |
| `css_class` | `optional string` | タグに追加する CSS クラス。空文字列は未設定として扱われる |
| `require_field_match` | `optional bool` | ハイライト対象フィールドを対象とするクエリ語のみを使う（デフォルト: `true`） |
| `max_analyzed_chars` | `optional uint64` | フィールドのテキストのうち解析する最大文字数（デフォルト: 1,000,000） |
| `return_entire_field_if_no_highlight` | `optional bool` | マッチがない場合にフィールド全体を1つのフラグメントとして返す（デフォルト: `false`） |

### Highlights

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `fragments` | `repeated string` | 1 フィールド分のハイライト済みフラグメント（最も良いフラグメントが先頭） |

### RescoreParams

1 段目（lexical・vector・ハイブリッド）の上位 `window_size` 件を、`MultiVector`
フィールドに対する ColBERT 型の late interaction で並べ替えます（Issue #1351）。
採点と並び順の規則は
[late interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore)
を参照してください。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `window_size` | `optional uint32` | 再採点する 1 段目の上位の件数。1〜10,000。未設定なら 100 |
| `late_interaction` | `LateInteractionRescore` | 再採点の方法（`oneof`、必須） |

**LateInteractionRescore:**

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `field` | `string` | `MultiVector` フィールド |
| `vectors` | `VectorArrayValue` | クエリのトークンベクトル。文書の値と同じく行ごとに詰める（フィールドの次元のベクトルを 1〜1,024 本）。`vectors` と `text` のどちらか一方が必須 |
| `text` | `string` | クエリのテキスト。フィールドのトークン単位のエンベッダー（`candle_colbert`）が埋め込む |

値はエンジンが検査します。範囲外の window、`MultiVector` でないフィールド、
ベクトルの本数や次元の誤り、トークン単位のエンベッダーがないフィールドへの
テキスト、`lexical_params.sort_by` との併用は、`INVALID_ARGUMENT` で拒否されます。
`late_interaction` やクエリのない `RescoreParams` も同じです。

### GroupByParams

順位付けした結果（融合と再採点の後）のうち、フィールド値が同じものを 1 つの
グループにまとめ、各グループの最上位の結果の順に並べます（Issue #1297）。規則は
[検索結果のグループ化](../concepts/search/result_grouping.md)を参照してください。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `field` | `string` | `_id`、または単一値で保存され `doc_values` が有効な `Text`・`Integer`・`Float`・`Boolean`・`DateTime` のフィールド。値のない結果は単独のグループになる |
| `group_size` | `optional uint32` | 1 グループに残す結果の数。返る結果を含めて 1〜100。未設定は 1 |

値はエンジンが検査します。グループ化に使えないフィールド、1〜100 の範囲外の
`group_size`、10,000 を超える `offset + limit` は、`INVALID_ARGUMENT` で拒否
されます。

### TrackTotalHits

検索が一致をいくつまで数えるかを決めます（Issue #1472）。`oneof mode` のフィールドのどれか 1 つを指定します。`track_total_hits` を指定しないとき、`exact: false` のとき、`mode` のないメッセージのときは数えず、コストもかかりません。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `up_to` | `uint64` | この数まで一致を正確に数える。この数以上なら総数は下限になり、`value` は `up_to`、`relation` は `TOTAL_HITS_RELATION_AT_LEAST`。`0` は `INVALID_ARGUMENT` で拒否される |
| `exact` | `bool` | `true` はすべての一致を正確に数える。`false` は数えない |

数えることにはコストがあります。数えた件数が上限に届くまで、検索は block-max の打ち切りが読み飛ばす文書を読み飛ばせません。そのため、一致の多いクエリでは、上限が大きいほど、また `exact` では遅くなります。検索の種類ごとに何を数えるか（lexical 検索は正確に、または下限として、ベクトル検索とハイブリッド検索は下限として、`group_by` ではグループではなく文書を数える）は、[総ヒット数](../laurus/engine.md#総ヒット数)を参照してください。

### SpellCorrectionParams

検索がクエリのスペルをどう修正するかを決めます（Issue #1960）。`laurus` クレートの `SpellCorrection` にあたります。[検索の中のスペル修正](../laurus/spelling_correction.md#検索の中のスペル修正)を参照してください。検索は、`track_total_hits` の指定によらず、しきい値が求めるところまで一致を数えます。件数が `suggest_below` 未満なら、`query` の各語がそのフィールドのタームから候補を受け、語を候補で置き換えたクエリ（collation）で検索して、文書が見つかるかを確かめます。まず各語の最もよい候補で、次に候補のほかの組み合わせで、よい順に、`max_collation_tries` 回の試しと `max_collations` 個の collation が見つかるまで試します（Issue #1991。[試す collation](../laurus/spelling_correction.md#試す-collation) を参照）。未指定のフィールドは `laurus` の既定値になります。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `field` | `optional string` | フィールドの無い語を調べる、索引つきの Text フィールド。未指定ならスキーマの最初のデフォルトのフィールド |
| `suggest_below` | `optional uint64` | 検索の件数がこれ未満のとき、語が候補を受ける。ハイブリッド検索の件数はベクトルの一致も数える。未指定なら 10 |
| `replace_below` | `optional uint64` | 検索の件数がこれ未満で、collation で文書が見つかったとき、応答の `results` と `total_hits` を、最初に見つかった collation のものにする。未指定なら 0 で、置き換えない |
| `num_sug` | `optional uint32` | 語ごとの候補の最大数（1 以上）。未指定なら 1 |
| `suggest_mode` … `comparator` | | スペルチェッカーの設定。型・番号・既定値は [`Suggest`](#suggest) の要求と同じ（フィールド 5〜14） |
| `max_collations` | `optional uint32` | 返す collation の数の上限（1 以上）。どれも文書を見つけたもの。未指定なら 1 |
| `max_collation_tries` | `optional uint32` | 候補の組み合わせを、よい順にいくつ取り出して試すか（1 以上）。`query` を変える組み合わせはそれぞれ検索する。組み合わせを増やすには、語に 2 つ以上の候補（`num_sug`）が要る。未指定なら 1 |
| `string_distance` | `StringDistance` | [`Suggest`](#suggest) の要求と同じ（フィールド 17、Issue #1994） |
| `break_words` | `bool` | 語を、そのフィールドのターム 2 つに分ける候補も出すか（"icecream" を "ice cream" に。collation では句にする）。Solr の `WordBreakSolrSpellChecker` と同じ（フィールド 18、Issue #1998。[語の分割と結合](../laurus/spelling_correction.md#語の分割と結合)）。既定は false |
| `combine_words` | `bool` | 隣り合う 2 語を、そのフィールドのターム 1 つにつなぐ候補も出すか（"ice cream" を "icecream" に。フィールド 19、Issue #1998）。既定は false |
| `language_model` | `CollationLanguageModel` | 試す collation を、Solr の順位の代わりに、shingle のフィールドの n-gram の言語モデルの点の順に並べる。単語の 2 つの修正候補のうち、次の単語に合うほうを先に試す（フィールド 20、Issue #2004。[言語モデルの順](../laurus/spelling_correction.md#言語モデルの順)）。未設定なら Solr の順のまま |
| `readings` | `bool` | `language_model` があるとき、各単語に、そのフィールドで同じ読みの語も修正候補に出すかどうか。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（フィールド 21、Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)）。既定は false |

`CollationLanguageModel` は、`laurus` クレートの同じ名前の型にあたります。未設定のフィールドは既定値になります。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `field` | `string` | n-gram を数える shingle の索引つきの Text フィールド。クエリのフィールドと同じトークナイザーとフィルターに、unigram も出す shingle フィルターを加えて解析する |
| `smoothing` | `Smoothing` | [`SuggestPhrase`](#suggestphrase) の要求と同じ。未設定なら discount 0.4 の stupid backoff |
| `real_word_error_likelihood` | `optional float` | 書いたままの単語の channel の点。0 より大きい。未設定なら 0.95 |
| `max_errors` | `optional float` | collation が変える単語の最大数。1 以上なら数、1 未満ならクエリの単語の数に対する割合で、少なくとも 1。未設定ならすべての単語 |
| `gram_size` | `optional uint32` | 点を付ける n-gram の最大の長さ。1 以上。未設定なら、フィールドの shingle フィルターの `max_shingle_size`。shingle フィルターが無ければ 1 |
| `separator` | `optional string` | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。空は不可。未設定なら空白 1 つ |
| `confidence` | `optional float` | 書いたままのクエリの点にこれを掛けた値を超える collation だけを試す。0 以上。`SuggestPhrase` の `confidence` と同じ（フィールド 7、Issue #2019）。未設定なら制限なし。`readings` のときは 1 |

値はエンジンが確かめます。索引つきの Text フィールドでない `field`、エンジンが拒否する設定（0 の `max_collations`・`max_collation_tries` を含む）、`field` が索引つきの Text フィールドでないか、エンジンが拒否する設定を持つ `language_model`、サーバーが知らない `suggest_mode`・`comparator`・`string_distance` の番号は、何も検索する前に `INVALID_ARGUMENT` で拒否されます。調べる語が [`max_suggest_tokens`](configuration.md#indexquery_limits-セクション) より多い `query` と、サーバーの [`max_collation_tries`](configuration.md#indexquery_limits-セクション)（既定 100）より大きい `max_collation_tries` も同じです。

### SpellCorrectionResult

検索のスペル修正で見つかったもの（Issue #1960）。`SearchResponse.spell_correction` に入ります。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `suggestions` | `repeated TokenSuggestions` | 調べたクエリの語ごとの候補。クエリの中の順で、それぞれ `field` と `query` の中のバイトの位置を持つ。検索で十分な文書が見つかり、候補を求めなかったときは空。`SUGGEST_MODE_ALWAYS` では、Solr と同じく、索引にある語はそれ自身を最初の候補にする |
| `replaced` | `bool` | 応答の `results` と `total_hits` が、最初の collation のものか |
| `collations` | `repeated Collation` | 文書を見つけた collation。よい順に、`max_collations` 個まで（Issue #1991）。検索で十分な文書が見つかり候補を求めなかったときと、試したどの collation も文書を見つけなかったときは空 |

フィールド 2 と 3（Issue #1991 の前の、1 つの collation とその件数）は reserved です。

### Collation

文書を見つけた collation（Issue #1991）。

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `query` | `string` | 語のいくつかを候補で置き換えたクエリ |
| `total_hits` | `optional TotalHits` | `track_total_hits` のとおりに数えた件数。求めないときは入らない。2 つの部分の結果を合わせる hybrid のクエリでは、試した語の部分だけの件数 |
| `corrections` | `repeated Correction` | 置き換えた語。クエリの中の順で、それぞれ解析した形の `token`、クエリの中のバイトの位置（`start_offset`・`end_offset`、`uint64`）、その場所に置いた候補の `word` を持つ |

### TotalHits

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `value` | `uint64` | 一致する文書の数、またはその下限 |
| `relation` | `TotalHitsRelation` | `TOTAL_HITS_RELATION_EXACT` は `value` が一致する文書の数であることを、`TOTAL_HITS_RELATION_AT_LEAST` は少なくとも `value` 件の文書が一致することを表す |

### SearchResult

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `id` | `string` | 外部ドキュメント ID |
| `score` | `float` | 関連度スコア。再採点した結果では late interaction（MaxSim）のスコア |
| `document` | `Document` | ドキュメントの内容 |
| `highlights` | `map<string, Highlights>` | `SearchRequest.highlight.fields` で指定したフィールドごとのハイライト済みフラグメント。ハイライトがないフィールドはこのマップに現れない |
| `group_key` | `Value` | `group_by` を指定したとき、この結果のグループが共有する値。グループ化しない検索と、値のない結果では未設定 |
| `inner_hits` | `repeated SearchResult` | `group_by` を指定したとき、グループの 2 番目以降の結果（順位の順）。各結果は同じ `group_key` を持ち、自身の `inner_hits` は持たない |
| `distance` | `optional double` | リクエストの `distance` の基準点（なければ `sort_by` の基準点）から、ドキュメントの最も近い点までの距離（メートル、Issue #2143）。リクエストにどちらもないときと、点のないドキュメントでは未設定 |

### 例

```json
{
  "query": "body:rust",
  "query_vectors": [
    {"vector": [0.1, 0.2, 0.3], "weight": 1.0}
  ],
  "limit": 10,
  "fusion": {
    "rrf": {"k": 60}
  },
  "field_boosts": {
    "title": 2.0
  }
}
```

### 例: 距離によるソート

東京駅に近いカフェから順に、距離を付けて返します。

```json
{
  "query": "category:cafe",
  "limit": 10,
  "lexical_params": {
    "sort_by": {
      "field": "location",
      "center": {"geo": {"latitude": 35.6812, "longitude": 139.7671}}
    }
  }
}
```

### 例: ハイライト

```json
{
  "query": "body:rust",
  "limit": 10,
  "highlight": {"fields": ["body"], "max_fragments": 2, "tag": "em"}
}
```

マッチしたヒットの `SearchResult` は以下のようになります。

```json
{
  "id": "doc1",
  "score": 1.2,
  "document": {"fields": {"body": {"text_value": "Rust is great"}}},
  "highlights": {"body": {"fragments": ["<em>Rust</em> is great"]}}
}
```

### 例: 再採点

ハイブリッドの 1 段目の上位 100 件を、`body_colbert` の ColBERT エンベッダーで
再採点します。

```json
{
  "query": "body:lifetimes body_vec:\"how do lifetimes work\"",
  "limit": 10,
  "rescore": {
    "window_size": 100,
    "late_interaction": {"field": "body_colbert", "text": "how do lifetimes work"}
  }
}
```

テキストの代わりに、計算済みのクエリのトークンベクトルを渡す場合:

```json
{
  "late_interaction": {
    "field": "body_colbert",
    "vectors": {"dimension": 2, "values": [1.0, 0.0, 0.0, 1.0]}
  }
}
```

### 例: グループ化

`AddDocuments` で chunk として登録した文書は `_id` を共有します。`_id` で
グループ化すると、各文書が 1 回ずつ、その chunk を最大 1 件添えて返ります。

```json
{
  "query": "body:rust",
  "limit": 10,
  "group_by": {"field": "_id", "group_size": 2}
}
```

各 `SearchResult` は、グループの最上位の chunk になります。

```json
{
  "id": "manual",
  "score": 0.012571429,
  "document": {"fields": {"body": {"text_value": "Rust ownership rules for Rust programs"}}},
  "group_key": {"text_value": "manual"},
  "inner_hits": [
    {
      "id": "manual",
      "score": 0.012359549,
      "document": {"fields": {"body": {"text_value": "Borrowing in Rust"}}},
      "group_key": {"text_value": "manual"}
    }
  ]
}
```

---

## 時間の上限と取り消し

`Search`・`SearchStream`・`SearchBatch`・`Suggest`・`SuggestPhrase` は、どれも server の時間の上限
`server.search_timeout_ms`（既定 30 秒、`0` で無し。[設定](configuration.md) を参照）の下で
走ります。上限は server が呼び出しを始めた時点から数え、インデックスを待つ時間も含みます
（Issue #1965）。上限を超えた呼び出しは仕事を止め、インデックスを放し、`DEADLINE_EXCEEDED`
で失敗します:

```text
Deadline exceeded: the request ran past the server's time limit of 30000 ms; raise server.search_timeout_ms (--search-timeout-ms, LAURUS_SEARCH_TIMEOUT_MS), or set it to 0 for none
```

`SearchBatch` は、全部の問いを 1 つの上限の下で走らせます。呼び出しは、client が取り消した
とき、接続が切れたとき、client 自身の期限（`grpc-timeout`）が先に来たときにも止まります。
最後の場合は tonic が `CANCELLED`（`Timeout expired`）で呼び出しを終えますが、期限を自分で
数える gRPC の client は、その前に自分の誤りで呼び出しを終えているので、これを見ません。
lexical の `timeout_ms` を超えた検索も、`timeout_ms` を名指して `DEADLINE_EXCEEDED` で
失敗します。

### 部分の結果

要求で `allow_partial_results` を指定した検索は、時間の上限で切れたとき、失敗せずに
それまでに集めた hit を返します（Issue #1980）。そのとき `SearchResponse.partial` は
`true` になり、`partial_reason` は上限と切れた段を名指します（例:
`the request ran past 90% of the server's time limit of 30000 ms while scanning postings`）。
要求が `total_hits` を求めていれば、切れ目で数えるのが止まったとき、件数は下限
（`TOTAL_HITS_RELATION_AT_LEAST`）になります。highlight の途中で切れたときは、
exact のままです。

- **上限:** こうした検索は `server.search_timeout_ms` の 90% で止まり、残りの時間で
  頁の文書を読んで応答します。呼び出しそのものは、そのときまでに仕事が終わって
  いなければ、これまでどおり 100% の上限で `DEADLINE_EXCEEDED` になります。
  インデックスを待つ間や、待っている間は止まらない埋め込みの間に 100% を超えた
  とき、頁の読み込みが残りの時間を超えたときです。lexical の `timeout_ms` でも切れます。部分の結果を
  求めない検索は、これまでどおり 100% の上限まで走ります。
- **返すもの:** 結果は、調べた範囲で正しいものです。どの結果も一致し、調べた範囲の中で
  正しい順に並びます。途中までの仕事では誤った結果になる段（filter、語の展開
  （wildcard・prefix・regexp・fuzzy）、並列の Boolean の問い、複数の query vector や
  複数の field で点を足し合わせる vector の検索）は、代わりに何も返しません。段ごとの
  扱いは engine の [部分の結果](../laurus/engine.md#部分の結果) を参照してください。
- **しないこと:** 取り消された呼び出しや、client が去った呼び出しは、部分の結果に
  なりません。`Suggest` と `SuggestPhrase` は上限で失敗します。
- **`SearchBatch` の各問い**は、それぞれの `allow_partial_results` を読み、それぞれの
  印を持ちます。部分の結果を求めずに切れた問いは、これまでどおり batch 全体を失敗させます。
- **`SearchStream`** は、メッセージに印を付ける場所がないので、`allow_partial_results`
  を `INVALID_ARGUMENT` で断ります。

## エラーハンドリング

gRPC エラーは標準の `Status` コードとして返されます。

| Laurus エラー | gRPC ステータス | 発生条件 |
| :--- | :--- | :--- |
| Schema / Query / Field / Invalid argument / JSON | `INVALID_ARGUMENT` | 不正なリクエストまたはスキーマ、エンジンが使えないスキーマ（定義のないアナライザーなど）、クエリ内の不明なフィールド、`offset + limit` が `max_result_window` を超える検索、[`[index.query_limits]`](configuration.md#indexquery_limits-セクション) の上限を超える検索・suggest、2 編集を超える fuzzy の語 |
| インデックス未オープン | `FAILED_PRECONDITION` | `CreateIndex` の前に RPC が呼び出された場合 |
| 書き込みの停止 | `FAILED_PRECONDITION` | それ以前の書き込みが write-ahead log への追記以降に失敗した後の、書き込み・コミット・フィールド変更。サーバーを再起動するとログが再生され、レコードがログに完全に届いていればその書き込みが丸ごと適用され、届いていなければ適用されません（[失敗した書き込み](../laurus/persistence.md#失敗した書き込み)を参照）。呼び出しがキャンセルされても、期限が切れても、クライアントが切断しても、書き込みは止まりません。その呼び出しの各ドキュメントは、すべて適用されているか、まったく書かれていないかのどちらかです |
| 残った store | `FAILED_PRECONDITION` | `store/` があり `schema.toml` がないデータディレクトリで `CreateIndex` が呼び出された場合 |
| インデックスが既に存在 | `ALREADY_EXISTS` | `CreateIndex` が 2 回呼び出された場合、ほかのプロセスが作成したインデックスに対して呼び出された場合、ほかのプロセスがデータディレクトリでインデックスを作成または open している間に呼び出された場合 |
| 時間の上限の超過 | `DEADLINE_EXCEEDED` | `server.search_timeout_ms` か lexical の `timeout_ms` を超えた検索・suggest（[時間の上限と取り消し](#時間の上限と取り消し) を参照）。[部分の結果](#部分の結果)を求めた検索が、呼び出しの上限の前に切れたときを除く |
| 取り消し | `CANCELLED` | client が取り消したか、接続が切れた検索・suggest |
| 未実装 | `UNIMPLEMENTED` | まだサポートされていない機能 |
| 内部エラー | `INTERNAL` | I/O、ストレージ、または予期しないエラー、読み込めない Lindera 辞書 |

# HTTP ゲートウェイ

HTTP ゲートウェイは Laurus 検索エンジンへの RESTful HTTP/JSON インターフェースを提供します。gRPC サーバーと並行して動作し、リクエストを内部的にプロキシします。

```text
Client (HTTP/JSON) --> HTTP Gateway (axum) --> gRPC Server (tonic) --> Engine
```

## HTTP ゲートウェイの有効化

`http_port` を設定するとゲートウェイが起動します。

```bash
# CLI 引数で指定
laurus serve --http-port 8080

# 環境変数で指定
LAURUS_HTTP_PORT=8080 laurus serve

# 設定ファイルで指定
laurus serve --config config.toml
# （[server] セクションで http_port を設定）
```

`http_port` が未設定の場合、gRPC サーバーのみが起動します。

## エンドポイント

| メソッド | パス | gRPC メソッド | 説明 |
| :--- | :--- | :--- | :--- |
| GET | `/v1/health` | `HealthService/Check` | ヘルスチェック |
| POST | `/v1/index` | `IndexService/CreateIndex` | 新しいインデックスを作成 |
| GET | `/v1/index` | `IndexService/GetIndex` | インデックスの統計情報を取得 |
| GET | `/v1/schema` | `IndexService/GetSchema` | インデックスのスキーマを取得 |
| POST | `/v1/schema/fields` | `IndexService/AddField` | フィールドを動的に追加 |
| DELETE | `/v1/schema/fields/{name}` | `IndexService/DeleteField` | スキーマからフィールドを削除 |
| PATCH | `/v1/schema/fields/{name}` | `IndexService/UpdateField` | フィールドの型やオプションを変更 |
| PUT | `/v1/documents/{id}` | `DocumentService/PutDocument` | ドキュメントの Upsert |
| POST | `/v1/documents/{id}` | `DocumentService/AddDocument` | ドキュメントの追加（チャンク） |
| GET | `/v1/documents/{id}` | `DocumentService/GetDocuments` | ID でドキュメントを取得 |
| DELETE | `/v1/documents/{id}` | `DocumentService/DeleteDocuments` | ID でドキュメントを削除 |
| POST | `/v1/documents:bulk` | `DocumentService/PutDocuments` / `AddDocuments` | ドキュメントのバルクインジェスト（`?mode=put\|add`、既定は `put`） |
| POST | `/v1/commit` | `DocumentService/Commit` | 保留中の変更をコミット |
| POST | `/v1/flush_wal` | `DocumentService/FlushWal` | full commit なしでバッファされた WAL レコードを durable 化 |
| POST | `/v1/search` | `SearchService/Search` | 検索（単発） |
| POST | `/v1/search/stream` | `SearchService/SearchStream` | 検索（Server-Sent Events） |
| POST | `/v1/search/batch` | `SearchService/SearchBatch` | 複数の検索を 1 回のリクエストで実行 |
| POST | `/v1/suggest` | `SearchService/Suggest` | 文字列の各語のスペル修正の候補を提案 |
| POST | `/v1/suggest_phrase` | `SearchService/SuggestPhrase` | shingle のフィールドから文字列全体の修正候補を提案 |

## API の使用例

### ヘルスチェック

```bash
curl http://localhost:8080/v1/health
```

### インデックスの作成

```bash
curl -X POST http://localhost:8080/v1/index \
  -H 'Content-Type: application/json' \
  -d '{
    "schema": {
      "dynamic_field_policy": "dynamic",
      "fields": {
        "title": {"text": {"indexed": true, "stored": true, "term_vectors": true}},
        "body": {"text": {"indexed": true, "stored": true, "term_vectors": true}}
      },
      "default_fields": ["title", "body"]
    }
  }'
```

`dynamic_field_policy` は省略可能なキーで、スキーマに宣言されていないフィールドの扱いを制御します。指定できる値は `"strict"` / `"dynamic"`（デフォルト）/ `"ignore"` の 3 種類です。`null` はキーの省略と同じで、ほかの値（文字列でない値を含む）は 400 で拒否されます（Issue #1473）。詳細および `"dynamic"` での情報損失に関する警告は [スキーマとフィールド](../concepts/schema_and_fields.md#動的スキーマ) を参照してください。

`schema` はオブジェクト、`default_fields` は文字列の配列、`analyzers` と `embedders` はオブジェクトでなければなりません。アナライザーの `char_filters` と `token_filters` は配列です。これらのキーの `null` は省略と同じです。`"default_fields": "title"` や `"default_fields": [1, "title"]` などそれ以外の値は 400 で拒否され、インデックスは作られません（Issue #1524）。この修正より古いサーバーは、そうした値を省略として読むか、文字列でない要素を捨てていました。

アナライザーの文字フィルター・トークナイザー・トークンフィルターは、[スキーマフォーマット → アナライザ](../laurus-cli/schema_format.md#アナライザ) と同じ形（例: `{"type": "stop", "words": ["new,york", "the"]}`）で書き、サーバーは `schema.toml` と同じ規則で読みます（Issue #1478）。どれもオブジェクトで、入れ子は 8 段までです。必須のキーがない、`type` が未知、コンポーネントが取らないキーがある（引数を取らないコンポーネントも同じで、`lowercase` フィルターの `"words"` などが当たります。Issue #1700）、`"min_gram": "2"` や `"words": "a,b"` のように値の型が違う、といった場合は 400 で拒否され、インデックスは作られません。メッセージはアナライザーとコンポーネントを名指しします（例: `Analyzer 'a': token_filters[0]: invalid type: string "a,b", expected a sequence`）。`2.0` のような整数値も整数のパラメータに使え、`null` はキーの省略と同じです。そのため、コンポーネントが取らないキーでも、値が `null` なら報告しません。`GET /v1/schema` は、同じ形でデフォルト値を埋めてコンポーネントを返すので、その応答をそのまま投げ直せます。この修正より古いサーバーは、配列をカンマ区切りの 1 つの文字列にしてから分け直していたので、カンマを含むストップワードは 2 語に分かれ、各語の前後の空白は削られました。また、配列の中や mapping の値の文字列でない値を捨て、数値に `"2"` を受け付け、`"False"` のような書き間違えた真偽値をデフォルト値として読み、すべてのパラメータを文字列で返していました。mapping の各項目は、コンポーネントの一番上の階層に並べて返していました。

`embedders` の各エンベッダーは、[スキーマフォーマット → エンベダー](../laurus-cli/schema_format.md#エンベダー) と同じ形（例: `{"type": "candle_colbert", "model": "colbert-ir/colbertv2.0", "query_maxlen": 32}`）で書き、サーバーは `schema.toml` と同じ規則で読みます（Issue #1702）。オブジェクトで、入れ子は 8 段までです。`model` がない、`type` が未知、タイプが取らないキーがある（書き間違えた `"doc_max_len"` や、`precomputed` のエンベッダーの `"model"` など）、`"query_maxlen": "32"` や `"model": true` のように値の型が違う、といった場合は 400 で拒否され、インデックスは作られません。メッセージはエンベッダーを名指しします。`32.0` のような整数値も `query_maxlen` と `doc_maxlen` に使え、`null` はキーの省略と同じです。`GET /v1/schema` は同じ形でエンベッダーを返すので、その応答をそのまま投げ直せます。この修正より古いサーバーは、`"32"` を数値の 32 として、`123` や `true` を文字列として保存し、タイプが取らないキーを捨てて、200 を返していました。たとえば次のようになります。

```bash
curl -X POST http://localhost:8080/v1/index \
  -H 'Content-Type: application/json' \
  -d '{"schema": {"fields": {"body": {"text": {}}}, "embedders": {"colbert": {"type": "candle_colbert", "model": "colbert-ir/colbertv2.0", "doc_max_len": 300}}}}'
# => {"error":{"code":400,"message":"Embedder 'colbert': unknown field `doc_max_len`, expected one of `model`, `revision`, `query_maxlen`, `doc_maxlen`"}}
```

本文のスキーマのうち、コンポーネントとエンベッダー以外（アナライザーの `char_filters`・`tokenizer`・`token_filters` のキー、フィールドのオプション、スキーマの一番上の階層）は gateway が自分で読み、そこでも取らないキーを拒否します。たとえば `text` のフィールドのオプションの `"indexd"` がこれに当たります（[リクエスト/レスポンス形式](#リクエストレスポンス形式) を参照、Issue #1706）。

読めてもエンジンが使えないスキーマも 400 で拒否され、インデックスは作られません（Issue #1730）。定義のない `analyzer` を指定したテキストフィールド、設定の誤ったアナライザー（誤った正規表現、大小が逆の `ngram` の範囲、未知の `mode`・`form`・`stem_type`）、宣言のない、またはフィールドに合わない `embedder` を指定したベクトルフィールドが当たります。メッセージはフィールドを名指しし、`POST /v1/schema/fields` も同じように返します。読み込めない Lindera 辞書は 500 です。この修正より古いサーバーは、`POST /v1/index` でこれらすべてに 500 を返していました。たとえば次のようになります。

```bash
curl -X POST http://localhost:8080/v1/index \
  -H 'Content-Type: application/json' \
  -d '{"schema": {"fields": {"body": {"text": {"analyzer": "trigram"}}}, "analyzers": {"trigram": {"tokenizer": {"type": "ngram", "min_gram": 3, "max_gram": 2}}}}}'
# => {"error":{"code":400,"message":"Invalid argument: Failed to resolve analyzer for field 'body': max_gram (2) must be >= min_gram (3)"}}
```

データディレクトリに `store/` があり `schema.toml` がない場合、リクエストは 412 で拒否され、何も書き込まず何も削除しません。`store/` に以前のインデックスのドキュメントが残っている可能性があるためです（Issue #1560）。そのインデックスを開くには `schema.toml` を戻してサーバーを再起動し、新しいインデックスを作るには `store/` を削除してください。このチェックより前のサーバーは、そのような `store/` を新しいインデックスのストレージとして開き、そのドキュメントを返していました。

### インデックス統計情報の取得

```bash
curl http://localhost:8080/v1/index
```

### スキーマの取得

```bash
curl http://localhost:8080/v1/schema
```

インデックスが無いときは、インデックスを必要とするほかのルートと同じく、412 で `{"error":{"code":412,"message":"No index is open"}}` を返します（Issue #1724）。この修正より古いサーバーは 500 を返し、無い `schema.toml` の OS のエラーを 2 回重ねていました。

レスポンスの `text` / `integer` / `float` / `boolean` / `date_time` / `geo` / `geo3d` / `bytes` オプションには常に `multi_valued` が含まれます（例: `"location": {"geo": {"indexed": true, "stored": true, "multi_valued": true, "doc_values": true}}`、`"seen_at": {"date_time": {"indexed": true, "stored": true, "multi_valued": true, "doc_values": true}}`、`"flags": {"boolean": {"indexed": true, "stored": true, "multi_valued": true, "doc_values": true}}`、`"notes": {"text": {"indexed": true, "stored": true, "multi_valued": true, "position_increment_gap": 100}}`、または `"thumbnail": {"bytes": {"stored": true, "multi_valued": true}}`）。同じキーは `POST /v1/index` および `POST /v1/schema/fields` でも受け付けます。これらのオプションの真偽値のキー（`indexed`・`stored`・`multi_valued`・`doc_values`・`term_vectors`、`text` のオプションでは `highlight_offsets`（Issue #1879）と `readings`（Issue #2019）も）は `true` か `false` で、`null` はキーの省略と同じです。省略すると、`multi_valued` は `false`、`highlight_offsets` と `readings` はエンジンのデフォルト（`false`）、`indexed`・`stored`・`doc_values`・`term_vectors` はエンジンのデフォルト（`true`）になり、`schema.toml` で省略したときと同じです。`PATCH /v1/schema/fields/{name}` はオプション全体を置き換えるので、`highlight_offsets` や `readings` を省くと無効になります。無効にする変更はトークンや読みの回数を読まなくなるだけなので、`reindex` なしで適用されます。Issue #1709 より古いサーバーは、省略した `indexed`・`stored` を `false` として読んだので、`{"text": {}}` は検索にもかからず値も返らないフィールドを作りました。`"true"`・`1` などそれ以外の値は、省略として読まれるのではなく 400 で拒否され、何も書き込まれません（Issue #1511）。`text` オプションの `position_increment_gap`（Issue #1175）は入力では省略でき（省略時は `0` ではなくエンジンのデフォルト `100` を意味します）、レスポンスには常に含まれます。値は `0` から `4294967295` までの整数で、`null` は省略と同じです。`"0"`・`-1`・`4294967296` などそれ以外の値は、省略として読まれるのではなく 400 で拒否されます（Issue #1490）。`bytes` オプションには `indexed` も `doc_values` もありません —— `Bytes` の値は `multi_valued` にかかわらずインデックスされず、DocValues にも書き込まれません（Issue #1176）。

フィールドオプションの型のキー（`"text"` や `"hnsw"` など）はちょうど 1 つで、その値はオブジェクトです。ほかの型のキーと並んだ `null` の型のキーは、省略と同じです。`{"text": 1}`・`{"text": null}`・`{"text": {}, "integer": {}}` は、`POST /v1/index`・`POST /v1/schema/fields`・`PATCH /v1/schema/fields/{name}` で 400 で拒否され、何も書き込まれません（Issue #1524）。この修正より古いサーバーは、`{"text": 1}` をインデックスも保存もしない `text` フィールドとして読み、型のキーが 2 つあれば先のものを使っていました。`text` オプションの `analyzer` は名前か、`{"language": "japanese", "dict": "...", "mode": "normal"}` のようなオブジェクトで、その `mode`・`user_dict`・`reading`（Issue #2019。`readings` のフィールドのために、トークンの読みを取る辞書の欄の名前）は文字列です。`analyzer`・`mode`・`user_dict`・`reading` の `null` は省略と同じです。この修正より古いサーバーは、`"analyzer": null` を 400 で拒否していました。

MultiVector フィールド（Issue #1177）は `"body_colbert": {"multi_vector": {"dimension": 128, "distance": "cosine"}}` のように宣言します（`distance` は `"cosine"` または `"dot_product"`、省略時は `"cosine"`）。文書での値は、トークンベクトルごとの同じ長さの数値配列の配列です（`"body_colbert": [[0.1, 0.2, ...], [0.3, 0.4, ...]]`）。このフィールドは late interaction の再採点のためにトークンベクトルを保持するもので、ベクトル検索の対象にはならず、文書とともに返されることもありません。

MultiVector フィールドには、トークン単位のエンベッダーも指定できます（Issue #1349）。エンベッダーはスキーマの `embedders` で宣言し、数値のオプションは JSON の数値で書きます。例: `"embedders": {"colbert": {"type": "candle_colbert", "model": "answerdotai/answerai-colbert-small-v1", "revision": "934fa8bb4ce2284f4c2baa232d81aca4d076fa5e", "doc_maxlen": 300}}` と `"body_colbert": {"multi_vector": {"dimension": 96, "embedder": "colbert"}}`。こうすると、文書はこのフィールドにテキスト（`"body_colbert": "how lifetimes work in rust"`）を与えられ、テキストはトークンベクトルに埋め込まれます。エンベッダーは `schema.toml` と同じ規則で読みます（[インデックスの作成](#インデックスの作成) を参照）。

MultiVector フィールドには `storage`（Issue #1346）も指定でき、トークンベクトルのディスク上の要素形式を選べます。`"f32"`（デフォルト、誤差なし）、`"f16"`（`"f32"` の半分のサイズ、要素あたり相対誤差 ~2⁻¹¹）、`"int8"`（典型的な次元数で `"f32"` の約 1/4 のサイズ、ベクトルごとのスケールを使用）、`"binary"`（`"f32"` の 1/32 のサイズ、要素あたり 1 bit。`"distance": "cosine"` が必要）のいずれかです。整数の `pool_factor` も指定でき、各文書のトークンベクトルを約 `1 / pool_factor` に減らします（デフォルトの `1` はすべて保存。`0` はエンジンが拒否し、0 以上の整数でない値は 400 になります）。`1` のとき、このキーはレスポンスから省略されます。値は小文字の文字列で、入力時は大文字小文字を区別せずに受け付けます。例: `"body_colbert": {"multi_vector": {"dimension": 128, "storage": "int8"}}`。認識できない値と文字列でない値は 400 で拒否され（Issue #1473）、`null` はキーの省略と同じです。`storage` がデフォルトの `"f32"` の場合、このキーはレスポンスから省略されます。

`hnsw`・`flat`・`ivf` フィールドには、`distance` として `"cosine"`・`"euclidean"`・`"manhattan"`・`"dot_product"`・`"angular"` のいずれか（MultiVector フィールドも同じ文字列を受け付けます）を、`rerank_storage` として `"F32"` を指定できます。`"F32"` を指定すると、`rerank_factor` を指定したクエリが再スコアに使う完全精度のベクトルの写しを保存します（[Two-stage rerank](../concepts/indexing/vector_indexing.md#two-stage-rerankissue-481-stage-2) を参照）。どちらも入力時は大文字小文字を区別せずに受け付けます。`distance` を省略するか `null` にすると `"cosine"` になり、`rerank_storage` を省略するか `null` にすると写しを保存しません。レスポンスの `rerank_storage` は、`"F32"` のときだけ含まれます。ほかの値（文字列でない値を含む）は 400 で拒否され（Issue #1473）、何も書き込まれません。

```bash
curl -X POST http://localhost:8080/v1/index \
  -H 'Content-Type: application/json' \
  -d '{"schema": {"fields": {"embedding": {"hnsw": {"dimension": 384, "distance": "euclidian"}}}}}'
# => {"error":{"code":400,"message":"field \"embedding\": unknown distance \"euclidian\" (expected \"cosine\", \"euclidean\", \"manhattan\", \"dot_product\", or \"angular\")"}}
```

`hnsw`・`flat`・`ivf` フィールドには `quantizer` を指定でき、ベクトルの保存形式を選べます。例: `"embedding": {"hnsw": {"dimension": 384, "quantizer": {"method": "product_quantization", "subvector_count": 48}}}`。`method` は gRPC の `QuantizationMethod` の名前から接頭辞 `QUANTIZATION_METHOD_` を除いて小文字にしたもので、入力時は大文字小文字を区別せずに受け付けます。

| `method` | インデックスの種類 | 備考 |
| :--- | :--- | :--- |
| `"scalar_8bit"` | HNSW, Flat, IVF | `quantizer` を省略したとき、または `null` のときのデフォルト |
| `"float16"` | HNSW, Flat, IVF | IEEE 754 半精度（Issue #623） |
| `"product_quantization"` | HNSW | `subvector_count` は `1` 以上で `dimension` を割り切る値にする |
| `"product_quantization_fastscan"` | HNSW | 実験的。サーバーを `pq-fastscan` feature 付きでビルドする必要がある。`subvector_count` は `1` 以上で `dimension` を割り切る値にする |

Product Quantization と PQ FastScan が対応する距離メトリクスは
`Euclidean` と `Cosine` のみです（Issue #1458）。それ以外の距離を
使ったフィールドの作成・更新は 400 で拒否されます。既存インデックスは
警告を出して開きます。ベクトルを失わずに修復するには、同じ距離の非 PQ
quantizer を使ってください。距離を変更するとフィールドのベクトルは
破棄されます。

`subvector_count` を使うのは、2 つの直積量子化（product quantization）の方式のときだけです。ただし、どの方式でも値は `0` から `4294967295` までの整数で、`null` は省略と同じです。`"48"`・`48.0`・`-1` などの値は `0` として読まれるのではなく、`4294967295` を超える値は折り返されるのではなく、400 で拒否されます（Issue #1490）。ほかの `method`（`"none"` を含む。量子化なしの保存は Issue #481 で廃止）、文字列の `method` を持たない quantizer、`pq-fastscan` なしでビルドしたサーバーへの `"product_quantization_fastscan"` は 400 で拒否され（Issue #1459）、何も書き込まれません。

```bash
curl -X POST http://localhost:8080/v1/index \
  -H 'Content-Type: application/json' \
  -d '{"schema": {"fields": {"embedding": {"hnsw": {"dimension": 384, "quantizer": {"method": "pq", "subvector_count": 48}}}}}}'
# => {"error":{"code":400,"message":"field \"embedding\": unknown quantizer method \"pq\" (expected \"scalar_8bit\", \"product_quantization\", \"product_quantization_fastscan\", or \"float16\")"}}
```

2 つの直積量子化の方式では、`POST /v1/index`・`POST /v1/schema/fields`・`PATCH /v1/schema/fields/{name}` は、`0` の `subvector_count`（`subvector_count` を省略したときの値）と `dimension` を割り切らない値を 400 で拒否し（Issue #1491）、何も書き込みません。

```bash
curl -X POST http://localhost:8080/v1/index \
  -H 'Content-Type: application/json' \
  -d '{"schema": {"fields": {"embedding": {"hnsw": {"dimension": 384, "quantizer": {"method": "product_quantization", "subvector_count": 5}}}}}}'
# => {"error":{"code":400,"message":"Invalid argument: field 'embedding': HNSW product quantization subvector_count 5 must divide dimension 384 (got 384 % 5 = 4)"}}
```

この検査より古いサーバーはそうしたフィールドを受け付け、後の commit が 500 で失敗します。そのサーバーが作ったインデックスも開けますが、サーバーのログに警告が出ます。フィールドの直し方は [gRPC API → 直積量子化の `subvector_count`](grpc_api.md) を参照してください。

レスポンスには常に `quantizer` が含まれます。`subvector_count` を使わない方式では、その値は `0` です（例: `"quantizer": {"method": "scalar_8bit", "subvector_count": 0}`）。

`hnsw` フィールドには `m` と `ef_construction`、`ivf` フィールドには `n_clusters` と `n_probe` を整数で指定できます（Issue #1479）。省略するか `null` にするとエンジンのデフォルト（`m` は `16`、`ef_construction` は `200`、`n_clusters` は `100`、`n_probe` は `1`）が使われ、TOML のスキーマで省略したときと同じになります。レスポンスには使われた値が出ます。`dimension` にはデフォルトがなく、どの vector フィールドでも指定が必要です。`0` から `4294967295` までの整数でない値（`16.0` や `"16"` など）は 400 で拒否されます。`2` 未満の `m`、`0` の `ef_construction`・`n_clusters`・`n_probe`、`0` の `dimension` も同じく 400 で拒否され、何も書き込まれません。

```bash
curl -X POST http://localhost:8080/v1/index \
  -H 'Content-Type: application/json' \
  -d '{"schema": {"fields": {"embedding": {"hnsw": {"dimension": 384, "m": 1}}}}}'
# => {"error":{"code":400,"message":"Invalid argument: field 'embedding': HNSW m must be at least 2, got 1"}}
```

`PATCH /v1/schema/fields/{name}`（`UpdateField`）はオプション全体を置き換えるので、そこで省略したキーも、フィールドの今の値ではなくデフォルトになります。たとえば `"m": 32` の `hnsw` フィールドに `{"field_option": {"hnsw": {"dimension": 2}}, "reindex": true}` を PATCH すると、`m` は `16` で作り直されます。この変更より古いサーバーは、省略した値を `0` として読みます。`m` が `0` だとすべてのドキュメントの書き込みが失敗し、`n_probe` が `0` だとすべての検索が 0 件になるので、古いサーバーを相手にするときはこれらを明示してください。そうしたサーバーが作ったインデックスも開けますが、サーバーのログに警告が出ます。フィールドの直し方は [gRPC API のグラフとクラスタのパラメータ](grpc_api.md)を参照してください。

`hnsw` フィールドには `default_ef_search` も指定できます。検索が `vector_params.ef_search` を指定しないときに、そのフィールドの検索で使う候補リストの大きさです（Issue #644。[スキーマとフィールドの `default_ef_search`](../concepts/schema_and_fields.md#default_ef_search-検索時の-recall-調整パラメータ) を参照）。`m` と同じく `0` から `4294967295` までの整数で、`"64"`・`64.0`・`-1` などそれ以外の値は 400 で拒否され、何も書き込まれません（Issue #1490）。省略するか `null` にすると未設定のままで、レスポンスには設定したときだけ出ます。この修正より古いサーバーは、そうした値を未設定として読み、`4294967295` を超える値を折り返し（`4294967360` は `64` になる）、レスポンスのスキーマに `default_ef_search` を出しませんでした。`PATCH /v1/schema/fields/{name}` はオプション全体を置き換えるので、そうしたレスポンスからコピーしたフィールドで PATCH すると、コピーに設定し直さない限り `default_ef_search` は消えます。

ベクトルフィールドの `base_weight` は数値、`embedder`（と `hnsw` フィールドの `pq_codebook_path`）は文字列です。`null` は省略と同じです。`"base_weight": "2"` などそれ以外の値は 400 で拒否され、何も書き込まれません（Issue #1524）。この修正より古いサーバーはそうした値を省略として読むので、`"base_weight": "2"` はエンジンのデフォルトの `1.0` になっていました。

### フィールドの動的追加

稼働中のインデックスにフィールドを追加します。リクエストボディは `POST /v1/index` と同じ `FieldOption` JSON 形式を使います:

```bash
curl -X POST http://localhost:8080/v1/schema/fields \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "category",
    "field_option": {"text": {"indexed": true, "stored": true}}
  }'
```

レスポンスでは更新後のスキーマが返されます。

### フィールドの削除

スキーマからフィールドを削除します。フィールド名はパスで指定します:

```bash
curl -X DELETE http://localhost:8080/v1/schema/fields/category
```

lexical フィールドのデータはすべてのセグメントから捨てられ、インデックスの大きさに比例して時間がかかります。ベクトルフィールドのファイルは、同じ名前のフィールドを追加し直すまで残ります。フィールド固有のアナライザとエンベッダーは解除されます。あとで同じ名前のフィールドを追加すると、空の状態から始まります（[フィールドの削除](../concepts/schema_and_fields.md#フィールドの削除)を参照）。

### フィールドの変更

既存のフィールドの型やオプションを変更します。フィールド名はパスで指定し、本文には新しいオプションと 2 つのフラグを書きます:

| キー | 必須 | 説明 |
| :--- | :--- | :--- |
| `field_option` | はい | フィールドの新しい設定。`POST /v1/schema/fields` と同じ `FieldOption` の JSON 形式。オプション全体を置き換えるので、省略したキーはフィールドの今のオプションから引き継がれず、デフォルトになります（[スキーマの取得](#スキーマの取得)を参照）。`dimension` にはデフォルトがないので、改めて指定する必要があります |
| `reindex` | いいえ | `true` にすると `reindex` か `destructive` の変更を適用します（デフォルト `false`） |
| `dry_run` | いいえ | `true` にすると、何も適用せずに変更を分類します（デフォルト `false`） |

`reindex` と `dry_run` は `true` か `false` で、`null` は省略と同じです。文字列の `"true"` などそれ以外の値は 400 で拒否され、変更の分類も適用も行われません（Issue #1511）。この修正より古いサーバーはそうした値を `false` として読むため、`"dry_run": "true"` は変更を適用してしまいます。

レスポンスには、`classification`（`metadata_only`・`reindex`・`destructive` のいずれか。[フィールドの変更](../concepts/schema_and_fields.md#フィールドの変更)を参照）と、変更後のスキーマが入ります。dry run ではスキーマは変わりません。`destructive` の変更では、フィールドがスキーマの `pending_reindex` にも載ります。`embedding` だけを `{"hnsw": {"dimension": 384}}` で作ったインデックスの場合:

```bash
# m を大きくする変更の分類を、適用せずに確かめる
curl -X PATCH http://localhost:8080/v1/schema/fields/embedding \
  -H 'Content-Type: application/json' \
  -d '{"field_option": {"hnsw": {"dimension": 384, "m": 32}}, "dry_run": true}'
# => {"classification":"reindex","schema":{"default_fields":[],"dynamic_field_policy":"dynamic","fields":{"embedding":{"hnsw":{"base_weight":1.0,"dimension":384,"distance":"cosine","ef_construction":200,"m":16,"quantizer":{"method":"scalar_8bit","subvector_count":0}}}}}}

# 真偽値でないフラグは拒否され、何も適用されない
curl -X PATCH http://localhost:8080/v1/schema/fields/embedding \
  -H 'Content-Type: application/json' \
  -d '{"field_option": {"hnsw": {"dimension": 384, "m": 32}}, "reindex": true, "dry_run": "true"}'
# => {"error":{"code":400,"message":"dry_run must be true or false"}}

# reindex の変更は "reindex": true なしでは拒否される
curl -X PATCH http://localhost:8080/v1/schema/fields/embedding \
  -H 'Content-Type: application/json' \
  -d '{"field_option": {"hnsw": {"dimension": 384, "m": 32}}}'
# => {"error":{"code":400,"message":"Invalid argument: updating field 'embedding' requires rebuilding or discarding existing data (classified as Reindex); enable `reindex` to proceed"}}

# 適用する
curl -X PATCH http://localhost:8080/v1/schema/fields/embedding \
  -H 'Content-Type: application/json' \
  -d '{"field_option": {"hnsw": {"dimension": 384, "m": 32}}, "reindex": true}'
# => {"classification":"reindex","schema":{"default_fields":[],"dynamic_field_policy":"dynamic","fields":{"embedding":{"hnsw":{"base_weight":1.0,"dimension":384,"distance":"cosine","ef_construction":200,"m":32,"quantizer":{"method":"scalar_8bit","subvector_count":0}}}}}}
```

### ドキュメントの Upsert（PUT）

ドキュメントが既に存在する場合は置換します。

```bash
curl -X PUT http://localhost:8080/v1/documents/doc1 \
  -H 'Content-Type: application/json' \
  -d '{
    "fields": {
      "title": "Hello World",
      "body": "This is a test document."
    }
  }'
```

### ドキュメントの追加（POST）

同じ ID の既存ドキュメントを置換せずに新しいチャンクを追加します。

```bash
curl -X POST http://localhost:8080/v1/documents/doc1 \
  -H 'Content-Type: application/json' \
  -d '{
    "fields": {
      "title": "Hello World",
      "body": "This is a test document."
    }
  }'
```

### ドキュメントのバルクインジェスト（POST）

1 回の呼び出しで多数のドキュメントを適用します — エントリは入力順に逐次処理され、バッチ全体で WAL fsync は 1 回です。`?mode=put`（既定）は Upsert（重複 ID はデデュープ、最後が勝ち）、`?mode=add` はチャンク追加（繰り返した ID は蓄積）です。

```bash
curl -X POST 'http://localhost:8080/v1/documents:bulk?mode=put' \
  -H 'Content-Type: application/json' \
  -d '{
    "documents": [
      {"id": "doc1", "fields": {"title": "Hello"}},
      {"id": "doc2", "fields": {"title": "World"}}
    ]
  }'
# => {"applied": 2}
```

適用できない最初のエントリで fail-fast します。適用済みエントリはロールバックされず（次のコミットで永続化）、エラーには失敗位置が含まれるため、バッチまたはその suffix の再試行は冪等です。

write-ahead log への追記以降に失敗した書き込み（I/O エラー、ディスク容量不足）は、書き込みを止めます。以後の書き込み・コミット・フィールド変更は、サーバーを再起動するまで `412 Precondition Failed` を返します。再起動するとログが再生され、レコードがログに完全に届いていればその書き込みが丸ごと適用され、届いていなければ適用されません。一部だけが適用されることはありません（[失敗した書き込み](../laurus/persistence.md#失敗した書き込み)を参照）。リクエストがキャンセルされても、クライアントが切断しても、書き込みは止まりません。各ドキュメントは、すべて適用されているか、まったく書かれていないかのどちらかです。キャンセルまでに適用されたドキュメントは、適用されたまま残ります。

### ドキュメントの取得

```bash
curl http://localhost:8080/v1/documents/doc1
```

### ドキュメントの削除

```bash
curl -X DELETE http://localhost:8080/v1/documents/doc1
```

### コミット

```bash
curl -X POST http://localhost:8080/v1/commit
```

### WAL のフラッシュ

バッファされた WAL レコードを full commit なしで durable 化します。成功時は `{}` を返します。デフォルトの per-record sync ポリシーでは near no-op です。グループコミットポリシーでは、現在の partial batch をオンデマンドで flush します。バッファされた変更は後続の `POST /v1/commit` まで検索に反映されません。

```bash
curl -X POST http://localhost:8080/v1/flush_wal
```

### 検索

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "body:test", "limit": 10}'
```

`limit` と `offset` は、省略または `null` のとき既定値（10 と 0）になります。Issue #1367 以降、0 以上の整数でない値や、32 ビット符号なし整数に収まらない値は `400 Bad Request` で拒否されます（以前は既定値に置き換わるか、折り返していました）。`offset + limit` がサーバの [`max_result_window`](configuration.md)（既定 10,000）を超える検索も `400 Bad Request` で拒否されます。[`[index.query_limits]`](configuration.md#indexquery_limits-セクション) の上限（既定で節 1024 個、入れ子 30 段）を超えるクエリや、2 編集を超える fuzzy の語を含むクエリも、検索の前に `400 Bad Request` で拒否されます（Issue #1965）。

`lexical_params` には、gRPC の [`LexicalParams`](grpc_api.md#lexicalparams) メッセージのキーを snake_case で指定します。`timeout_ms` は `0` から `18446744073709551615` までの整数で、省略・`null`・`0` はタイムアウトなしを意味します。`"500"`・`500.0`・`-1` などそれ以外の値は、タイムアウトなしで検索するのではなく `400 Bad Request` で拒否されます（Issue #1490）。`parallel` は `true` か `false` で、省略と `null` は `false` を意味します。`"true"`・`1` などそれ以外の値は、`false` として読まれるのではなく `400 Bad Request` で拒否されます（Issue #1511）。`min_score` は数値で、省略と `null` は `0.0`（しきい値なし）を意味します。lexical スコアは負にならないので、負の `min_score` は `0.0` と同じです。gateway はこの値を 32 ビットの浮動小数点数に変換するため、`1e39` など約 `3.4e38` を超える数は無限大になり、`query` のない要求でも `400 Bad Request` で拒否されます（Issue #1540）。この修正より古いサーバーは、ヒットを 1 件も返しませんでした。

本体は JSON のオブジェクト、`query` は文字列でなければなりません。`query` の省略と `null` はクエリなしを意味します。それ以外の値は `400 Bad Request` で拒否されます（Issue #1524）。この修正より古いサーバーは、文字列でない `query` をクエリなしとして読むので、`query_vectors` 付きの `"query": 5` はベクトルだけの検索になっていました。

#### フィールドの値で並べる検索

`lexical_params.sort_by` を指定すると、ヒットをスコアではなくフィールドの値で並べます。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "body:rust",
    "limit": 10,
    "lexical_params": {"sort_by": {"field": "year", "order": "desc"}}
  }'
```

`field` は文字列でなければならず、空文字列はスコア順を意味します。`order` は `"asc"` か `"desc"` で、大文字小文字を区別せずに受け付けます。省略と `null` は `"asc"` を意味します。gRPC の `"SORT_ORDER_DESC"` などの名前ではありません。オブジェクトでない `sort_by`、文字列の `field` を持たない `sort_by`、ほかの `order` は `400 Bad Request` で拒否されます（Issue #1476、#1524）。この修正より古いサーバーは、`"DESC"` などほかの `order` を昇順として読み、文字列の `field` を持たない `sort_by` ではスコア順に並べていました。

フィールドの値のないドキュメントは、`"asc"` でも `"desc"` でも最後になります。古いサーバーは、`"desc"` のとき、先頭に置いていました（Issue #2154）。

並べられるのは、`_id` と、保存されたフィールドです。無いフィールド、保存しないフィールド、ベクトルのフィールドは `400 Bad Request` で拒否されます（Issue #2143）。古いサーバーは、書き込んだ順にヒットを返していました。

```json
{"error":{"code":400,"message":"Invalid argument: sort_by: unknown field 'yaer'"}}
```

`query` か `query_vectors` にベクトルの部分がある検索のヒットは、スコア順に並びます。そのため、`field` のある `sort_by` は拒否されます（Issue #2143）。古いサーバーは `sort_by` を無視し、スコア順に返していました。

```json
{"error":{"code":400,"message":"Invalid argument: sort_by: cannot be combined with a vector query, whose results are ordered by score"}}
```

#### 距離で並べる検索

`sort_by` に `center`（基準点）を付けると、`Geo`・`Geo3d` フィールドの点と基準点との距離でヒットを並べます（Issue #2143）。近い順で、`order` が `"desc"` なら遠い順です。`center` は、ドキュメントの点と同じ形で書きます。`Geo` フィールドには `lat` と `lon`（度）、`Geo3d` フィールドには `x`・`y`・`z`（メートル）です。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "category:cafe",
    "limit": 10,
    "lexical_params": {
      "sort_by": {"field": "location", "center": {"lat": 35.6812, "lon": 139.7671}}
    }
  }'
```

各ヒットに `"distance"`（メートル）が付きます。複数の点を持つドキュメントは、最も近い点で測ります。点のないドキュメント（この例の `online`）は、どちらの順でも最後になり、`"distance"` を持ちません。

```json
{"results":[{"distance":209.49688969506573,"fields":{"category":"cafe","location":{"latitude":35.682,"longitude":139.765},"opened":2015},"id":"marunouchi","score":0.009999999776482582},{"distance":1073.2472049841074,"fields":{"category":"cafe","location":{"latitude":35.6717,"longitude":139.765},"opened":2023},"id":"ginza","score":0.009999999776482582},{"distance":3774.7006110803723,"fields":{"category":"cafe","location":{"latitude":35.7141,"longitude":139.7774},"opened":2019},"id":"ueno","score":0.009999999776482582},{"fields":{"category":"cafe","opened":2021},"id":"online","score":0.009999999776482582}]}
```

並べ替えずに距離だけを受け取るには、`distance` を指定します。`field` と `center` は `sort_by` と同じです。ベクトル検索やハイブリッド検索も含めてどの検索でも使え、ヒットの順は指定しないときと変わりません。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "category:cafe",
    "limit": 10,
    "distance": {"field": "location", "center": {"lat": 35.6812, "lon": 139.7671}}
  }'
```

両方を指定すると、ヒットは `distance` で求めた距離を持ちます。点でない `center` と、範囲の外の `center` は `400 Bad Request` で拒否されます。

```json
{"error":{"code":400,"message":"lexical_params: sort_by: center must be a latitude from -90 to 90 and a longitude from -180 to 180 (\"lat\", \"lon\"), or \"x\", \"y\" and \"z\", got {\"lat\":139.7671,\"lon\":35.6812}"}}
```

`Geo`・`Geo3d` フィールドの `sort_by` に `center` がないときも同じです。以前は、`Geo` フィールドを緯度の順に並べていました。

```json
{"error":{"code":400,"message":"Invalid argument: sort_by: field 'location' holds points, which have no order of their own; give a center to sort by their distance from it"}}
```

規則と、`geo_nearest` を使うほうがよい場合は、[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)を参照してください。

#### フィールドブースト付き検索

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "rust programming",
    "limit": 10,
    "field_boosts": {"title": 2.0}
  }'
```

各キーは、スキーマの lexical フィールド（または `_id`）でなければなりません。打ち間違いなどの未知のフィールドやベクトルフィールドは、黙って無視されずに `400 Bad Request` で拒否されます（Issue #1374）。`field_boosts` はオブジェクトで、各ブーストは数値です。`null` のブーストはそのフィールドを書かないのと同じです。`{"title": "2"}` などそれ以外の値は、黙って捨てられるのではなく `400 Bad Request` で拒否されます（Issue #1524）。

ブーストはそのフィールドのスコアに掛かるので、`0` 以上でなければなりません。`0` では、一致した文書が lexical スコア `0` で残ります。gateway は各ブーストを 32 ビットの浮動小数点数に変換するため、約 `3.4e38` を超える数は無限大になります。負のブースト（`-0` を含む）と無限大のブーストは `400 Bad Request` で拒否されます（Issue #1540）。フィールドとブーストは、`query` のない要求でも検査されます。この修正より古いサーバーは、負のブーストではヒットを隠し、`1e39` などのブーストでは `null` のスコアを返し、`query` のない要求の `field_boosts` を無視していました。

#### ハイブリッド検索

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "body:rust",
    "query_vectors": [{"vector": [0.1, 0.2, 0.3], "weight": 1.0}],
    "limit": 10,
    "fusion": {"rrf": {"k": 60}}
  }'
```

`query_vectors` は `query` のベクトル部分に追加されるので、lexical 句だけの `query` は、`lexical_params` / `field_boosts` の有無にかかわらずハイブリッド検索になります（Issue #1366）。各要素には空でない数値の配列 `vector` が必要です。`weight`（数値）と `fields`（文字列の配列）は省略でき、`null` なら既定値のままです。それ以外の形は、黙って捨てずに `400 Bad Request` で拒否されます。負の `weight` と、32 ビットの浮動小数点数に収まらない `weight` は、順位を逆にしたりスコアを `null` にしたりせずに `400` で拒否されます（Issue #1552）。`0` と、32 ビットの浮動小数点数にするとゼロになる重み（`-0` や `-1e-50` など）は、gRPC と同じく既定値の `1.0` の意味です。32 ビットの浮動小数点数に収まらず無限大になる `vector` の成分は、結果を 0 件にしたり、すべての文書をスコア `0` にしたり、スコアを大きくしたりせずに、データによらず `400` で拒否されます（Issue #1573）。`fields` にあるフィールドや、`vector_params.fields` が選んだフィールドと長さ（次元）の違う `vector` は、`500` を返したりサーバーを落としたりせずに、データによらず `400` で拒否されます（Issue #1575）。

`fusion` には `rrf`（`{"k": 60}`）と `weighted_sum`（`{"lexical_weight": 0.5, "vector_weight": 0.5}`）のどちらか一方だけを指定します。どちらもオブジェクトで、数値を省略するか `null` にすると、ここに示した値になります。`fusion` を省略すると、`k` が 60 の RRF になります。どちらもない、または両方ある `fusion` や、`{"rrf": {"k": "1"}}` のように型の違う値は `400 Bad Request` で拒否されます（Issue #1524）。この修正より古いサーバーは代わりに既定値を使い、両方あれば `rrf` を使っていました。

`k` は `0` 以上でなければなりません。各結果リストは `1 / (k + rank)` を足します（`rank` は 1 始まり）。各重みは `0` 以上 `1` 以下で、少なくとも一方が `0` より大きくなければなりません。gateway は重みを 32 ビットの浮動小数点数に変換するため、`1e-50` など、表せないほど小さい正の重みは `0` になります。それ以外の値は、ハイブリッド部分のない要求でも `400 Bad Request` で拒否されます（Issue #1540）。この修正より古いサーバーは、重みを `[0, 1]` に丸め、`-1` などの `k` では `null` のスコアを返していました。

#### ベクトル検索パラメータ付き検索

`vector_params` には、gRPC の [`VectorParams`](grpc_api.md#vectorparams) メッセージのキーを snake_case で指定します。キーは `fields`、`score_mode`（`"weighted_sum"`、`"max_sim"`、`"late_interaction"` のいずれか）、`overfetch`、`min_score`、`rerank_factor`、`ef_search` です。値が `null` のキーや省略したキーは既定値のままになります。型の違うキー、未知の `score_mode`、32 ビット符号なし整数に収まらない `rerank_factor` / `ef_search` は `400 Bad Request` で拒否されます。gRPC API が拒否する値も同様です（Issue #1342）。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query_vectors": [{"vector": [0.1, 0.2, 0.3]}],
    "vector_params": {"fields": ["title_vec"], "min_score": 0.5, "ef_search": 128},
    "limit": 10
  }'
```

#### ハイライト付き検索

`highlight` を指定すると、フィールドごとのハイライト済みフラグメントを要求できます（Issue #1134）。省略形はフィールド名の配列だけです。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "body:rust", "limit": 10, "highlight": ["body"]}'
```

オブジェクト形式では `HighlightConfig` の各設定（`max_fragments`、`fragment_size`、`tag`、`css_class`、`require_field_match`、`max_analyzed_chars`、`return_entire_field_if_no_highlight`）を追加できます。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "body:rust",
    "limit": 10,
    "highlight": {"fields": ["body"], "max_fragments": 2, "tag": "em"}
  }'
```

`max_fragments` と `fragment_size` は `0` から `4294967295` までの整数、`max_analyzed_chars` は `0` から `18446744073709551615` までの整数で、`null` はキーの省略と同じく既定値になります。`"2"`・`2.0`・`-1` などそれ以外の値は、既定値に置き換わったり折り返したりするのではなく、`fields` が空のときも含めて `400 Bad Request` で拒否されます（Issue #1490）。gRPC と同じく、`0` の `max_fragments`・`fragment_size` も拒否されます。

`require_field_match` と `return_entire_field_if_no_highlight` は `true` か `false` で、`null` はキーの省略と同じく既定値になります。`"true"`・`1` などそれ以外の値は、既定値に置き換わるのではなく、`fields` が空のときも含めて `400 Bad Request` で拒否されます（Issue #1511）。

省略形の要素はすべて文字列で、オブジェクト形式の `fields` は文字列の配列、`tag` と `css_class` は文字列です。`null` はキーの省略と同じです。配列でもオブジェクトでもない `highlight` や、これらのキーの型の違う値は、黙って捨てられるのではなく `400 Bad Request` で拒否されます（Issue #1524）。空のフィールドのリスト（`[]`・`{}`・`{"fields": []}`）はハイライトを要求しないことを意味します。gRPC API は空の `HighlightParams.fields` を拒否します。

各結果には、少なくとも1つのフィールドが実際にハイライトされた場合にのみ `"highlights"` オブジェクトが追加されます。

```json
{"id": "doc1", "score": 1.2, "fields": {...}, "highlights": {"body": ["<em>Rust</em> is a systems programming language"]}}
```

`highlight` はスキーマ上で `stored: true` のテキストフィールドにのみ作用し、ハイライトは常にリクエストの lexical クエリに従います。`filter_query` はハイライト対象の語を提供せず、Vector-only のリクエストは `highlights` を一切生成しません。詳細な意味論は[ハイライト](../laurus/highlighting.md)を参照してください。

#### 再採点付き検索

`rescore` を指定すると、上位 `window_size` 件（既定 100）を `MultiVector` フィールドに対する late interaction で並べ替えます（Issue #1351）。クエリは、フィールドのトークン単位のエンベッダー（`candle_colbert`）が埋め込むテキストか、クエリのトークンベクトル（同じ長さの数値配列の配列）です。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "body:lifetimes",
    "limit": 10,
    "rescore": {
      "window_size": 100,
      "late_interaction": {"field": "body_colbert", "text": "how do lifetimes work"}
    }
  }'
```

```json
"rescore": {"late_interaction": {"field": "body_colbert", "vectors": [[0.1, 0.2], [0.3, 0.4]]}}
```

再採点した結果の `score` は late interaction（MaxSim）のスコアです。不正な `rescore`（`field` がない、`vectors` と `text` の両方またはどちらもない、ベクトルの長さがそろわない）は無視されず 400 で拒否されます。エンジンが拒否する値も同じです（[gRPC の `RescoreParams`](grpc_api.md#rescoreparams) と [late interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore)を参照）。`vectors` と `text` の `null` は省略と同じです（Issue #1524）。

#### グループ化付き検索

`group_by` を指定すると、結果をフィールド値でグループ化し、`limit` と `offset` はグループの数を数えます（Issue #1297）。`POST /v1/documents/:id` で追加した chunk は `_id` を共有するので、`_id` でグループ化すると、各文書が最上位の chunk を代表として 1 回ずつ返り、その文書の chunk が最大 `group_size - 1` 件添えられます（`group_size` の既定は 1、上限は 100）。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "body:rust", "limit": 10, "group_by": {"field": "_id", "group_size": 2}}'
```

`manual` として 3 つ、`faq` として 1 つの chunk を追加したとき、レスポンスは次のとおりです。

```json
{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"group_key":"manual","id":"manual","inner_hits":[{"fields":{"body":"Borrowing in Rust"},"group_key":"manual","id":"manual","score":0.012359549291431904}],"score":0.012571428902447224},{"fields":{"body":"Why Rust has no garbage collector"},"group_key":"faq","id":"faq","score":0.010891089215874672}]}
```

値を持つ結果には `"group_key"` が、グループにほかの結果がある結果には `"inner_hits"`（各要素は同じ形）が付きます。`rescore` と同じく、不正な `group_by` は無視されず 400 で拒否されます。

```json
{"error":{"code":400,"message":"group_by.field must be a string"}}
```

エンジンが拒否する値も同じです（[gRPC の `GroupByParams`](grpc_api.md#groupbyparams) と[検索結果のグループ化](../concepts/search/result_grouping.md)を参照）。

#### 総ヒット数付き検索

`track_total_hits` を指定すると、ページの外まで一致する文書を数えます（Issue #1472）。Elasticsearch と同じく、値は整数 `n`（`n` 件まで正確に数える）、`true`（すべての一致を数える）、`false`（数えない）のどれかです。省略と `null` は `false` と同じです。レスポンスには `"total_hits"` が付き、その `"relation"` は、正確な件数なら `"eq"`、下限なら `"gte"` です。[グループ化付き検索](#グループ化付き検索)の 4 つの chunk（そのうち 3 つが "rust" を含む）に対して実行すると、次のようになります。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "body:rust", "limit": 1, "track_total_hits": true}'
```

```json
{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"id":"manual","score":0.012571428902447224}],"total_hits":{"relation":"eq","value":3}}
```

`"track_total_hits": 2` では、数えるのが上限で止まり、総数は下限になります。

```json
{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"id":"manual","score":0.012571428902447224}],"total_hits":{"relation":"gte","value":2}}
```

`track_total_hits` を指定しない検索と `false` の検索は数えず、`"total_hits"` のない本文を返します。数えることにはコストがあるので、必要な数までにとどめてください。数えた件数が上限に届くまで、検索は block-max の打ち切りが読み飛ばす文書を読み飛ばせません。ベクトル検索・ハイブリッド検索・グループ化した検索で何を数えるかは、[総ヒット数](../laurus/engine.md#総ヒット数)を参照してください。

整数・`true`・`false`・`null` 以外の値（`"1000"`、`1.5`、`-1` など）は、総数なしで検索するのではなく、`400 Bad Request` で拒否されます。

```json
{"error":{"code":400,"message":"track_total_hits must be true, false or an integer between 0 and 18446744073709551615"}}
```

`0` はエンジンが拒否します。

```json
{"error":{"code":400,"message":"Invalid argument: track_total_hits must count at least 1 match, got UpTo(0)"}}
```

#### スペル修正付き検索

`spell_correction` を指定すると、検索で見つかった文書が少ないとき、クエリのスペルを修正します（Issue #1960）。手順は Solr の spell-check コンポーネントと collation に沿っています。[検索の中のスペル修正](../laurus/spelling_correction.md#検索の中のスペル修正)を参照してください。検索の件数が `suggest_below`（既定は 10）未満なら、`query` の各語がそのフィールドのタームから候補を受け、語を候補で置き換えたクエリ（collation）で検索して、文書が見つかるかを確かめます。既定では各語の最もよい候補で 1 回だけ試し、`max_collation_tries` と `max_collations` を指定すると、次の組み合わせもよい順に試します（Issue #1991）。`{}` は既定の設定で修正します。[グループ化付き検索](#グループ化付き検索)の 4 つの chunk に対して実行すると、次のようになります。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "body:ownrship body:ruls", "spell_correction": {}}'
```

```json
{"results":[],"spell_correction":{"collations":[{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rules"}],"query":"body:ownership body:rules"}],"replaced":false,"suggestions":[{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":23,"field":"body","start_offset":19,"suggestions":[{"freq":1,"score":0.75,"word":"rules"}],"token":"ruls"}]}}
```

レスポンスには `"spell_correction"` が付きます。`suggestions` は、調べた語ごとに、クエリの中の順に 1 つの要素を持ちます。要素の形は [`POST /v1/suggest`](#スペル修正の候補) のトークンと同じで、オフセットは `query` の中のバイトの位置です。`collations` は、文書を見つけた collation をよい順に持ち、無ければ `[]` です。それぞれ `query`、`track_total_hits` を求めたときの `total_hits`、語ごとの `corrections`（語、`query` の中のバイトの位置、その場所に置いた候補）を持ちます。`replaced` は、検索結果が最初の collation のものかを表します。検索結果は、`replace_below` が求めない限りクエリ自身のものです。`{"replace_below": 1}` と `"track_total_hits": true` では、クエリで文書が見つからなかったので、検索結果と `total_hits` は collation のものになります。

```json
{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"id":"manual","score":1.4912441968917847}],"spell_correction":{"collations":[{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rules"}],"query":"body:ownership body:rules","total_hits":{"relation":"eq","value":1}}],"replaced":true,"suggestions":[{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":23,"field":"body","start_offset":19,"suggestions":[{"freq":1,"score":0.75,"word":"rules"}],"token":"ruls"}]},"total_hits":{"relation":"eq","value":1}}
```

`num_sug` を 2 にすると、語「ruls」は「rules」と「rust」を受けます。`"max_collation_tries": 4, "max_collations": 3` は組み合わせをよい順に試します。「ownrship」の候補は 1 つなので組み合わせは 2 つで、どちらも文書を見つけます（Issue #1991）。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "body:ownrship body:ruls", "track_total_hits": true, "spell_correction": {"num_sug": 2, "max_collation_tries": 4, "max_collations": 3}}'
```

```json
{"results":[],"spell_correction":{"collations":[{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rules"}],"query":"body:ownership body:rules","total_hits":{"relation":"eq","value":1}},{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rust"}],"query":"body:ownership body:rust","total_hits":{"relation":"eq","value":3}}],"replaced":false,"suggestions":[{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":23,"field":"body","start_offset":19,"suggestions":[{"freq":1,"score":0.75,"word":"rules"},{"freq":3,"score":0.5,"word":"rust"}],"token":"ruls"}]},"total_hits":{"relation":"eq","value":0}}
```

`language_model`（Issue #2004）は、collation を、shingle のフィールドの n-gram の言語モデルの点の順に試します。点の付け方は [`POST /v1/suggest_phrase`](#句の修正候補) と同じで、単語の 2 つの修正候補のうち、次の単語に合うほうが先になります。[言語モデルの順](../laurus/spelling_correction.md#言語モデルの順)を参照してください。[句の修正候補の例](#句の修正候補)の索引では、「bxll」は、3 つの文書にある「bell」を、1 つの文書にある「ball」より先に受けます。言語モデルが無いと、`"num_sug": 2, "max_collations": 2, "max_collation_tries": 2` は「bell game」を先に返します。「ball game」を持つ `title_shingles` の言語モデルでは、「ball game」が先になります。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "bxll game", "spell_correction": {"num_sug": 2, "max_collations": 2, "max_collation_tries": 2, "language_model": {"field": "title_shingles"}}}'
```

```json
{"results":[{"fields":{"title":"ball game"},"id":"3","score":1.2992830276489258}],"spell_correction":{"collations":[{"corrections":[{"end_offset":4,"start_offset":0,"token":"bxll","word":"ball"}],"query":"ball game"},{"corrections":[{"end_offset":4,"start_offset":0,"token":"bxll","word":"bell"}],"query":"bell game"}],"replaced":false,"suggestions":[{"end_offset":4,"field":"title","start_offset":0,"suggestions":[{"freq":3,"score":0.75,"word":"bell"},{"freq":1,"score":0.75,"word":"ball"}],"token":"bxll"},{"end_offset":9,"field":"title","start_offset":5,"suggestions":[],"token":"game"}]}}
```

オブジェクトは次のキーを受けます。省いたキーと `null` は既定値になります。

| キー | 型 | 既定値 | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | string | スキーマの最初のデフォルトのフィールド | フィールドの無い語を調べる、索引つきの Text フィールド |
| `suggest_below` | integer | `10` | 検索の件数がこれ未満のとき、語が候補を受ける（Solr の `spellcheck.maxResultsForSuggest` に 1 を足した値）。ハイブリッド検索の件数はベクトルの一致も数える |
| `replace_below` | integer | `0` | 検索の件数がこれ未満で、collation で文書が見つかったとき、検索結果と件数を、最初に見つかった collation のものにする。`0` では、Solr や Elasticsearch と同じく置き換えない |
| `num_sug` | integer | `1` | 語ごとの候補の最大数（1 以上）。collation は候補を順に使う |
| `suggest_mode`、`max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`comparator`、`string_distance` | | [`POST /v1/suggest`](#スペル修正の候補)と同じ | スペルチェッカーの設定 |
| `max_collations` | integer | `1` | 返す collation の数の上限（1 以上）。どれも文書を見つけたもの |
| `max_collation_tries` | integer | `1` | 候補の組み合わせを、よい順にいくつ取り出すか（1 以上）。クエリを変える組み合わせはそれぞれ検索する。サーバーの [`max_collation_tries`](configuration.md#indexquery_limits-セクション)（既定 100）以下 |
| `break_words` | boolean | `false` | 語を、そのフィールドのターム 2 つに分ける候補も出すか（"icecream" を "ice cream" に。collation では句にする）。Solr の `WordBreakSolrSpellChecker` と同じ（Issue #1998。[語の分割と結合](../laurus/spelling_correction.md#語の分割と結合)） |
| `combine_words` | boolean | `false` | 隣り合う 2 語を、そのフィールドのターム 1 つにつなぐ候補も出すか（"ice cream" を "icecream" に。Issue #1998） |
| `language_model` | object | なし（Solr の順） | 試す collation を、shingle のフィールドの n-gram の言語モデルで並べる（Issue #2004）。オブジェクトは、必須の `field`（n-gram を数える shingle の索引つきの Text フィールド）と、`smoothing`（[`POST /v1/suggest_phrase`](#句の修正候補) と同じ）、`real_word_error_likelihood`（`0.95`）、`max_errors`（1 以上なら数、1 未満ならクエリの単語の数に対する割合。既定ではすべての単語）、`gram_size`（フィールドの shingle フィルターの `max_shingle_size`。無ければ 1）、`separator`（`" "`）、`confidence`（Issue #2019。書いたままのクエリの点にこれを掛けた値を超える collation だけを試す。既定は制限なし、`readings` のときは 1）を持つ。省いたキーと `null` は既定値になる |
| `readings` | boolean | `false` | `language_model` があるとき、各単語に、そのフィールドで同じ読みの語も修正候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |

`spell_correction` を指定しない検索と `null` の検索は修正せず、`"spell_correction"` のない本文を返します。調べるのは、索引つきの Text フィールドに対する `query` の単純なタームとフレーズだけです。`-` や `NOT` の下の語、ファジー、ワイルドカード、範囲、地理の値、ベクトルの句は調べず、collation でも元のまま残します。不正な `spell_correction` は、本文のほかのキーと同じく、キーを名指しして `400 Bad Request` で拒否されます。

```json
{"error":{"code":400,"message":"unknown key \"size\" in spell_correction (expected \"field\", \"suggest_below\", \"replace_below\", \"num_sug\", \"suggest_mode\", \"max_edits\", \"min_prefix\", \"max_inspections\", \"accuracy\", \"threshold_frequency\", \"min_query_length\", \"max_query_length\", \"max_query_frequency\", \"comparator\", \"max_collations\", \"max_collation_tries\", \"string_distance\", \"break_words\", \"combine_words\", \"language_model\", or \"readings\")"}}
{"error":{"code":400,"message":"spell_correction.language_model.field is required"}}
```

エンジンが拒否する値（`num_sug` が 0、`field` が索引つきの Text フィールドでない、サーバーが許すより多い `max_collation_tries`、`gram_size` が 0 の `language_model`、など）も同じく拒否されます。

```json
{"error":{"code":400,"message":"Invalid argument: spell_correction: num_sug must be 1 or more, got 0"}}
{"error":{"code":400,"message":"Invalid argument: spell_correction: max_collation_tries is 101, more than the engine's max_collation_tries (100)"}}
{"error":{"code":400,"message":"Invalid argument: spell_correction: language_model.gram_size must be 1 or more, got 0"}}
```

#### 部分の結果を返す検索

`"allow_partial_results": true` を指定すると、時間の上限で切れた検索は、
`504 Gateway Timeout` の代わりに、それまでに集めた結果を返します（Issue #1980）。
こうした検索は、`server.search_timeout_ms` の 90% か lexical の `timeout_ms` で止まり、
残りの時間で応答します。そのときまでに仕事が終わっていなければ（埋め込みを待つ間に
上限を超えたときなど）、呼び出しは 100% の上限で `504 Gateway Timeout` になります。

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "body:rust", "track_total_hits": true, "allow_partial_results": true}'
```

上限で切れたとき、本文には `"partial": true` と、上限と段を名指す `"partial_reason"`
（例: `"the request ran past 90% of the server's time limit of 30000 ms while scanning postings"`）
が付き、求めた `"total_hits"` は、数えるのが止まったとき `"relation": "gte"` になります。結果は調べた範囲で
正しいもので、途中までの仕事では誤った結果になる段（filter や語の展開など）は何も
返しません（[gRPC API → 部分の結果](grpc_api.md#部分の結果) を参照）。最後まで終えた
検索の本文には、これらのキーは付きません。`true`・`false`・`null` 以外の値は
`400 Bad Request` で拒否されます。

### ストリーミング検索（SSE）

`/v1/search/stream` エンドポイントは Server-Sent Events（SSE）として結果を返します。各結果は個別のイベントとして送信されます。

```bash
curl -N -X POST http://localhost:8080/v1/search/stream \
  -H 'Content-Type: application/json' \
  -d '{"query": "body:test", "limit": 10}'
```

レスポンスは SSE イベントのストリームです。

```text
data: {"id":"doc1","score":0.8532,"fields":{...}}

data: {"id":"doc2","score":0.4210,"fields":{...}}
```

`group_by` を指定すると、各イベントは 1 つのグループになります。グループの最上位の結果で、`group_size` が 2 以上なら `inner_hits` が付きます。`"group_by": {"field": "_id"}` のとき:

```text
data: {"fields":{"body":"Rust ownership rules for Rust programs"},"group_key":"manual","id":"manual","score":0.012571428902447224}

data: {"fields":{"body":"Why Rust has no garbage collector"},"group_key":"faq","id":"faq","score":0.010891089215874672}
```

ストリームには総数を送るイベントがないため、`track_total_hits` で総数を求めるリクエスト（整数か `true`）は、イベントを送る前に `400 Bad Request` で拒否されます（Issue #1472）。総数は [`POST /v1/search`](#検索) で求めてください。

```json
{"error":{"code":400,"message":"a streamed search returns no total hit count; send track_total_hits to a search that is not streamed"}}
```

スペル修正のイベントも無いので、`spell_correction` を指定した要求も同じく拒否されます（Issue #1960）。

```json
{"error":{"code":400,"message":"a streamed search returns no spell correction; send spell_correction to a search that is not streamed"}}
```

部分の結果の印を付ける場所もないので、`"allow_partial_results": true` を指定した要求も
同じく拒否されます（Issue #1980）。

```json
{"error":{"code":400,"message":"a streamed search cannot mark a partial result; send allow_partial_results to a search that is not streamed"}}
```

### バッチ検索

`POST /v1/search/batch` は、独立した複数の検索を 1 回のリクエストで実行します（Issue #714）。`queries` は配列で、各要素は [`POST /v1/search`](#検索) の本文と同じものを受け付けます。サーバーはそれらを並列に実行し、レスポンスはクエリごとの `{"results": [...]}` を `queries` の順に持ちます。

```bash
curl -X POST http://localhost:8080/v1/search/batch \
  -H 'Content-Type: application/json' \
  -d '{"queries": [{"query": "body:ownership"}, {"query": "body:garbage", "limit": 1}]}'
```

[グループ化付き検索](#グループ化付き検索)の 4 つの chunk に対して実行すると、レスポンスは次のとおりです。

```json
{"results":[{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"id":"manual","score":0.7456220984458923}]},{"results":[{"fields":{"body":"Why Rust has no garbage collector"},"id":"faq","score":0.9227996468544006}]}]}
```

各クエリはそれぞれの [`track_total_hits`](#総ヒット数付き検索) を持ち、総数を求めたクエリの要素にだけ `"total_hits"` が付きます（Issue #1472）。`{"queries": [{"query": "body:rust", "limit": 1, "track_total_hits": true}, {"query": "body:garbage", "limit": 1}]}` では次のようになります。

```json
{"results":[{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"id":"manual","score":0.012571428902447224}],"total_hits":{"relation":"eq","value":3}},{"results":[{"fields":{"body":"Why Rust has no garbage collector"},"id":"faq","score":0.9227996468544006}]}]}
```

同じく、各クエリはそれぞれの [`spell_correction`](#スペル修正付き検索) を持ち、修正を求めたクエリの要素にだけ `"spell_correction"` が付きます（Issue #1960）。`{"queries": [{"query": "body:ownrship", "spell_correction": {}}, {"query": "body:garbage", "limit": 1}]}` では次のようになります。

```json
{"results":[{"results":[],"spell_correction":{"collations":[{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"}],"query":"body:ownership"}],"replaced":false,"suggestions":[{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"}]}},{"results":[{"fields":{"body":"Why Rust has no garbage collector"},"id":"faq","score":0.9227996468544006}]}]}
```

各クエリは、それぞれの [`allow_partial_results`](#部分の結果を返す検索) も持ち、
時間の上限で切れたクエリの要素にだけ `"partial"` と `"partial_reason"` が付きます
（Issue #1980）。部分の結果を求めずに切れたクエリは、これまでどおり batch 全体を
`504 Gateway Timeout` で失敗させます。

`queries` が空なら `{"results":[]}` を返します。`queries` のない本文は `400 Bad Request`（``missing `queries` field``）で拒否され、配列でない `queries` も同じく拒否されます（`` `queries` must be an array``）。サーバーはどのクエリを実行するよりも先に全クエリを読み、不正なクエリや、`offset + limit` が `max_result_window` を超えるクエリがあれば、その位置で始まるメッセージの `400 Bad Request` で拒否します。

```json
{"error":{"code":400,"message":"queries[1]: query must be a string"}}
```

エンジンが拒否する値（100 を超える `group_size`、未知のフィールドなど）も、同じようにリクエスト全体を失敗させ、メッセージは位置の後にエンジンのメッセージが続きます（Issue #1553）。複数のクエリが失敗したときは、最初に失敗したものを示します。位置が最も小さいものとは限りません。

```json
{"error":{"code":400,"message":"queries[1]: Invalid argument: group_by: group_size must be between 1 and 100, got 1000"}}
```

### スペル修正の候補

`POST /v1/suggest` は、文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します。Elasticsearch の term suggester と同じ働きです（Issue #1945）。文字列をフィールドのアナライザーで解析し、すべてのトークンを commit 済みの索引の 1 つのスナップショットで確かめます。[文字列の修正候補](../laurus/spelling_correction.md#文字列の修正候補)を参照してください。Elasticsearch では `suggest` は `_search` の要求の一部ですが、候補はクエリによらないので、Laurus では独立した要求にしています。

```bash
curl -X POST http://localhost:8080/v1/suggest \
  -H 'Content-Type: application/json' \
  -d '{"field": "body", "text": "Rust ownrship ruls"}'
```

[グループ化の例](#グループ化付き検索)の 4 つの chunk に対する応答は、次のとおりです。

```json
{"tokens":[{"end_offset":4,"field":"body","start_offset":0,"suggestions":[],"token":"rust"},{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":18,"field":"body","start_offset":14,"suggestions":[{"freq":1,"score":0.75,"word":"rules"},{"freq":3,"score":0.5,"word":"rust"}],"token":"ruls"}]}
```

`tokens` は、アナライザーが返す順に、トークンごとに 1 つの要素を持ちます。各要素は、フィールド（`field`）、解析後のトークン（`token`）、文字列の中のバイトの位置（`start_offset`・`end_offset`。UTF-8）、良い順の候補（`suggestions`）を持ち、候補はそれぞれ語（`word`）、スコア（`score`）、文書頻度（`freq`）を持ちます。候補の無いトークンは空の配列を持ちます。"rust" は索引にあるので、既定のモードでは候補が出ません。トークンそのものが候補になることはありません。

本文は次のキーを受けます。`field` と `text` は必須で、省いたキーと `null` は既定値になります。

| キー | 型 | 既定値 | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | string | — | `text` を解析するアナライザーを持ち、そのタームを候補にする、索引済みの Text フィールド。`_id` は不可 |
| `text` | string | — | 修正する文字列。空の文字列にはトークンが無い。トークンが [`max_suggest_tokens`](configuration.md#indexquery_limits-セクション)（既定 1000）を超える文字列は `400 Bad Request` で拒否される（Issue #1965） |
| `num_sug` | integer | `5` | 1 トークンあたりの候補の最大数。1 以上（Elasticsearch の `size`） |
| `suggest_mode` | string | `"when_not_in_index"` | どのトークンに候補を出すか。`"when_not_in_index"`（どの文書にも無いトークンだけ。Elasticsearch の `missing`）、`"more_popular"`（`popular`）、`"always"` のいずれか。ASCII の大文字・小文字は区別しない |
| `max_edits` | integer | `2` | 候補とトークンの編集距離の上限。1 か 2 |
| `min_prefix` | integer | `1` | 候補がトークンと共有する先頭のコードポイントの数（Elasticsearch の `prefix_length`） |
| `max_inspections` | integer | `5` | 求める候補 1 つあたりに残す候補の数。1 以上 |
| `accuracy` | number | `0.5` | 候補のスコアの下限。スコアは `string_distance` による（既定では `1 - 編集距離 / 長さ`） |
| `threshold_frequency` | number | `0` | 候補が含まれていなければならない文書の数。1 以上なら、その数を超える文書の数（整数）。1 未満なら、文書の数に対する割合（Elasticsearch の `min_doc_freq`） |
| `min_query_length` | integer | `4` | 候補を出すトークンの最短の長さ（コードポイント。Elasticsearch の `min_word_length`） |
| `max_query_length` | integer | 上限なし | 候補を出すトークンの最長の長さ（コードポイント）。`min_query_length` 以上 |
| `max_query_frequency` | number | `0.01` | 候補を出すトークンを含んでよい文書の数の上限。1 以上なら文書の数（整数）、1 未満なら文書の数に対する割合（Elasticsearch の `max_term_freq`） |
| `comparator` | string | `"noisy_channel"` | 候補の順序。`"noisy_channel"`（文書頻度と編集距離による noisy channel のスコアの順）、`"score"`（スコア、次に文書頻度の順。Lucene と Elasticsearch の既定）か `"frequency"`（文書頻度、次にスコアの順。Elasticsearch の `sort`） |
| `string_distance` | string | `"internal"` | 候補に点を付ける文字列の距離（Issue #1994）。`"internal"`（`1 - 編集距離 / 長さ`。長さは短いほうのコードポイントの数で、隣どうしの入れ替えは 1 回の編集）、`"damerau_levenshtein"`（同じ値）、`"levenshtein"`（`1 - 編集距離 / 長さ`。長さは長いほうの UTF-16 の code unit の数で、入れ替えは 2 回の編集）、`"jaro_winkler"` か `"ngram"`。Elasticsearch の `string_distance` と同じ（[文字列の距離](../laurus/spelling_correction.md#文字列の距離)） |

設定は `SuggestRequest` のもので、[要求](../laurus/spelling_correction.md#要求)で説明しています。`"num_sug": 1` では、"ruls" の候補は "rules" だけになります。

```json
{"tokens":[{"end_offset":4,"field":"body","start_offset":0,"suggestions":[],"token":"rust"},{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":18,"field":"body","start_offset":14,"suggestions":[{"freq":1,"score":0.75,"word":"rules"}],"token":"ruls"}]}
```

不正な本文は、検索のエンドポイントと同じく、キーを示した `400 Bad Request` で拒否されます。受けないキー、型の違う値、`field` か `text` が無いこと、知らないモード・順序・文字列の距離の名前が対象です。

```json
{"error":{"code":400,"message":"suggest_mode: unknown suggest mode \"missing\", expected one of: when_not_in_index, more_popular, always"}}
```

`_id` のように、索引済みの Text フィールドでないフィールドも拒否されます。

```json
{"error":{"code":400,"message":"Invalid argument: suggest: field '_id' holds the document ids; suggestions come from the words of a Text field"}}
```

`num_sug` の 0 のように、エンジンが拒否する値も同じです。

```json
{"error":{"code":400,"message":"Invalid argument: suggest: num_sug must be 1 or more, got 0"}}
```

処理の量はトークンの数とともに増えます。トークンごとにフィールドのタームをたどるためです。サーバーは、要求の本文の大きさのほかに、文字列の長さの上限を設けていません。

### 句の修正候補

`POST /v1/suggest_phrase` は、Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を提案します（Issue #2004）。単語ごとの候補は索引済みの Text フィールドのタームから取り、候補の組み合わせのそれぞれに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、2 つの候補のうち、次の単語に合うほうが選ばれます。[句の修正候補](../laurus/spelling_correction.md#句の修正候補)を参照してください。[`POST /v1/suggest`](#スペル修正の候補) と同じく、独立した要求です。

フィールドは、unigram も出す [`shingle`](../laurus-cli/schema_format.md#トークンフィルタ) フィルターで解析します。こうすると、フィールドのタームが、単語と、2〜3 語の並びを、その頻度とともに持ちます。同じ文字列をこのフィールドにもう一度入れます。Elasticsearch の例の「noble warriors」と「nobel prize」に、[言語モデルの例](#スペル修正付き検索)の「ball game」と「bell tower」を加えると、次のようになります。

```bash
curl -X POST http://localhost:8080/v1/index \
  -H 'Content-Type: application/json' \
  -d '{
    "schema": {
      "fields": {
        "title": {"text": {"analyzer": "words"}},
        "title_shingles": {"text": {"analyzer": "shingles", "stored": false}}
      },
      "default_fields": ["title"],
      "analyzers": {
        "words": {"tokenizer": {"type": "regex"}, "token_filters": [{"type": "lowercase"}]},
        "shingles": {
          "tokenizer": {"type": "regex"},
          "token_filters": [{"type": "lowercase"}, {"type": "shingle", "min_shingle_size": 2, "max_shingle_size": 3}]
        }
      }
    }
  }'
curl -X POST 'http://localhost:8080/v1/documents:bulk' \
  -H 'Content-Type: application/json' \
  -d '{
    "documents": [
      {"id": "1", "fields": {"title": "noble warriors", "title_shingles": "noble warriors"}},
      {"id": "2", "fields": {"title": "nobel prize", "title_shingles": "nobel prize"}},
      {"id": "3", "fields": {"title": "ball game", "title_shingles": "ball game"}},
      {"id": "4", "fields": {"title": "bell tower", "title_shingles": "bell tower"}},
      {"id": "5", "fields": {"title": "bell tower", "title_shingles": "bell tower"}},
      {"id": "6", "fields": {"title": "bell tower", "title_shingles": "bell tower"}}
    ]
  }'
curl -X POST http://localhost:8080/v1/commit
```

「noble prize」は実在する単語の誤りです。「noble」はフィールドにある単語なので、`"suggest_mode": "always"` のときだけ候補を受けます。`pre_tag` と `post_tag` で、変えた単語に印を付けます。

```bash
curl -X POST http://localhost:8080/v1/suggest_phrase \
  -H 'Content-Type: application/json' \
  -d '{"field": "title_shingles", "text": "noble prize", "suggest_mode": "always", "pre_tag": "<em>", "post_tag": "</em>"}'
```

```json
{"suggestions":[{"highlighted":"<em>nobel</em> prize","score":0.2738218307495117,"text":"nobel prize"}]}
```

`suggestions` は良い順の修正候補を持ち、それぞれ `text`（解析した単語を空白でつないだもの）、`score`、`pre_tag` と `post_tag` を指定したときの `highlighted` を持ちます。返すのは、元の文字列の点の `confidence` 倍（既定は 1.0）を上回るものだけです。`"suggest_mode": "always", "confidence": 0` でタグを指定しないと、元の文字列が後に続きます。

```json
{"suggestions":[{"score":0.2738218307495117,"text":"nobel prize"},{"score":0.06113471835851669,"text":"noble prize"}]}
```

既定のモードの `"when_not_in_index"` では、2 つの単語がどちらもフィールドにあるので、同じ文字列は `{"suggestions":[]}` になります。フィールドに無い単語は、このモードでも候補を受けます。`{"field": "title_shingles", "text": "nobl prize"}` では、「nobel」と「noble」はどちらも 1 回の編集で届き、bigram の「nobel prize」によって「nobel」が先になります。

```json
{"suggestions":[{"score":0.2662535011768341,"text":"nobel prize"},{"score":0.055169906467199326,"text":"noble prize"}]}
```

本文は次のキーを受けます。`field` と `text` は必須で、省いたキーと `null` は既定値になります。

| キー | 型 | 既定値 | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | string | — | 候補と n-gram の頻度を取る、索引済みの Text フィールド。unigram も出す shingle フィルターで解析する。`text` はこのフィールドのアナライザーで解析する。`_id` は不可 |
| `text` | string | — | 修正する文字列。単語の無い文字列には修正候補を返さない。単語が [`max_suggest_tokens`](configuration.md#indexquery_limits-セクション)（既定 1000）を超える文字列は、`token_limit` を見る前に `400 Bad Request` で拒否される |
| `size` | integer | `5` | 返す修正候補の最大数。1〜100 |
| `gram_size` | integer | フィールドの shingle フィルターの `max_shingle_size`。無ければ `1` | 点を付ける n-gram の最大の長さ。1 以上 |
| `real_word_error_likelihood` | number | `0.95` | 元の単語を残したときの channel の点。0 より大きい |
| `confidence` | number | `1.0` | 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。0 以上。`0` なら点にかかわらず良いものを返す |
| `max_errors` | number | `0.5` | 修正候補が変える単語の最大数。0 より大きい。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1 |
| `separator` | string | `" "` | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。空は不可 |
| `token_limit` | integer | `10` | 単語がこの数以上の文字列には修正候補を返さない。1〜1,000 |
| `smoothing` | object | stupid backoff、`0.4` | フィールドにまれにしか無い、または無い n-gram に確率を与える方法。`{"stupid_backoff": {"discount": 0.4}}`、`{"laplace": {"alpha": 0.5}}`、`{"linear_interpolation": {"trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1}}` のどれか 1 つ。`discount` と `alpha` は省くと示した値になる。3 つの lambda は必須で、和が 1 でなければならない |
| `pre_tag`, `post_tag` | string | なし | 修正候補の `highlighted` で、変えた単語の連なりごとに前後に置くタグ。両方を指定するか、どちらも指定しない |
| `num_sug` | integer | `5` | 単語ごとの候補の最大数。1 以上（Elasticsearch の direct generator の `size`） |
| `suggest_mode` | string | `"when_not_in_index"` | 単語が候補を受けるとき。[`POST /v1/suggest`](#スペル修正の候補) と同じ。`"when_not_in_index"` では、フィールドにある単語は候補を受けないので、実在する単語の誤りを直すには `"always"` が要る |
| `comparator` | string | `"score"` | 有望な候補を残す前の、単語の候補の並べ方。`"score"`（スコア、次に文書頻度の順。Elasticsearch の phrase suggester と同じ）、`"noisy_channel"`、`"frequency"` のいずれか |
| `max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`string_distance` | | [`POST /v1/suggest`](#スペル修正の候補)と同じ | 候補を出すチェッカーの設定 |
| `readings` | boolean | `false` | 各単語に、フィールドで同じ読みの語も候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |

設定は `PhraseSuggestRequest` のもので、[句の要求](../laurus/spelling_correction.md#句の要求)で説明しています。

不正な本文は、ほかのエンドポイントと同じく、キーを示した `400 Bad Request` で拒否されます。受けないキー、型の違う値、`field` か `text` が無いこと、知らないモード・順序・文字列の距離の名前、不正な `smoothing` が対象です。

```json
{"error":{"code":400,"message":"smoothing must have exactly one of \"stupid_backoff\", \"laplace\" and \"linear_interpolation\""}}
```

`post_tag` の無い `pre_tag` とその逆も拒否されます。

```json
{"error":{"code":400,"message":"pre_tag and post_tag must be set together"}}
```

`_id` のように、索引済みの Text フィールドでないフィールドも拒否されます。

```json
{"error":{"code":400,"message":"Invalid argument: suggest_phrase: field '_id' holds the document ids; suggestions come from the words of a Text field"}}
```

`size` の 0 のように、エンジンが拒否する値も同じです。

```json
{"error":{"code":400,"message":"Invalid argument: suggest_phrase: size must be 1 to 100, got 0"}}
```

処理の量は、単語とその候補の数とともに増えます。組み合わせの探索が 10,000,000 手を超えると、これも `400 Bad Request` で拒否され、`max_errors` か `token_limit` を下げるよう求めます。

## JSON フィールド値の型推論

ドキュメント投入リクエスト（`PUT /v1/documents/{id}` または
`POST /v1/documents/{id}`）のボディに含まれる `fields` の各値は、
laurus-cli や laurus-mcp と共通の正典コンバータ `json_to_document` により、
スキーマレス取り込みと同じ推論ルールでエンジンの
[`DataValue`](../concepts/schema_and_fields.md) に変換されます。これにより
HTTP・gRPC・CLI・MCP のすべての経路で挙動が一致します。

| JSON 値 | 推論されるフィールド型 | 備考 |
| :--- | :--- | :--- |
| `null` | (スキップ) | フィールドごと省略されます（明示的な null としてもエンジンには送られません）。 |
| `true` / `false` | `boolean` | |
| 整数（`i64` に収まる） | `integer` | |
| 浮動小数点 / 巨大整数 | `float` | |
| `"text"` | `text` | |
| `[1, 2, 3]`（全要素 integer） | `integer`（`multi_valued: true`） | 多値数値フィールド。 |
| `[1.0, 2.5]`（非整数を含む数値配列） | `float`（`multi_valued: true`） | |
| `[]`（空配列） | (スキップ) | 要素型を決定できないためフィールドはスキップされます。 |
| `{"latitude": ..., "longitude": ...}` | `geo` | |
| `{"lat": ..., "lon": ...}` / `{"lat": ..., "lng": ...}` | `geo` | latitude / longitude の短縮別名を受け付けます。 |
| `{"x": ..., "y": ..., "z": ...}` | `geo3d` | 3 キーすべて必須、有限な数値、ECEF メートル単位。`lat`/`lon` キーとの混在は拒否されます。 |
| `[{"latitude": 35.6, "longitude": 139.7}, ...]`（全要素が地理 object） | `geo`（`multi_valued: true`） | 多値地理フィールド。`lat` / `lon` / `lng` の別名も受け付けます。ドキュメント取得時は `{"latitude", "longitude"}` object の配列として返されます。 |
| `[{"x": ..., "y": ..., "z": ...}, ...]`（全要素が 3D object） | `geo3d`（`multi_valued: true`） | 多値 3D 地理フィールド。取得時は `{"x", "y", "z"}` object の配列として返されます。1 つの配列に 2D と 3D の object を混在させると拒否されます。 |
| `["2024-01-01T00:00:00Z", "2024-06-15T21:00:00+09:00"]`（全要素が RFC 3339 文字列） | `date_time`（`multi_valued: true`） | 多値日時フィールド（Issue #1184）。ここで日時として認識されるのは RFC 3339 文字列のみです。ドキュメント取得時は UTC に正規化した RFC 3339 文字列の配列（例: `"2024-06-15T12:00:00+00:00"`）として返されます。 |
| `["a", "b"]`（全要素が文字列だが、全要素が RFC 3339 ではない） | `text`（`multi_valued: true`） | 多値テキストフィールド（Issue #1175）。各要素は独立に解析されます。term クエリはいずれかの要素がタームを含めばマッチし、フレーズクエリは slop がフィールドの `position_increment_gap`（デフォルト 100）に達しない限り 2 つの要素をまたぎません。ドキュメント取得時は文字列の配列として返されます。 |
| `[true, false]`（全要素がブール値） | `boolean`（`multi_valued: true`） | 多値ブールフィールド（Issue #1180）。`flags:true` のような term クエリはいずれかの要素が値と等しければマッチします。ドキュメント取得時はブール値の配列として返されます。 |
| `{"data": "<base64>", "mime": "..."}` | `bytes` | `mime` は省略可能。マルチモーダルなベクトルフィールド（`Text` と `Bytes` の両方を受け付ける embedder）に対して、素の文字列と画像バイト列を区別するために使います — 詳細は [スキーマとフィールド](../concepts/schema_and_fields.md) を参照してください。 |

以下の場合、ゲートウェイは HTTP 400（`Bad Request`）を返します:

- 配列が混在型もしくは非数値要素を含む（例: `[1, "x"]` や `[true, 1]`）、または 2D と 3D の地理 object を混在させている（例: `[{"lat": ...}, {"x": ...}]`）
- オブジェクトが上記のいずれの形にも一致しない（2D は latitude/longitude
  キーが、3D は `x`/`y`/`z` のいずれかが欠けている、または `data` が
  文字列でない、など）
- 緯度が `[-90, 90]` の範囲外、または経度が `[-180, 180]` の範囲外
- 3D ECEF の座標が有限値でない（`NaN` / `Inf`）
- 同一オブジェクトに複数の形（2D の `lat`/`lon`、3D の `x`/`y`/`z`、
  Bytes の `data`）のキーが混在

ベクトルフィールドは JSON だけからは推論できません（次元数・距離関数・
embedder の設定を値だけから復元できないため）。スキーマで明示的に
宣言する必要があります。宣言済みのベクトルフィールドに数値配列が送られた
場合は自動的に `f32` ベクトルへキャストされるので、REST クライアントは
埋め込みベクトルを通常の JSON 配列として送信できます。バイト列フィールドは
上表の `{"data", "mime"}` オブジェクト形式、または宣言済み `Bytes`
フィールドであれば素の base64 文字列でも投入できます。

### 3D 地理クエリ

3D ECEF クエリは `query` に渡す Lexical DSL 文字列をそのまま再利用します。ゲートウェイは文字列を変更せずエンジンへ転送するため、gRPC 経由と同じ DSL 形式が HTTP 経由でも動作します:

```bash
curl -X POST http://localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "position:geo3d_distance(-3955182, 3350553, 3700276, 5000)",
    "limit": 10
  }'
```

`geo3d_bbox` および `geo3d_nearest` の構文は [Query DSL → 3D 地理クエリ](../concepts/query_dsl.md#3d-地理クエリgeo3d_) を参照してください。

## リクエスト/レスポンス形式

server の時間の上限 `server.search_timeout_ms`（既定 30 秒）か lexical の `timeout_ms` を
超えた検索・batch の検索・綴りの候補・句の修正候補は、上限を名指すメッセージとともに
`504 Gateway Timeout` で失敗します（Issue #1965）。
[部分の結果](#部分の結果を返す検索)を求めた検索が、呼び出しの上限の前に切れたときを除きます。接続を閉じると、server の側でその呼び出しの
仕事が止まります。gRPC のサービスが取り消しと報告した呼び出しは `499`（Client Closed Request）
になります。[gRPC API → 時間の上限と取り消し](grpc_api.md#時間の上限と取り消し) を参照してください。

すべてのリクエストおよびレスポンスボディは JSON を使用します。JSON の構造は gRPC の protobuf メッセージに対応しています。メッセージ定義の詳細は [gRPC API リファレンス](grpc_api.md)を参照してください。

各キーは、上の各節で説明した JSON の型の値を取ります（多くは 1 つの型で、たとえば `highlight` は配列かオブジェクトを取ります）。省略できるキーでは、`null` は省略と同じです。ほかの型の値は、キーを名指しするメッセージ付きの `400 Bad Request` で拒否され、何も書き込まれず、検索も行われません。真偽値に対する文字列の `"true"` や数値の `1`（Issue #1511）、数値に対する文字列の `"2"`、文字列に対する数値の `1`、オブジェクトに対する文字列や配列（Issue #1524）がこれに当たります。これらの修正より古いサーバーは、そうした値を省略として読むか、捨てていました。アナライザーの文字フィルター・トークナイザー・トークンフィルターのパラメータ（Issue #1478）と、エンベッダーのパラメータ（Issue #1702）は、代わりにサーバーが検査します。そのメッセージは、アナライザーとコンポーネント、またはエンベッダーを名指しした後に serde による問題の説明を続けます。この説明は、足りないキーの名前は示しますが、型の違う値については期待する型だけを示します（[インデックスの作成](#インデックスの作成) を参照）。`POST /v1/search/batch` では、メッセージが失敗したクエリの位置から始まり（`queries[1]: query must be a string` など）、どのクエリも実行されません。

本文のどのオブジェクトも、上の各節で説明したキーだけを取ります。それ以外のキー、たとえば `text` のオプションで書き間違えた `"indexd"`、フィールドの変更の `"dry_rn"`、検索の `"limt"` は、キーとオブジェクトを名指しするメッセージ付きの `400 Bad Request` で拒否され、何も書き込まれず、検索も行われません（Issue #1706）。どのキーでも `null` は省略と同じなので、値が `null` の知らないキーは報告しません。スキーマの `fields`・`analyzers`・`embedders`、`field_boosts`、文書の `fields` のキーは利用者が決める名前なので、検査しません。アナライザーのコンポーネントとエンベッダーのキーは、サーバーが検査します（上記）。この修正より古いサーバーは、そうしたキーを捨てていました。`"dry_rn": true` は変更を試すのではなく適用し、`"limt"` はデフォルトの件数で検索していました。たとえば次のようになります。

```bash
curl -X PATCH http://localhost:8080/v1/schema/fields/body \
  -H 'Content-Type: application/json' \
  -d '{"field_option": {"text": {"stored": false}}, "dry_rn": true}'
# => {"error":{"code":400,"message":"unknown key \"dry_rn\" in the request body (expected \"field_option\", \"reindex\", or \"dry_run\")"}}
```

# MCP ツールリファレンス

laurus MCP サーバーは以下のツールを公開しています。

ツールが取らない引数（`dry_run` を書き間違えた `"dryrun"` など）は、その引数を名指しするツールのエラーになり（例: ``failed to deserialize parameters: unknown field `dryrun` ...``）、ツールは何もしません（Issue #1707）。引数を取らないツールは、どの引数も拒否します。`fusion`・`field_boosts`・`highlight`・`rescore`・`group_by` の中の JSON は、HTTP の gateway が要求の本文を読むのと同じ読み方をします。そのため、`fusion`（中の `rrf`・`weighted_sum` も）・`highlight`・`rescore`（中の `late_interaction` も）・`group_by` が取らないキーは、そのキーを名指しするツールのエラーになり（例: ``Invalid highlight JSON: unknown key "tags" in highlight (expected "fields", ...)``）、ツールは何もしません（Issue #1706）。値が `null` のキーは省略と同じなので、報告しません。`field_boosts` のキーはフィールドの名前です。

## connect

実行中の laurus-server gRPC エンドポイントに接続します。`--endpoint` フラグなしでサーバーを起動した場合や、実行時に別の laurus-server に切り替える場合に、他のツールを使用する前にこのツールを呼び出してください。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `endpoint` | string | はい | gRPC エンドポイント URL（例: `http://localhost:50051`） |

### 例

```text
Tool: connect
endpoint: "http://localhost:50051"
```

結果: `Connected to laurus-server at http://localhost:50051.`

---

## create_index

指定されたスキーマで新しい検索インデックスを作成します。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `schema_json` | string | はい | JSON 文字列としてのスキーマ定義 |

### スキーマ JSON フォーマット

FieldOption は serde の externally-tagged 表現を使用します（バリアント名がキーになります）：

```json
{
  "dynamic_field_policy": "Dynamic",
  "fields": {
    "title":     { "Text":    { "indexed": true, "stored": true } },
    "body":      { "Text":    {} },
    "score":     { "Float":   {} },
    "count":     { "Integer": {} },
    "active":    { "Boolean": {} },
    "created":   { "DateTime": {} },
    "embedding": { "Hnsw":    { "dimension": 384 } }
  }
}
```

オプションの `dynamic_field_policy` キーは、スキーマに宣言されていないフィールドが投入ドキュメントに含まれる場合の挙動を制御します。指定可能な値は `"Strict"` / `"Dynamic"`（デフォルト）/ `"Ignore"`。**警告**: `"Dynamic"` では integer フィールドに入ってきた float 値が静かに切り捨てられます（`3.14` → `3`）。厳密さが必要なら `"Strict"` を使用してください。詳細な挙動マトリクスは [スキーマとフィールド](../concepts/schema_and_fields.md#動的スキーマ) を参照してください。

この JSON は `schema.toml` と同じ型で読まれます。そのため、書き間違えた `"indexd"` のように、テーブルが宣言していないキーはキーを名指しするエラーになり（例: ``Failed to parse schema JSON: unknown field `indexd` ...``）、インデックスは作られません（Issue #1700）。`add_field` と `update_field` の `field_option_json` も同じです。

### 例

```text
Tool: create_index
schema_json: {"fields": {"title": {"Text": {}}, "body": {"Text": {}}}}
```

結果: `Index created successfully at /path/to/index.`

3D ECEF 座標を扱う `Geo3d` フィールドを含むスキーマ:

```json
{
  "fields": {
    "title":    { "Text":  { "indexed": true, "stored": true } },
    "position": { "Geo3d": { "indexed": true, "stored": true } }
  }
}
```

座標系については [3D 地理検索 (ECEF)](../concepts/geo3d.md) を参照してください。`Geo3d` フィールドは `geo3d_distance` / `geo3d_bbox` / `geo3d_nearest` / `geo3d_polyline` / `geo3d_polygon` の DSL 形式で検索できます（後述の **search** ツールを参照）。

---

## get_stats

現在の検索インデックスの統計情報（ドキュメント数、ベクトルフィールド情報など）を取得します。

### パラメーター

なし。

### 結果

```json
{
  "document_count": 42,
  "vector_fields": {
    "embedding": {
      "vector_count": 42,
      "dimension": 384
    }
  }
}
```

`vector_fields` はフィールド名をキーとするマップで、各エントリにはインデックス済みベクトル数とフィールドに設定された次元数が含まれます。

---

## get_schema

現在のインデックスのスキーマ（全フィールド定義と設定）を取得します。

### パラメーター

なし。

### 結果

```json
{
  "fields": {
    "title": { "Text": { "indexed": true, "stored": true } },
    "body": { "Text": {} },
    "embedding": { "Hnsw": { "dimension": 384 } }
  },
  "default_fields": ["title", "body"]
}
```

---

## put_document

インデックスにドキュメントを上書き（upsert）します。同じ ID のドキュメントが既に存在する場合、全チャンクが削除されてから新しいドキュメントがインデックスされます。ドキュメント追加後は `commit` を呼び出してください。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `id` | string | はい | 外部ドキュメント識別子 |
| `fields` | object | はい | JSON オブジェクトとしてのドキュメントフィールド |

### 例

```text
Tool: put_document
id: "doc-1"
fields: {"title": "Hello World", "body": "これはテストドキュメントです。"}
```

結果: `Document 'doc-1' put (upserted). Call commit to persist changes.`

**Geo3d 値を含む例:**

```text
Tool: put_document
id: "drone-1"
fields: {"title": "東京上空のドローン", "position": {"x": -3955182.0, "y": 3350553.0, "z": 3700276.0}}
```

MCP サーバーは 3D ECEF 点を `x`、`y`、`z` キーを持つ JSON オブジェクト（メートル単位）として受け付けます。これは HTTP ゲートウェイや laurus-cli と同じ形式です（[HTTP Gateway](../laurus-server/http_gateway.md) の「JSON フィールド値の型推論」セクション参照）。

---

## add_document

インデックスにドキュメントを新しいチャンクとして追加します。`put_document` とは異なり、同じ ID の既存ドキュメントを削除せずに追記します。大きなドキュメントをチャンクに分割する際に便利です。ドキュメント追加後は `commit` を呼び出してください。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `id` | string | はい | 外部ドキュメント識別子 |
| `fields` | object | はい | JSON オブジェクトとしてのドキュメントフィールド |

### 例

```text
Tool: add_document
id: "doc-1"
fields: {"title": "Hello World - Part 2", "body": "これは続きです。"}
```

結果: `Document 'doc-1' added as chunk. Call commit to persist changes.`

---

## put_documents

1 回の呼び出しで多数のドキュメントを Put（Upsert）します。エントリは入力順に逐次適用され、バッチ全体で WAL fsync は 1 回です — ドキュメントごとに `put_document` を呼ぶよりはるかに高速です。1 バッチ内で重複した ID はデデュープされます（最後の出現が勝ち）。実行後に `commit` を呼び出してください。

### パラメータ

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `documents` | array | はい | `{"id": "...", "fields": {...}}` エントリの配列。各エントリの `fields` は `put_document` と同じ形式 |

### 例

```text
Tool: put_documents
documents: [
  {"id": "doc-1", "fields": {"title": "Hello"}},
  {"id": "doc-2", "fields": {"title": "World"}}
]
```

結果: `2 documents put (upserted). Call commit to persist changes.`

失敗した場合は該当エントリで中断し、適用済みの prefix はロールバックされないため、バッチ（またはその suffix）の再試行は冪等です。

---

## add_documents

1 回の呼び出しで多数のドキュメントを新しいチャンクとして追加します。`put_documents` と異なり既存ドキュメントは削除されないため、ID を繰り返すと同一論理ドキュメントの複数チャンクになります。バッチ全体で WAL fsync は 1 回です。実行後に `commit` を呼び出してください。

### パラメータ

`put_documents` と同じです。

### 例

```text
Tool: add_documents
documents: [
  {"id": "doc-1", "fields": {"title": "Part 1"}},
  {"id": "doc-1", "fields": {"title": "Part 2"}}
]
```

結果: `2 documents added as chunks. Call commit to persist changes.`

---

## get_documents

外部 ID で全ドキュメント（チャンクを含む）を取得します。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `id` | string | はい | 外部ドキュメント識別子 |

### 結果

```json
{
  "id": "doc-1",
  "documents": [
    { "fields": { "title": "Hello World", "body": "これはテストドキュメントです。" } }
  ]
}
```

---

## delete_documents

外部 ID で全ドキュメント（チャンクを含む）を削除します。削除後は `commit` を呼び出してください。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `id` | string | はい | 外部ドキュメント識別子 |

結果: `Documents 'doc-1' deleted. Call commit to persist changes.`

---

## commit

保留中の変更をディスクにコミットします。変更を検索可能かつ永続的にするため、`put_document`、`add_document`、または `delete_documents` の後に必ず呼び出してください。

### パラメーター

なし。

結果: `Changes committed successfully.`

---

## add_field

インデックスにフィールドを追加します。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `name` | string | はい | フィールド名 |
| `field_option_json` | string | はい | JSON 形式のフィールド設定 |

### 例

```json
{
  "name": "category",
  "field_option_json": "{\"Text\": {\"indexed\": true, \"stored\": true}}"
}
```

結果: `{"fields":["title","category","embedding"],"message":"Field 'category' added successfully."}`

`fields` は変更後のスキーマのフィールド名で、順序は決まっていません。

---

## delete_field

インデックスからフィールドを削除します。lexical フィールドのデータはすべてのセグメントから捨てられ、インデックスの大きさに比例して時間がかかります。ベクトルフィールドのファイルは、同じ名前のフィールドを追加し直すまで残ります。あとで同じ名前のフィールドを追加すると、空の状態から始まります（[フィールドの削除](../concepts/schema_and_fields.md#フィールドの削除)を参照）。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `name` | string | はい | 削除するフィールド名 |

### 例

```text
Tool: delete_field
name: "category"
```

結果: `{"fields":["embedding","title"],"message":"Field 'category' deleted successfully."}`

---

## update_field

既存のフィールドの型やオプションを変更します。変更は `metadata_only`（既存のデータに影響せず、常に適用）、`reindex`（フィールドをインデックスにあるデータから作り直す）、`destructive`（フィールドの既存のデータを捨てる）のいずれかに分類されます。規則は[フィールドの変更](../concepts/schema_and_fields.md#フィールドの変更)を参照してください。`reindex` と `destructive` の変更は、`reindex` が `true` でなければ拒否されます。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `name` | string | はい | 変更するフィールド。既に存在している必要があります |
| `field_option_json` | string | はい | JSON 形式のフィールドの新しい設定。`add_field` と同じ形式 |
| `reindex` | boolean | いいえ | `reindex` か `destructive` の変更を適用します（デフォルト: `false`） |
| `dry_run` | boolean | いいえ | 何も適用せずに変更を分類します（デフォルト: `false`） |

`field_option_json` はフィールドのオプション全体を置き換えます。省略したキーは、フィールドの今の値ではなくデフォルト値になります。`Hnsw`・`Flat`・`MultiVector` のフィールドでは `dimension` も同じで、デフォルトは `128` です。

### 例

`embedding` フィールドを `{"Hnsw": {"dimension": 384}}` で作った場合:

```json
{
  "name": "embedding",
  "field_option_json": "{\"Hnsw\": {\"dimension\": 384, \"m\": 32}}",
  "dry_run": true
}
```

結果: `{"classification":"reindex","fields":["title","embedding"],"message":"Dry run: change to field 'embedding' classified."}`

同じ呼び出しから `dry_run` を除くと、変更に `reindex` が要るため、ツールエラーになります:

```text
Failed to update field: code: 'Client specified an invalid argument', message: "Invalid argument: updating field 'embedding' requires rebuilding or discarding existing data (classified as Reindex); enable `reindex` to proceed"
```

`"dry_run": true` の代わりに `"reindex": true` を指定すると、変更が適用されます:

結果: `{"classification":"reindex","fields":["title","embedding"],"message":"Field 'embedding' updated successfully."}`

結果に含まれるのはフィールド名で、スキーマではありません。フィールドの新しいオプションは `get_schema` で確認してください。

---

## search

laurus 統一クエリ DSL を使用してドキュメントを検索します。Lexical 検索、Vector 検索、ハイブリッド検索を単一のクエリ文字列でサポートします。

### パラメーター

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `query` | string | はい | laurus 統一クエリ DSL による検索クエリ |
| `limit` | integer | いいえ | 最大結果数（デフォルト: 10）。`offset + limit` はサーバの `max_result_window`（既定 10,000）以下にする |
| `offset` | integer | いいえ | ページネーション用スキップ数（デフォルト: 0） |
| `fusion` | string | いいえ | ハイブリッド検索用の融合アルゴリズム（JSON、[値の型](#値の型)を参照） |
| `field_boosts` | string | いいえ | フィールド毎のブースト係数（JSON、[値の型](#値の型)を参照） |
| `highlight` | string | いいえ | フィールドごとのハイライト済みフラグメント（JSON、[ハイライトの例](#ハイライトの例)と[値の型](#値の型)を参照） |
| `rescore` | string | いいえ | 上位の結果の late interaction による再採点（JSON、[再採点の例](#再採点の例)を参照） |
| `group_by` | string | いいえ | 結果のフィールド値によるグループ化（JSON）。指定すると `limit` と `offset` はグループの数を数える（[グループ化の例](#グループ化の例)を参照） |
| `track_total_hits` | integer または boolean | いいえ | 一致する文書を数え、その数を `total_hits` で返す。整数 `n` は `n` 件まで正確に数え、`true` はすべての一致を数え、`false`（既定）は数えない。JSON の文字列ではなく値で渡す（[総ヒット数の例](#総ヒット数の例)を参照） |
| `spell_correction` | object | いいえ | 検索で見つかった文書が少ないときクエリのスペルを修正し、見つかったものを `spell_correction` で返す。JSON の文字列ではなくオブジェクトで渡し、`{}` は既定の設定（[スペル修正の例](#スペル修正の例)を参照） |
| `sort_by` | object | いいえ | lexical のクエリの結果を、スコアの代わりに、フィールドの値か、`center` からの距離で並べる。JSON の文字列ではなくオブジェクトで渡す（[並べ替えの例](#並べ替えの例)を参照） |
| `distance` | object | いいえ | 各結果の、`center` からの距離（メートル）を `distance` で返す。どの種類のクエリでも使え、結果の順は変えない。JSON の文字列ではなくオブジェクトで渡す（[並べ替えの例](#並べ替えの例)を参照） |
| `allow_partial_results` | boolean | いいえ | server の時間の上限で切れた検索が、誤りの代わりに集めたものを返す（Issue #1980）。結果には `"partial": true` と、上限と段を名指す `partial_reason` が付き、求めた `total_hits` は、数えるのが止まったとき下限になる。こうした検索は server の `search_timeout_ms` の 90% で止まる。そのときまでに仕事が終わっていなければ（埋め込みを待つ間など）、呼び出しは 100% の上限で失敗する。途中までの仕事では誤った hit になる段（filter や語の展開など）は何も返さない。既定は `false` |

### クエリ DSL の例

#### Lexical 検索

| クエリ | 説明 |
| :--- | :--- |
| `hello` | デフォルトフィールド全体のターム検索 |
| `title:hello` | フィールド指定のターム検索 |
| `title:hello AND body:world` | ブール AND |
| `"exact phrase"` | フレーズ検索 |
| `roam~2` | ファジー検索（編集距離 2） |
| `count:[1 TO 10]` | 範囲検索 |
| `title:helo~1` | フィールド指定のファジー検索 |

#### 3D 地理検索

| クエリ | 説明 |
| :--- | :--- |
| `position:geo3d_distance(x, y, z, distance_m)` | `(x, y, z)` を中心とした最大距離（メートル単位）の球 |
| `position:geo3d_bbox(min_x, min_y, min_z, max_x, max_y, max_z)` | 3D 軸並行バウンディングボックス |
| `position:geo3d_nearest(x, y, z, k)` | クエリのほかの句に合うドキュメントのうち、`(x, y, z)` に最も近い `k` 件 |
| `position:geo3d_polyline((x, y, z, ...), distance_m)` | 頂点 `(x, y, z)` を順につないだ線分から `distance_m` メートル以内 |
| `position:geo3d_polygon((x, y, z, ...), (x, y, z, ...), ...)` | 地球の中心から見た方向が多角形の内側（高さは問わない）。外周の頂点 `(x, y, z)` を先に、続けて各穴の頂点 |

`position` はフィールド名で、スキーマで宣言した実際の `Geo3d` 型フィールドに置き換えてください。完全な DSL 構文は [Query DSL → 3D 地理クエリ](../concepts/query_dsl.md#3d-地理クエリgeo3d_) を参照してください。

#### Vector 検索

| クエリ | 説明 |
| :--- | :--- |
| `content:"cute kitten"` | 特定フィールドでの Vector 検索（クォート付き） |
| `content:python` | 特定フィールドでの Vector 検索（クォートなし） |
| `content:"cute kitten"^0.8` | 重み付き Vector 検索 |
| `a:"cats" b:"dogs"^0.5` | 複数の Vector クエリ |

32 ビットの浮動小数点数に収まらない重み（`^`）はエラーになり、どの句も埋め込む前に返されます（Issue #1552）。

#### ハイブリッド検索

| クエリ | 説明 |
| :--- | :--- |
| `title:hello content:"cute kitten"` | Lexical + Vector（OR/union — いずれかの結果を返す） |
| `title:hello +content:"cute kitten"` | Lexical + Vector（AND/intersection — 両方にマッチした結果のみ） |
| `+title:hello +content:"cute kitten"` | 両方必須（AND）。Lexical フィールドの `+` は required clause |
| `title:hello AND body:world content:"cats"^0.8` | ブール Lexical + 重み付き Vector |

### 融合アルゴリズムの例

```json
{"rrf": {"k": 60.0}}
```

```json
{"weighted_sum": {"lexical_weight": 0.7, "vector_weight": 0.3}}
```

`k` は `0` 以上、各重みは `0` 以上 `1` 以下で、少なくとも一方が `0` より大きくなければなりません。それ以外の値はサーバーが拒否し、ツールはそのエラーを返します（Issue #1540）。

### フィールドブーストの例

```json
{"title": 2.0, "body": 1.0}
```

各ブーストは `0` 以上でなければなりません（`-0` は拒否されます）。それ以外のブーストはサーバーが拒否し、ツールはそのエラーを返します（Issue #1540）。

### ハイライトの例

`highlight` はフィールドごとのハイライト済みフラグメントを要求します（Issue #1134）。ハイライトはこのツールの lexical クエリに従うため、Vector-only のクエリはハイライトを生成しません。また `stored: true` のテキストフィールドのみハイライト可能です。省略形はフィールド名の配列だけです。

```json
["body"]
```

オブジェクト形式では `HighlightConfig` の各設定（`max_fragments`、`fragment_size`、`tag`、`css_class`、`require_field_match`、`max_analyzed_chars`、`return_entire_field_if_no_highlight`）を追加できます。

```json
{"fields": ["body"], "max_fragments": 2, "tag": "em"}
```

### 値の型

`fusion`・`field_boosts`・`highlight` は、HTTP ゲートウェイの[検索](../laurus-server/http_gateway.md#検索)と同じ JSON を取ります（Issue #1523）。

- `fusion` には `rrf`（`{"k": 60}`）と `weighted_sum`（`{"lexical_weight": 0.5, "vector_weight": 0.5}`）のどちらか一方だけを指定します。どちらもオブジェクトで、数値を省略すると、ここに示した値になります。
- `field_boosts` の各ブーストは数値です。
- `highlight` のフィールド名は文字列、`max_fragments` と `fragment_size` は `0` から `4294967295` までの整数、`max_analyzed_chars` は `0` から `18446744073709551615` までの整数、`require_field_match` と `return_entire_field_if_no_highlight` は `true` か `false`、`tag` と `css_class` は文字列です。

`null` はキーの省略と同じです。パラメータ全体を指定しないときは、パラメータを省略します。文字列の `null` はツールエラーになります（HTTP ゲートウェイは `null` の `fusion`・`field_boosts`・`highlight` を省略として読みます）。ほかの型の値と範囲外の整数は、キーを名指しするツールエラーになり、検索は行われません。たとえば `highlight` の `{"fields": ["body"], "max_fragments": "1"}` は次のエラーを返します。

```text
Invalid highlight JSON: highlight: max_fragments must be an integer between 0 and 4294967295
```

この修正より古い laurus-mcp は、そうした値を省略として読んでいました。`{"rrf": {"k": "1"}}` は `k` が 60 になり、`{"title": "2"}` は何もブーストしませんでした。また、文字列でないフィールド名を捨て、`4294967295` を超える `max_fragments`・`fragment_size` を折り返し（`4294967297` は `1` になる）、2 つのアルゴリズムの両方があれば `rrf` を使っていました。

HTTP ゲートウェイと違い、`highlight` はフィールドを 1 つ以上指定しなければなりません。`[]`・`{}`・`{"fields": []}` は、ハイライトを要求しないことではなく、ツールエラーになります。

### 再採点の例

`rescore` は、上位 `window_size` 件（既定 100）を `MultiVector` フィールドに対する late interaction で並べ替えます（Issue #1351）。再採点した結果の `score` は late interaction（MaxSim）のスコアです。クエリは、フィールドのトークン単位のエンベッダー（`candle_colbert`）が埋め込むテキスト:

```json
{"late_interaction": {"field": "body_colbert", "text": "how do lifetimes work"}}
```

か、クエリのトークンベクトルです。

```json
{"window_size": 50, "late_interaction": {"field": "body_colbert", "vectors": [[0.1, 0.2], [0.3, 0.4]]}}
```

不正な `rescore` はツールのエラーになります。`search_batch` には `rescore` パラメーターはありません。[late interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore)を参照してください。

### グループ化の例

`group_by` を指定すると、結果をフィールド値でグループ化します（Issue #1297）。各結果はグループの最上位の hit で、`inner_hits` にグループの 2 番目以降の hit が、`group_key` に共有する値が入ります。1 つの id で追加した chunk は `_id` を共有するので、`_id` でグループ化すると、各文書が 1 回ずつ、その chunk を最大 `group_size - 1` 件添えて返ります（`group_size` の既定は 1、上限は 100）。

```json
{"field": "_id", "group_size": 2}
```

`manual` として 3 つ、`faq` として 1 つの chunk を追加したとき、クエリ `body:rust` の結果は次のとおりです。

```json
{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"group_key":"manual","id":"manual","inner_hits":[{"fields":{"body":"Borrowing in Rust"},"group_key":"manual","id":"manual","score":0.012359549291431904}],"score":0.012571428902447224},{"fields":{"body":"Why Rust has no garbage collector"},"group_key":"faq","id":"faq","score":0.010891089215874672}]}
```

フィールドには、単一値で保存された `Text`・`Integer`・`Float`・`Boolean`・`DateTime` のフィールドも使えます。不正な `group_by` はツールのエラーになります。[検索結果のグループ化](../concepts/search/result_grouping.md)を参照してください。

### 総ヒット数の例

`track_total_hits` を指定すると、ページの外まで一致する文書を数えます（Issue #1472）。値は HTTP ゲートウェイの [`track_total_hits`](../laurus-server/http_gateway.md#総ヒット数付き検索) と同じで、整数 `n` は `n` 件まで正確に数え、`true` はすべての一致を数え、`false`（指定しないときも同じ）は数えません。`fusion` や `group_by` と違い、文字列ではなく JSON の値で渡します。結果には `"total_hits"` が付き、その `"relation"` は、正確な件数なら `"eq"`、下限なら `"gte"` です。[グループ化の例](#グループ化の例)の 4 つの chunk（そのうち 3 つが "rust" を含む）に対して `{"query": "body:rust", "limit": 1, "track_total_hits": 2}` を実行すると、次のようになります。

```json
{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"id":"manual","score":0.012571428902447224}],"total_hits":{"relation":"gte","value":2}}
```

`true` では、総数は `{"relation":"eq","value":3}` になります。数えることにはコストがあるので、必要な数までにとどめてください。ベクトル検索・ハイブリッド検索・グループ化した検索で何を数えるかは、[総ヒット数](../laurus/engine.md#総ヒット数)を参照してください。整数・真偽値以外の値（`"1000"` など）はツールのエラーになります。

```text
track_total_hits must be true, false or an integer between 0 and 18446744073709551615
```

### スペル修正の例

`spell_correction` を指定すると、検索で見つかった文書が少ないとき、クエリのスペルを修正します（Issue #1960）。キーと既定値は HTTP ゲートウェイの [`spell_correction`](../laurus-server/http_gateway.md#スペル修正付き検索) と同じです。検索の件数が `suggest_below`（既定は 10）未満なら、クエリの各語がそのフィールドのタームから候補を受け、語を候補で置き換えたクエリ（collation）で検索して、文書が見つかるかを確かめます。既定では各語の最もよい候補で 1 回だけ試し、`max_collation_tries` と `max_collations` を指定すると、次の組み合わせもよい順に試します（Issue #1991）。件数が `replace_below`（既定は 0 で、置き換えない）未満なら、検索結果は最初の collation のものになります。`break_words` は語をターム 2 つに分け（"icecream" を `"ice cream"` に。collation では句にする）、`combine_words` は隣り合う 2 語を 1 つにつなぎます（"ice cream" を "icecream" に）。どちらも既定では無効です（Issue #1998）。`language_model` は shingle のフィールドを `field` に持つオブジェクトで、collation を、Solr の順位の代わりに、そのフィールドの n-gram の言語モデルの点の順に試します。単語の 2 つの修正候補のうち、次の単語に合うほうが先になります。`language_model` の残りのキーは [`suggest_phrase`](#suggest_phrase) ツールの `smoothing`・`real_word_error_likelihood`・`gram_size`・`separator` と、`max_errors`（既定ではすべての単語）です（Issue #2004）。`language_model` の `confidence` を指定すると、書いたままのクエリの点にこれを掛けた値を超える collation だけを試します（既定は制限なし、`readings` のときは 1）。`readings` は、`language_model` があるとき、各語に、そのフィールドで同じ読みの語も候補に出します。読みに対して違う漢字で打った日本語の語のためで、フィールドが読みを記録している必要があります（既定は無効。Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)）。ほかのキーは [`suggest`](#suggest) ツールの設定と同じですが、`num_sug` の既定は 1 です。`track_total_hits` と同じく、文字列ではなく JSON の値（オブジェクト）で渡し、`{}` は既定の設定で修正します。[グループ化の例](#グループ化の例)の chunk に対して `{"query": "body:ownrship body:ruls", "spell_correction": {}}` を実行すると、次のようになります。

```json
{"results":[],"spell_correction":{"collations":[{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rules"}],"query":"body:ownership body:rules"}],"replaced":false,"suggestions":[{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":23,"field":"body","start_offset":19,"suggestions":[{"freq":1,"score":0.75,"word":"rules"}],"token":"ruls"}]}}
```

`suggestions` は、調べた語ごとに、クエリの中の順に 1 つの要素を持ちます。要素は `field` とクエリの中のバイトの位置を持ち、形は `suggest` ツールのトークンと同じです。`collations` は、文書を見つけた collation をよい順に持ち、無ければ `[]` です。それぞれ `query`、`track_total_hits` で総数を求めたときの `total_hits`、語ごとの `corrections` を持ちます。`replaced` は、検索結果が最初の collation のものかを表し、`{"replace_below": 1}` では collation のものになります。

`{"num_sug": 2, "max_collation_tries": 4, "max_collations": 3}` では、語の候補の組み合わせをよい順に試し、文書を見つけたものをそれぞれ返します（Issue #1991）。

```json
{"results":[],"spell_correction":{"collations":[{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rules"}],"query":"body:ownership body:rules"},{"corrections":[{"end_offset":13,"start_offset":5,"token":"ownrship","word":"ownership"},{"end_offset":23,"start_offset":19,"token":"ruls","word":"rust"}],"query":"body:ownership body:rust"}],"replaced":false,"suggestions":[{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":23,"field":"body","start_offset":19,"suggestions":[{"freq":1,"score":0.75,"word":"rules"},{"freq":3,"score":0.5,"word":"rust"}],"token":"ruls"}]}}
```

HTTP ゲートウェイの[句の修正候補の例](../laurus-server/http_gateway.md#句の修正候補)の索引では、「bxll」は、3 つの文書にある「bell」を、1 つの文書にある「ball」より先に受けます。この索引で `{"query": "bxll game", "spell_correction": {"num_sug": 2, "max_collations": 2, "max_collation_tries": 2, "language_model": {"field": "title_shingles"}}}` を実行すると、`title_shingles` が持つ「ball game」が先に、「bell game」がその後に返ります（Issue #2004）。

```json
{"results":[{"fields":{"title":"ball game"},"id":"3","score":1.2992830276489258}],"spell_correction":{"collations":[{"corrections":[{"end_offset":4,"start_offset":0,"token":"bxll","word":"ball"}],"query":"ball game"},{"corrections":[{"end_offset":4,"start_offset":0,"token":"bxll","word":"bell"}],"query":"bell game"}],"replaced":false,"suggestions":[{"end_offset":4,"field":"title","start_offset":0,"suggestions":[{"freq":3,"score":0.75,"word":"bell"},{"freq":1,"score":0.75,"word":"ball"}],"token":"bxll"},{"end_offset":9,"field":"title","start_offset":5,"suggestions":[],"token":"game"}]}}
```

オブジェクトでない値（文字列の `"{}"` など）はツールのエラーになります。

```text
spell_correction must be an object
```

### 並べ替えの例

`sort_by` は、lexical のクエリの結果を、スコアの代わりに指定した順に並べます（Issue #2143）。キーは HTTP ゲートウェイの [`lexical_params.sort_by`](../laurus-server/http_gateway.md#フィールドの値で並べる検索) と同じです。`track_total_hits` と同じく、文字列ではなく JSON の値（オブジェクト）で渡します。`_id` か保存されたフィールドの値で並べられます。新しいものから並べるには次のようにします。

```json
{"field": "opened", "order": "desc"}
```

フィールドの値のないドキュメントは、どちらの順でも最後になります。

`center`（基準点）を付けると、`Geo`・`Geo3d` フィールドの点と基準点との距離で並べます。近い順で、`order` が `desc` なら遠い順です。`center` は、`Geo` フィールドには `lat` と `lon`（度）、`Geo3d` フィールドには `x`・`y`・`z`（メートル）で書きます。

```json
{"field": "location", "center": {"lat": 35.6812, "lon": 139.7671}}
```

各結果に `"distance"`（メートル）が付きます。複数の点を持つドキュメントは、最も近い点で測ります。点のないドキュメントは、どちらの順でも最後になり、`"distance"` を持ちません。4 つのカフェに対して `category:cafe` を実行すると、次のようになります。

```json
{"results":[{"distance":209.49688969506573,"fields":{"category":"cafe","location":{"lat":35.682,"lon":139.765},"opened":2015},"id":"marunouchi","score":0.009999999776482582},{"distance":1073.2472049841074,"fields":{"category":"cafe","location":{"lat":35.6717,"lon":139.765},"opened":2023},"id":"ginza","score":0.009999999776482582},{"distance":3774.7006110803723,"fields":{"category":"cafe","location":{"lat":35.7141,"lon":139.7774},"opened":2019},"id":"ueno","score":0.009999999776482582},{"fields":{"category":"cafe","opened":2021},"id":"online","score":0.009999999776482582}]}
```

`distance` は、同じ `field` と `center` を取り、並べ替えずに距離を返します。ベクトルやハイブリッドのクエリでも使えます。両方を指定すると、結果は `distance` で求めた距離を持ちます。ベクトルやハイブリッドのクエリの結果はスコア順に並ぶので、`sort_by` を指定するとツールのエラーになります。無いフィールド、保存しないフィールド、ベクトルのフィールドと、`center` のない `Geo`・`Geo3d` フィールドも同じです。

```text
Search failed: code: 'Client specified an invalid argument', message: "Invalid argument: sort_by: field 'location' holds points, which have no order of their own; give a center to sort by their distance from it"
```

規則と、`geo_nearest` を使うほうがよい場合は、[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)を参照してください。

### 結果

`distance` か、`center` のある `sort_by` を指定すると、点を持つドキュメントの結果に `"distance"` が付きます。`highlight` を要求し、少なくとも1つのフィールドが実際にハイライトされた場合、各結果に `"highlights"` オブジェクトが追加されます。`track_total_hits` で総数を求めた場合は、オブジェクトに `"total_hits"` が追加され、`spell_correction` でスペル修正を求めた場合は `"spell_correction"` が追加されます。部分の結果を求めた検索が server の時間の上限で切れた場合は、`"partial": true` と `"partial_reason"` が追加されます。

```json
{
  "results": [
    {
      "id": "doc-1",
      "score": 3.14,
      "fields": { "title": "Hello World", "body": "..." },
      "highlights": { "body": ["<em>Hello</em> World"] }
    },
    {
      "id": "doc-2",
      "score": 1.57,
      "fields": { "title": "Hello Again", "body": "..." }
    }
  ]
}
```

---

## search_batch

独立した複数の検索を 1 回のラウンドトリップで実行します。すべてのクエリは
サーバー上で並列に実行され、`limit`・`offset`・`highlight`・`group_by`・
`track_total_hits`・`spell_correction`・`sort_by`・`distance`・`allow_partial_results` はすべてのクエリに共通で適用されます。エージェントが 1 ターンで複数の
サブクエリを発行する場合に有用です。

### パラメータ

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `queries` | 文字列の配列 | はい | laurus 統一クエリ DSL のクエリ文字列（`search` と同じ構文） |
| `limit` | 整数 | いいえ | クエリごとの最大結果数（デフォルト: 10）。`offset + limit` はサーバの `max_result_window`（既定 10,000）以下にする |
| `offset` | 整数 | いいえ | クエリごとのページネーションオフセット（デフォルト: 0） |
| `highlight` | 文字列 | いいえ | フィールドごとのハイライト済みフラグメント（JSON）。`search` の `highlight` と同じ形式と[値の型](#値の型)で、バッチ内のすべてのクエリに同一に適用される |
| `group_by` | 文字列 | いいえ | 各クエリの結果のフィールド値によるグループ化（JSON）。`search` の `group_by` と同じ形式で、バッチ内のすべてのクエリに同一に適用される |
| `track_total_hits` | 整数または真偽値 | いいえ | 各クエリの一致する文書を数える。`search` の `track_total_hits` と同じ値で、バッチ内のすべてのクエリに同一に適用される |
| `spell_correction` | オブジェクト | いいえ | 各クエリのスペルを修正する。`search` の `spell_correction` と同じオブジェクトで、バッチ内のすべてのクエリに同一に適用され、`batch` の各要素がそれぞれの `"spell_correction"` を持つ |
| `sort_by` | オブジェクト | いいえ | 各クエリの結果を並べ替える。`search` の `sort_by` と同じオブジェクトで、バッチ内のすべてのクエリに同一に適用されるので、ベクトルやハイブリッドのクエリが 1 つでもあるとバッチ全体が失敗する |
| `distance` | オブジェクト | いいえ | 各クエリの結果の、ある点からの距離を返す。`search` の `distance` と同じオブジェクトで、バッチ内のすべてのクエリに同一に適用される |
| `allow_partial_results` | 真偽値 | いいえ | 各クエリが部分の結果を返す。`search` の `allow_partial_results` と同じ値で、バッチ内のすべてのクエリに同一に適用され、`batch` の各要素がそれぞれの `"partial"` の印を持つ |

### 結果

`batch` 配列は入力順を保持します。`batch[i]` は `queries[i]` の結果セットです。`track_total_hits` を指定すると、各要素がそれぞれの `"total_hits"` を持ちます。[グループ化の例](#グループ化の例)の chunk に対して、`["body:rust", "body:garbage"]` を `"limit": 1`・`"track_total_hits": true` で実行すると、次のようになります。

```json
{"batch":[{"results":[{"fields":{"body":"Rust ownership rules for Rust programs"},"id":"manual","score":0.012571428902447224}],"total_hits":{"relation":"eq","value":3}},{"results":[{"fields":{"body":"Why Rust has no garbage collector"},"id":"faq","score":0.9227996468544006}],"total_hits":{"relation":"eq","value":1}}]}
```

指定しないときは次のとおりです。

```json
{
  "batch": [
    {
      "results": [
        { "id": "doc-1", "score": 3.14, "fields": { "title": "Hello World" } }
      ]
    },
    {
      "results": [
        { "id": "doc-2", "score": 2.71, "fields": { "title": "Vector Search" } }
      ]
    }
  ]
}
```

サーバーが拒否するクエリがあると、バッチ全体が失敗します。ツールのエラーは、サーバーの [`SearchBatch`](../laurus-server/grpc_api.md#searchbatch) と同じく、そのクエリを `queries` の中の位置で示します（Issue #1553）。`["body:rust", "nosuch:rust"]` のとき:

```text
Batch search failed: code: 'Client specified an invalid argument', message: "queries[1]: Invalid argument: query references unknown field(s) [\"nosuch\"]; declare them in the schema or check for typos"
```

---

## suggest

文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します。Elasticsearch の term suggester と同じ働きです（Issue #1945）。文字列をフィールドのアナライザーで解析し、各トークンに commit 済みの索引から候補を出します。[文字列の修正候補](../laurus/spelling_correction.md#文字列の修正候補)を参照してください。検索する前にクエリの語を直すときや、検索で見つかる文書が少ないときに「もしかして」を示すときに使えます。

### パラメータ

パラメータは HTTP ゲートウェイの [`POST /v1/suggest`](../laurus-server/http_gateway.md#スペル修正の候補) の本文のキーと同じで、同じパーサーで読みます。値は JSON の文字列ではなく、そのままの値です。省いたものは既定値になります。[要求](../laurus/spelling_correction.md#要求)を参照してください。ほかのツールと同じく、引数はまずツールのパラメータとして読むので、ツールが受けない引数は、`null` でも（ゲートウェイは無視します）ツールエラーになり、型の違う値も同じです。

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | 文字列 | はい | `text` を解析するアナライザーを持ち、そのタームを候補にする、索引済みの Text フィールド。`_id` は不可 |
| `text` | 文字列 | はい | 修正する文字列 |
| `num_sug` | 整数 | いいえ | 1 トークンあたりの候補の最大数。1 以上（デフォルト: 5） |
| `suggest_mode` | 文字列 | いいえ | どのトークンに候補を出すか。`when_not_in_index`（デフォルト。どの文書にも無いトークンだけ）、`more_popular`（トークンより多くの文書にある語だけ）、`always` のいずれか |
| `max_edits` | 整数 | いいえ | 候補とトークンの編集距離の上限。1 か 2（デフォルト: 2） |
| `min_prefix` | 整数 | いいえ | 候補がトークンと共有する先頭のコードポイントの数（デフォルト: 1） |
| `max_inspections` | 整数 | いいえ | 求める候補 1 つあたりに残す候補の数。1 以上（デフォルト: 5） |
| `accuracy` | 数値 | いいえ | 候補のスコアの下限。スコアは `string_distance` による（既定では `1 - 編集距離 / 長さ`）（デフォルト: 0.5） |
| `threshold_frequency` | 数値 | いいえ | 候補が含まれていなければならない文書の数。1 以上なら、その数を超える文書の数（整数）。1 未満なら、文書の数に対する割合（デフォルト: 0） |
| `min_query_length` | 整数 | いいえ | 候補を出すトークンの最短の長さ（コードポイント。デフォルト: 4） |
| `max_query_length` | 整数 | いいえ | 候補を出すトークンの最長の長さ（コードポイント。デフォルトは上限なし）。`min_query_length` 以上 |
| `max_query_frequency` | 数値 | いいえ | 候補を出すトークンを含んでよい文書の数の上限。1 以上なら文書の数（整数）、1 未満なら文書の数に対する割合（デフォルト: 0.01） |
| `comparator` | 文字列 | いいえ | 候補の順序。`noisy_channel`（デフォルト。文書頻度と編集距離による noisy channel のスコアの順）、`score`（スコア、次に文書頻度の順。Lucene の既定）か `frequency`（文書頻度、次にスコアの順） |
| `string_distance` | 文字列 | いいえ | 候補に点を付ける文字列の距離（Issue #1994）。`internal`（デフォルト。`1 - 編集距離 / 長さ`。長さは短いほうのコードポイントの数）、`damerau_levenshtein`（同じ値）、`levenshtein`（`1 - 編集距離 / 長さ`。長さは長いほうの UTF-16 の code unit の数で、入れ替えは 2 回の編集）、`jaro_winkler` か `ngram`。Elasticsearch の `string_distance` と同じ（[文字列の距離](../laurus/spelling_correction.md#文字列の距離)） |

### 結果

HTTP ゲートウェイが返すのと同じ JSON です。トークンごとに 1 つの要素があり、フィールド、文字列の中のバイトの位置、良い順の候補を持ちます。[グループ化の例](#グループ化の例)の chunk に対して `{"field": "body", "text": "Rust ownrship ruls"}` を渡すと、次のようになります。

```json
{"tokens":[{"end_offset":4,"field":"body","start_offset":0,"suggestions":[],"token":"rust"},{"end_offset":13,"field":"body","start_offset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"end_offset":18,"field":"body","start_offset":14,"suggestions":[{"freq":1,"score":0.75,"word":"rules"},{"freq":3,"score":0.5,"word":"rust"}],"token":"ruls"}]}
```

"rust" は索引にあるので、既定のモードでは候補が出ません。パーサーが知らないモード・順序・文字列の距離の名前は、サーバーに問い合わせる前に、パラメータの名前を示したツールエラーになります。

```text
suggest_mode: unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
```

索引済みの Text フィールドでないフィールドと、エンジンが拒否する値は、サーバーのエラーになります。

```text
Suggest failed: code: 'Client specified an invalid argument', message: "Invalid argument: suggest: field '_id' holds the document ids; suggestions come from the words of a Text field"
```

---

## suggest_phrase

文字列全体の修正候補を、shingle で解析した索引済みの Text フィールドから提案します。Elasticsearch の phrase suggester と同じ働きです（Issue #2004）。単語ごとの候補はフィールドのタームから取り、候補の組み合わせのそれぞれに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、2 つの候補のうち、次の単語に合うほうが選ばれます。[句の修正候補](../laurus/spelling_correction.md#句の修正候補)を参照してください。単語を 1 つずつ調べる `suggest` ツールでは正しい単語と見分けられない、実在する単語の誤り（「nobel prize」のつもりの「noble prize」）を直すときに使えます。

### パラメータ

パラメータは HTTP ゲートウェイの [`POST /v1/suggest_phrase`](../laurus-server/http_gateway.md#句の修正候補) の本文のキーと同じで、同じパーサーで読みます。値は JSON の文字列ではなく、そのままの値で、`smoothing` はオブジェクトです。省いたものは既定値になります。[句の要求](../laurus/spelling_correction.md#句の要求)を参照してください。ほかのツールと同じく、引数はまずツールのパラメータとして読むので、ツールが受けない引数は、`null` でも（ゲートウェイは無視します）ツールエラーになり、型の違う値も同じです。

| 名前 | 型 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | 文字列 | はい | 候補と n-gram の頻度を取る、索引済みの Text フィールド。unigram も出す shingle フィルターで解析する。`text` はこのフィールドのアナライザーで解析する |
| `text` | 文字列 | はい | 修正する文字列 |
| `size` | 整数 | いいえ | 返す修正候補の最大数。1〜100（デフォルト: 5） |
| `gram_size` | 整数 | いいえ | 点を付ける n-gram の最大の長さ。1 以上（デフォルト: フィールドの shingle フィルターの `max_shingle_size`。無ければ 1） |
| `real_word_error_likelihood` | 数値 | いいえ | 元の単語を残したときの channel の点。0 より大きい（デフォルト: 0.95） |
| `confidence` | 数値 | いいえ | 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。0 以上。`0` なら点にかかわらず良いものを返す（デフォルト: 1.0） |
| `max_errors` | 数値 | いいえ | 修正候補が変える単語の最大数。0 より大きい。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1（デフォルト: 0.5） |
| `separator` | 文字列 | いいえ | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる（デフォルト: 空白 1 つ） |
| `token_limit` | 整数 | いいえ | 単語がこの数以上の文字列には修正候補を返さない。1〜1000（デフォルト: 10） |
| `smoothing` | オブジェクト | いいえ | フィールドにまれにしか無い、または無い n-gram に確率を与える方法。`{"stupid_backoff": {"discount": 0.4}}`（デフォルト）、`{"laplace": {"alpha": 0.5}}`、`{"linear_interpolation": {"trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1}}` のどれか 1 つ。lambda の和は 1 |
| `pre_tag`, `post_tag` | 文字列 | いいえ | 修正候補の `highlighted` で、変えた単語の連なりごとに前後に置くタグ。両方を指定するか、どちらも指定しない（デフォルトでは `highlighted` は無い） |
| `num_sug` | 整数 | いいえ | 単語ごとの候補の最大数。1 以上（デフォルト: 5） |
| `suggest_mode` | 文字列 | いいえ | 単語が候補を受けるとき。`when_not_in_index`（デフォルト）、`more_popular`、`always` のいずれかで、`suggest` ツールと同じ。`when_not_in_index` では、フィールドにある単語は候補を受けないので、実在する単語の誤りを直すには `always` が要る |
| `comparator` | 文字列 | いいえ | 有望な候補を残す前の、単語の候補の並べ方。`score`（デフォルト。Elasticsearch の phrase suggester と同じ）、`noisy_channel`、`frequency` のいずれか |
| `max_edits`、`min_prefix`、`max_inspections`、`accuracy`、`threshold_frequency`、`min_query_length`、`max_query_length`、`max_query_frequency`、`string_distance` | | いいえ | 候補を出すチェッカーの設定。型とデフォルトは [`suggest`](#suggest) ツールと同じ |
| `readings` | boolean | いいえ | 各単語に、フィールドで同じ読みの語も候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)）（既定: false） |

### 結果

HTTP ゲートウェイが返すのと同じ JSON です。良い順の修正候補を持ち、それぞれ `text`（解析した単語を空白でつないだもの）、`score`、`pre_tag` と `post_tag` を指定したときの `highlighted` を持ちます。HTTP ゲートウェイの[句の修正候補の例](../laurus-server/http_gateway.md#句の修正候補)の索引に対して `{"field": "title_shingles", "text": "noble prize", "suggest_mode": "always", "pre_tag": "<em>", "post_tag": "</em>"}` を渡すと、次のようになります。

```json
{"suggestions":[{"highlighted":"<em>nobel</em> prize","score":0.2738218307495117,"text":"nobel prize"}]}
```

不正な `smoothing` と、パーサーが知らないモード・順序・文字列の距離の名前は、サーバーに問い合わせる前に、パラメータの名前を示したツールエラーになります。

```text
smoothing must have exactly one of "stupid_backoff", "laplace" and "linear_interpolation"
```

索引済みの Text フィールドでないフィールド、`post_tag` の無い `pre_tag`、エンジンが拒否する値は、サーバーのエラーになります。

```text
Phrase suggest failed: code: 'Client specified an invalid argument', message: "Invalid argument: suggest_phrase: field '_id' holds the document ids; suggestions come from the words of a Text field"
```

---

## 典型的なワークフロー

```text
1. connect          → 実行中の laurus-server に接続
2. create_index     → スキーマを定義（インデックスが存在しない場合）
3. add_field        → フィールドを追加（必要に応じて）
   delete_field     → フィールドを削除（必要に応じて）
4. put_document     → ドキュメントを上書き（必要に応じて繰り返し）
   add_document     → ドキュメントチャンクを追記（必要に応じて）
5. commit           → 変更をディスクに永続化
6. search           → インデックスを検索
7. get_documents    → ID でドキュメントを取得
8. delete_documents → ドキュメントを削除
9. commit           → 変更を永続化
```

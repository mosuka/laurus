# コマンドリファレンス

## グローバルオプション

すべてのコマンドで以下のオプションが使用できます:

| オプション | 環境変数 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `--index-dir <PATH>` | `LAURUS_INDEX_DIR` | `./laurus_index` | インデックスデータディレクトリのパス |
| `--format <FORMAT>` | — | `table` | 出力形式: `table` または `json` |

```bash
# 例: カスタムデータディレクトリで JSON 出力を使用
laurus --index-dir /var/data/my_index --format json search "title:rust"
```

---

## `create` — リソースの作成

### `create index`

新しいインデックスを作成します。`--schema` が指定された場合はその TOML ファイルを使用し、省略された場合は対話型スキーマウィザードが起動します。

```bash
laurus create index [--schema <FILE>] [--train-pq-codebook <JSONL>]
```

**引数:**

| フラグ | 必須 | 説明 |
| :--- | :--- | :--- |
| `--schema <FILE>` | いいえ | インデックススキーマを定義する TOML ファイルのパス。省略時はインデックスディレクトリに既存の `schema.toml` があればそれを使用し、なければ対話型ウィザードが起動します。 |
| `--train-pq-codebook <JSONL>` | いいえ | インデックス作成の一部として共有 PQ codebook を学習します（Issue #920）。`ProductQuantization`（または `pq-fastscan` feature 有効時は `ProductQuantizationFastScan`）+ `pq_codebook_path` を設定したすべての HNSW フィールドを、作成直後にこの JSONL ファイル（`put docs` / `add docs` と同じ形式、フィールド値は素の数値配列）から学習します。最初の commit がすぐに codebook でエンコードできるため、create → `train pq-codebook` → ingest の順序を手動で守る必要がなくなります。ファイル不在または対象フィールドなしの場合は、何も作成する前にエラーになります。 |

**スキーマファイルの形式:**

スキーマファイルは Laurus ライブラリの `Schema` 型と同じ構造に従います。詳細は[スキーマフォーマットリファレンス](schema_format.md)を参照してください。例:

```toml
default_fields = ["title", "body"]

[fields.title.Text]
stored = true
indexed = true

[fields.body.Text]
stored = true
indexed = true

[fields.category.Text]
stored = true
indexed = true
```

**例:**

```bash
# スキーマファイルから作成
laurus --index-dir ./my_index create index --schema schema.toml
# Index created at ./my_index.

# 対話型ウィザード（--schema フラグなし）
laurus --index-dir ./my_index create index
# === Laurus Schema Generator ===
# Field name: title
# ...
# Index created at ./my_index.

# 作成と共有 PQ codebook の学習を1ステップで（Issue #920）
laurus --index-dir ./my_index create index --schema schema.toml \
    --train-pq-codebook train.jsonl
# Index created at ./my_index.
# Training PQ codebook for field 'embedding' on 300 vectors...
# Trained codebook 'embedding.pqcb' (m = 4, k = 256, sub_dim = 8, dimension = 32) from 300 vectors.
```

> **注意:** `schema.toml` と `store/` の両方が存在する場合はエラーが返されます。再作成するにはインデックスディレクトリを削除してください。`schema.toml` のみ存在する場合（作成が中断された場合など）は、`--schema` なしで `create index` を実行すると既存スキーマからストレージが復旧されます。`create index` は `store/` を作成する前に `schema.toml` を永続化するので、作成が中断されても残るのは多くて `schema.toml` だけで、`store/` だけが残ることはありません（[インデックスディレクトリの耐久性](../laurus/persistence.md#インデックスディレクトリの耐久性)を参照）。`store/` のみ存在する場合（`schema.toml` を手で削除した場合など）は、`store/` に以前のインデックスのドキュメントが残っている可能性があるため、エラーが返され、何も書き込まず何も削除しません。そのインデックスを開くには `schema.toml` を戻し、新しいインデックスを作るには `store/` を削除してください（Issue #1560）。このチェックより前の `create index` は、そのような `store/` を新しいインデックスのストレージとして開き、そのドキュメントを返していました。
>
> 同じ時に、ほかのプロセス（ほかの `create index`、サーバー、バインディング）が同じディレクトリでインデックスを作成または open している場合、`create index` は何も書かずにすぐ「an index already exists at ..., or another call ... is creating or opening one there」で失敗し、ほかのコマンドは「the index at ... is being created or opened by another call」で失敗します。そのため、まだ動いている作成が書いた `schema.toml` を、中断された作成の残りとみなすことはありません（[同時の作成と open](../laurus/persistence.md#同時の作成と-open) を参照、Issue #1665）。

### `create schema`

対話式ウィザードを通じてスキーマ TOML ファイルを生成します。

```bash
laurus create schema [--output <FILE>]
```

**引数:**

| フラグ | 必須 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `--output <FILE>` | いいえ | `schema.toml` | 生成されるスキーマの出力ファイルパス |

ウィザードは以下の手順で進みます:

1. **フィールド定義** — フィールド名を入力し、型を選択し、型固有のオプションを設定
2. **繰り返し** — 必要な数だけフィールドを追加
3. **デフォルトフィールド** — デフォルトの検索対象とする Lexical フィールドを選択
4. **プレビュー** — 保存前に生成された TOML を確認
5. **保存** — スキーマファイルを書き出し

**サポートされるフィールド型:**

| 型 | カテゴリ | オプション |
| :--- | :--- | :--- |
| `Text` | Lexical | `indexed`, `stored`, `term_vectors`, `highlight_offsets`（indexed かつ stored のフィールドで問う）、`japanese` アナライザの読みの欄（`reading`）、`readings`（`japanese` アナライザに読みの欄がある indexed のフィールドで問う） |
| `Integer` | Lexical | `indexed`, `stored` |
| `Float` | Lexical | `indexed`, `stored` |
| `Boolean` | Lexical | `indexed`, `stored` |
| `DateTime` | Lexical | `indexed`, `stored` |
| `Geo` | Lexical | `indexed`, `stored` |
| `Geo3d` | Lexical | `indexed`, `stored` |
| `Bytes` | Lexical | `stored` |
| `Hnsw` | Vector | `dimension`, `distance`, `m`, `ef_construction` |
| `Flat` | Vector | `dimension`, `distance` |
| `Ivf` | Vector | `dimension`, `distance`, `n_clusters`, `n_probe` |

**例:**

```bash
# schema.toml を対話的に生成
laurus create schema

# 出力パスを指定
laurus create schema --output my_schema.toml

# 生成されたスキーマからインデックスを作成
laurus create index --schema schema.toml
```

---

## `get` — リソースの取得

### `get stats`

インデックスの統計情報を表示します。

```bash
laurus get stats
```

**テーブル出力の例:**

```text
Document count: 42

Vector fields:
╭──────────┬─────────┬───────────╮
│ Field    │ Vectors │ Dimension │
├──────────┼─────────┼───────────┤
│ text_vec │ 42      │ 384       │
╰──────────┴─────────┴───────────╯
```

**JSON 出力の例:**

```bash
laurus --format json get stats
```

```json
{
  "document_count": 42,
  "fields": {
    "text_vec": {
      "vector_count": 42,
      "dimension": 384
    }
  }
}
```

### `get schema`

現在のインデックスのスキーマを JSON 形式で表示します。

```bash
laurus get schema
```

**例:**

```bash
laurus get schema
# {
#   "fields": { ... },
#   "default_fields": ["title", "body"],
#   ...
# }
```

### `get docs`

外部 ID で全ドキュメント（チャンクを含む）を取得します。

```bash
laurus get docs --id <ID>
```

**テーブル出力の例:**

```text
╭──────┬─────────────────────────────────────────╮
│ ID   │ Fields                                  │
├──────┼─────────────────────────────────────────┤
│ doc1 │ body: This is a test, title: Hello World │
╰──────┴─────────────────────────────────────────╯
```

**JSON 出力の例:**

```bash
laurus --format json get docs --id doc1
```

```json
[
  {
    "id": "doc1",
    "document": {
      "title": "Hello World",
      "body": "This is a test document."
    }
  }
]
```

---

## `add` — リソースの追加

### `add doc`

インデックスにドキュメントを追加します。ドキュメントは `commit` を実行するまで検索対象になりません。

```bash
laurus add doc --id <ID> --data <JSON>
```

**引数:**

| フラグ | 必須 | 説明 |
| :--- | :--- | :--- |
| `--id <ID>` | はい | 外部ドキュメント ID（文字列） |
| `--data <JSON>` | はい | JSON 文字列としてのドキュメントフィールド |

JSON は `{"fields": {...}}` 形式です: 各フィールド名にその素の値を対応付けます。型タグはありません
— 値の宣言済みスキーマ型（未宣言フィールドの場合は推論された型）が曖昧さを解決します。

```json
{
  "fields": {
    "title": "Introduction to Rust",
    "body": "Rust is a systems programming language.",
    "year": 2024
  }
}
```

**例:**

```bash
laurus add doc --id doc1 --data '{"fields":{"title":"Hello World","body":"This is a test document."}}'
# Document 'doc1' added. Run 'commit' to persist changes.
```

> **ヒント:** 複数のドキュメントが同じ外部 ID を共有できます（チャンキングパターン）。各チャンクに対して `add doc` を使用してください。

### `add docs`

JSONL ファイルからドキュメントチャンクをバルク追加します — 1 行に 1 エントリの `{"id": "...", "fields": {...}}` 形式で、外部 ID は `add doc --data` と同じ `fields` 形式に並ぶトップレベルキーです。エントリはエンジンのバッチ API（バッチごとに WAL fsync 1 回）で適用され、`add doc` と異なり**自動的にコミット**します（`--commit-every` 件ごと + 最後に 1 回）。

```bash
laurus add docs --file <JSONL> [--batch-size 1000] [--commit-every 0]
```

**引数:**

| フラグ | 必須 | 説明 |
| :--- | :--- | :--- |
| `--file <JSONL>` | はい | 取り込む JSONL ファイルのパス |
| `--batch-size <N>` | いいえ | エンジンのバッチ呼び出しあたりのドキュメント数（既定 `1000`） |
| `--commit-every <N>` | いいえ | N 件適用ごとにコミット。`0` = 最後の 1 回のみ（既定） |

繰り返した ID はチャンクとして蓄積されます。途中で失敗した場合、エラーは該当行を示し、適用済みの prefix はコミットされる（コミットも失敗したときは WAL に残り、エラーがそのことを示す）ため、残りの行から再実行してインジェストを継続できます。

### `add field`

既存のインデックスにフィールドを動的に追加します。

```bash
laurus --index-dir ./my_index add field \
    --name category \
    --field-option '{"Text": {"indexed": true, "stored": true}}'
# Field 'category' added successfully.
```

`--field-option` 引数はスキーマファイルと同じ外部タグ付き JSON 形式を受け付けます。
フィールド追加後、スキーマは自動的に永続化されます。

---

## `put` — リソースの上書き（Upsert）

### `put doc`

インデックスにドキュメントを上書き（upsert）します。同じ ID のドキュメントが既に存在する場合、全チャンクが削除されてから新しいドキュメントがインデックスされます。ドキュメントは `commit` を実行するまで検索対象になりません。

```bash
laurus put doc --id <ID> --data <JSON>
```

**引数:**

| フラグ | 必須 | 説明 |
| :--- | :--- | :--- |
| `--id <ID>` | はい | 外部ドキュメント ID（文字列） |
| `--data <JSON>` | はい | JSON 文字列としてのドキュメントフィールド |

**例:**

```bash
laurus put doc --id doc1 --data '{"fields":{"title":"Updated Title","body":"This replaces the existing document."}}'
# Document 'doc1' put (upserted). Run 'commit' to persist changes.
```

> **注意:** `add doc` とは異なり、`put doc` は指定 ID の既存チャンクをすべて置き換えます。チャンクを追記したい場合は `add doc` を、ドキュメント全体を置き換えたい場合は `put doc` を使用してください。

### `put docs`

JSONL ファイルからドキュメントをバルク Upsert します — 1 行に 1 エントリの `{"id": "...", "fields": {...}}` 形式で、エンジンのバッチ API（バッチごとに WAL fsync 1 回）で適用されます。重複した ID は順にデデュープされます（最後の出現が勝ち）。`add docs` と同じく**自動的にコミット**します。

```bash
laurus put docs --file <JSONL> [--batch-size 1000] [--commit-every 0]
```

引数は `add docs` と同じです。途中で失敗した場合、エラーは該当行を示し、適用済みの prefix は `add docs` と同じくコミットされるか、WAL に残ります。put は冪等なので、ファイル全体（または残りの suffix）の再実行は安全です。

**例:**

```bash
cat > docs.jsonl <<'JSONL'
{"id": "doc1", "fields": {"title": "Hello"}}
{"id": "doc2", "fields": {"title": "World"}}
JSONL
laurus put docs --file docs.jsonl
# 2 documents put (upserted) and committed.
```

---

## `delete` — リソースの削除

### `delete field`

スキーマからフィールドを動的に削除します。lexical フィールドのデータはすべてのセグメントから捨てられ、インデックスの大きさに比例して時間がかかります。ベクトルフィールドのファイルは、同じ名前のフィールドを追加し直すまで残ります。あとで同じ名前のフィールドを追加すると、空の状態から始まります（[フィールドの削除](../concepts/schema_and_fields.md#フィールドの削除)を参照）。

```bash
laurus delete field --name <FIELD_NAME>
```

**例:**

```bash
laurus --index-dir ./my_index delete field --name category
# Field 'category' deleted successfully.
```

### `delete docs`

外部 ID で全ドキュメント（チャンクを含む）を削除します。

```bash
laurus delete docs --id <ID>
```

**例:**

```bash
laurus delete docs --id doc1
# Documents 'doc1' deleted. Run 'commit' to persist changes.
```

---

## `update` — リソースの変更

### `update field`

既存のフィールドの型やオプションを変更します。変更を適用すると、スキーマは自動的に永続化されます。

```bash
laurus update field --name <NAME> --field-option <JSON> [--reindex] [--dry-run]
```

**引数:**

| フラグ | 必須 | 説明 |
| :--- | :--- | :--- |
| `--name <NAME>` | はい | 変更するフィールド。既に存在している必要があります |
| `--field-option <JSON>` | はい | フィールドの新しい設定。`add field` と同じ外部タグ付き形式の JSON 文字列 |
| `--reindex` | いいえ | `Reindex` か `Destructive` の変更を適用します。`MetadataOnly` の変更では無視されます |
| `--dry-run` | いいえ | 何も適用せずに、変更の分類だけを表示します |

変更は、インデックスに既にあるデータへの影響で分類されます（規則の全体は[フィールドの変更](../concepts/schema_and_fields.md#フィールドの変更)を参照してください）。

| 分類 | フィールドのデータ | 例 | 適用 |
| :--- | :--- | :--- | :--- |
| `MetadataOnly` | 変わらない | Hnsw フィールドの `default_ef_search` | 常に適用 |
| `Reindex` | インデックスにあるデータから作り直す。データを持つドキュメントが無ければ空から作り直す | Hnsw フィールドの `m`・`ef_construction`、ベクトルフィールドの Hnsw・Flat・Ivf の間でのインデックスの種類、Text フィールドの `analyzer`、ベクトルを持つドキュメントが無いベクトルフィールドの `dimension` | `--reindex` を付けたときだけ |
| `Destructive` | 捨てる | ドキュメントがベクトルを持つベクトルフィールドの `dimension`・`distance`・`embedder`、MultiVector との間でのインデックスの種類 | `--reindex` を付けたときだけ |

`Destructive` の変更を適用すると、そのフィールドはスキーマの `pending_reindex` にも載ります。`laurus get schema` で表示されるので、ドキュメントを入れ直す必要のあるフィールドを見つけられます。変更の前に書いたドキュメントがすべて削除されるか、入れ直されて commit されると、フィールドは一覧から外れます。後の `Reindex` では外れません。フィールドを一覧に載せて `schema.toml` を保存するのは、データを捨てる前です。そのため、クラッシュや保存の失敗でコマンドが中断しても、フィールドは一覧に残ります。

`--field-option` はフィールドのオプション全体を置き換えます。省略したキーは、フィールドの今の値ではなくデフォルト値になります。Hnsw・Flat・MultiVector のフィールドでは `dimension` も同じで、デフォルトは `128` です。ベクトルを持つ 384 次元のフィールドで `dimension` を省略すると `Destructive` の変更になります。

このコマンドは `--format` にかかわらず 1 行だけを出力し、スキーマは出力しません。結果は `laurus get schema` で確認してください。

**例:**

`embedding` フィールドを `{"Hnsw": {"dimension": 384}}` で作ったインデックスの場合:

```bash
# m を大きくする変更の分類を、適用せずに確かめる
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"dimension": 384, "m": 32}}' --dry-run
# Dry run: change to field 'embedding' classified as Reindex. Nothing was applied.

# Reindex の変更は --reindex なしでは拒否される
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"dimension": 384, "m": 32}}'
# Error: Invalid argument: updating field 'embedding' requires rebuilding or discarding existing data (classified as Reindex); enable `reindex` to proceed

# 適用する。フィールドのグラフは保存されているベクトルから作り直される
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"dimension": 384, "m": 32}}' --reindex
# Field 'embedding' updated successfully (classified as Reindex).

# MetadataOnly の変更には --reindex が要らない（m を 32 のまま保つため、m も指定する）
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"dimension": 384, "m": 32, "default_ef_search": 100}}'
# Field 'embedding' updated successfully (classified as MetadataOnly).

# dimension を省略すると 128 に変わる
laurus --index-dir ./my_index update field --name embedding \
    --field-option '{"Hnsw": {"m": 32}}' --dry-run
# Dry run: change to field 'embedding' classified as Destructive. Nothing was applied.
```

---

## `commit`

保留中の変更（追加と削除）をインデックスにコミットします。コミットするまで、変更は検索に反映されません。

```bash
laurus commit
```

**例:**

```bash
laurus --index-dir ./my_index commit
# Changes committed successfully.
```

---

## `train`

### `train pq-codebook`

HNSW ベクトルフィールド用の**共有 PQ codebook** を学習します
（Issue #631）。codebook を代表サンプルで一度だけ学習し、以後の
commit と merge のすべてで再利用します — segment ごとの k-means
再学習が無くなるため PQ フィールドの commit は大幅に高速化し、
小さな per-commit segment も PQ を維持します。

```bash
laurus train pq-codebook --field <FIELD> (--input <JSONL> | --from-index) \
    [--sample-size <N>] [--output <NAME>] [--update-schema]
```

| 引数 | 説明 |
| :--- | :--- |
| `--field` | 学習対象の HNSW ベクトルフィールド。`ProductQuantization` quantizer（または `pq-fastscan` feature 有効時は `ProductQuantizationFastScan` — その場合 codebook は k=16 で学習されます、Issue #920）が設定されている必要があります。 |
| `--input` | JSONL 学習ファイル — `put docs` / `add docs` と同じ `{"id": "...", "fields": {...}}` 形式。フィールド値は素の数値配列（例: `"embedding": [0.1, 0.2, ...]`）である必要があります（embedder 生成の入力は未対応）。`--input` と `--from-index` はどちらか一方のみ指定できます。 |
| `--from-index` | ファイルの代わりに、このインデックスにコミット済みのベクトルを直接サンプリングします（Issue #920）— JSONL エクスポート不要。`--input` と `--from-index` はどちらか一方のみ指定できます。注意: 既に PQ エンコード済みのフィールドではサンプルは有損の再構成ベクトルになります。想定フローはフィールドの PQ 有効化**前**にコミットしたベクトルからの学習です。 |
| `--sample-size` | 先頭 N 件のみを使用（決定的: `--input` はファイル順、`--from-index` は doc_id 昇順）。省略時は全件を使用。代表的なベクトル数千件で十分です。 |
| `--output` | ストレージ相対の codebook ファイル名。デフォルトはフィールドの `pq_codebook_path`、未設定なら `{field}.pqcb`。稼働中の codebook の横に v2 を学習する場合に使用。 |
| `--update-schema` | フィールドの `pq_codebook_path` が学習済みファイルを指すよう `schema.toml` を書き換えます。ほかのスキーマ変更と同じく、ファイルは原子的に置き換えます。 |

commit が codebook を使うのは、スキーマの `pq_codebook_path` が
そのファイルを指している場合のみです（[スキーマ形式](schema_format.md#product-quantizationhnsw-のみ)
参照）— 学習と同時に設定するには `--update-schema` を渡してください。
`pq_codebook_path` が設定済みで codebook が未学習のまま commit
すると、本コマンドを示すエラーで失敗します（per-segment 学習への
無言のフォールバックはありません）。codebook は index open 時に
読み込まれるため、ingest する `add` / `put` / `commit` の**前に**
学習してください（CLI は呼び出しごとに index を開き直すため、
以後のコマンドはすべて反映済みです）。

**例:**

```bash
cat > train.jsonl <<'JSONL'
{"id": "t1", "fields": {"embedding": [0.1, 0.2, 0.3, 0.4]}}
{"id": "t2", "fields": {"embedding": [0.5, 0.6, 0.7, 0.8]}}
JSONL
laurus train pq-codebook --field embedding --input train.jsonl --update-schema
# Training PQ codebook for field 'embedding' on 2 vectors...
# Trained codebook 'embedding.pqcb' (m = 2, k = 256, sub_dim = 2, dimension = 4) from 2 vectors.
# Updated schema.toml: embedding.pq_codebook_path = "embedding.pqcb".
```

または、インデックスにコミット済みのベクトルから直接サンプリングします
— JSONL エクスポートは不要です:

```bash
laurus train pq-codebook --field embedding --from-index --sample-size 5000 --update-schema
```

---

## `search`

[Query DSL](../concepts/query_dsl.md) を使用して検索クエリを実行します。

```bash
laurus search <QUERY> [--limit <N>] [--offset <N>] [--highlight <FIELD>]...
              [--rescore-field <FIELD> (--rescore-text <TEXT> | --rescore-vectors <JSON>) [--rescore-window <N>]]
              [--group-by <FIELD> [--group-size <N>]]
              [--track-total-hits <N|true|false>]
              [--spell-correction[=<JSON>]]
              [--sort-by <FIELD> [--sort-center <LAT,LON|X,Y,Z>] [--sort-order <asc|desc>]]
              [--distance <FIELD> --distance-center <LAT,LON|X,Y,Z>]
```

クエリ文字列は、各フィールドに設定されたアナライザー自身で解析されます。例えば `schema.toml` で日本語（Lindera）アナライザーを設定したフィールドは、インデックス時と同じ方法でクエリ時にも解析されます。スキーマに宣言されていないフィールドを参照すると、そのフィールド名を含むエラーで拒否されます（typo の検出に役立ちます）。予約済みの `_id` フィールドはスキーマに現れませんが、常に検索可能です。

**引数:**

| 引数 / フラグ | 必須 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `<QUERY>` | はい | — | Laurus Query DSL によるクエリ文字列 |
| `--limit <N>` | いいえ | `10` | 最大結果件数 |
| `--offset <N>` | いいえ | `0` | スキップする結果件数 |
| `--highlight <FIELD>` | いいえ | （なし） | ハイライトする保存済みテキストフィールド（Issue #1134）。複数フィールドを指定する場合は繰り返す。既定の `HighlightConfig` を使用 — one-shot 専用で [REPL](repl.md) では使用不可 |
| `--rescore-field <FIELD>` | いいえ | （なし） | 上位の結果を late interaction で再採点するときに、トークンベクトルを読む `MultiVector` フィールド（Issue #1351）。`--rescore-text` か `--rescore-vectors` が必要 |
| `--rescore-text <TEXT>` | いいえ | （なし） | 再採点のクエリのテキスト。フィールドのトークン単位のエンベッダー（`candle_colbert`）が埋め込む |
| `--rescore-vectors <JSON>` | いいえ | （なし） | 再採点のクエリのトークンベクトル（JSON。例: `'[[0.1, 0.2], [0.3, 0.4]]'`） |
| `--rescore-window <N>` | いいえ | `100` | 再採点する上位の件数（最大 10,000） |
| `--group-by <FIELD>` | いいえ | （なし） | 結果をこのフィールドの値でグループ化する（Issue #1297）。`_id`、または単一値で保存された `Text`・`Integer`・`Float`・`Boolean`・`DateTime` のフィールド。指定すると `--limit` と `--offset` はグループの数を数える |
| `--group-size <N>` | いいえ | `1` | 1 グループに残す結果の数。表示される結果を含む（最大 100）。`--group-by` が必要 |
| `--track-total-hits <N\|true\|false>` | いいえ | `false` | 一致する文書を数え、その数を表示する（Issue #1472）。整数 `N` は `N` 件まで正確に数え、`true` はすべての一致を数え、`false` は数えない。[REPL](repl.md) では使用不可。[総ヒット数](#総ヒット数)を参照 |
| `--spell-correction[=<JSON>]` | いいえ | （なし） | 検索で見つかった文書が少ないとき、クエリのスペルを修正する（Issue #1960）。値なしなら既定の設定、`=` に続けて HTTP ゲートウェイの `spell_correction` のオブジェクトを渡せる。[REPL](repl.md) では使用不可。[スペル修正](#スペル修正)を参照 |
| `--sort-by <FIELD>` | いいえ | （なし） | lexical のクエリの結果を、スコアの代わりにこのフィールドで並べる（Issue #2143）。`Geo`・`Geo3d` のフィールドには `--sort-center` が必要。[REPL](repl.md) では使用不可。[並べ替え](#並べ替え)を参照 |
| `--sort-center <LAT,LON\|X,Y,Z>` | いいえ | （なし） | フィールドの点とこの基準点との距離で並べ、距離を表示する。`Geo` フィールドには緯度と経度（度）、`Geo3d` フィールドには x・y・z（メートル）を渡す。`--sort-by` が必要 |
| `--sort-order <asc\|desc>` | いいえ | `asc` | `--sort-by` の順。`--sort-center` があれば、`asc` は近い順。`--sort-by` が必要 |
| `--distance <FIELD>` | いいえ | （なし） | 保存された `Geo`・`Geo3d` のフィールドの、`--distance-center` からの距離を各結果に表示する。どの種類のクエリでも使え、結果の順は変えない。`--distance-center` が必要。[REPL](repl.md) では使用不可 |
| `--distance-center <LAT,LON\|X,Y,Z>` | いいえ | （なし） | `--distance` の基準点。書き方は `--sort-center` と同じ。`--distance` が必要 |

再採点した結果のスコアは late interaction（MaxSim）のスコアです。[late interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore)を参照してください。例えば `body_colbert` に `candle_colbert` のエンベッダーがある場合:

```bash
laurus search 'body:lifetimes' --rescore-field body_colbert --rescore-text 'how do lifetimes work'
```

`--group-by _id` を指定すると、chunk に分けて追加した文書（`laurus add doc`）が、最上位の chunk を代表として 1 回ずつ表示されます。[検索結果のグループ化](../concepts/search/result_grouping.md)を参照してください。`--group-size 2` を指定すると、グループの 2 番目の chunk が字下げした行で続き、`Group` 列に各グループの値が表示されます。

```bash
laurus search "body:rust" --group-by _id --group-size 2
```

```text
╭────────────┬────────┬────────┬──────────────────────────────────────────────╮
│ ID         │ Score  │ Group  │ Fields                                       │
├────────────┼────────┼────────┼──────────────────────────────────────────────┤
│ manual     │ 0.0126 │ manual │ body: Rust ownership rules for Rust programs │
│   ↳ manual │ 0.0124 │        │ body: Borrowing in Rust                      │
│ faq        │ 0.0109 │ faq    │ body: Why Rust has no garbage collector      │
╰────────────┴────────┴────────┴──────────────────────────────────────────────╯
```

**クエリ構文の例:**

```bash
# Term クエリ
laurus search "body:rust"

# Phrase クエリ
laurus search 'body:"machine learning"'

# Boolean クエリ
laurus search "+body:programming -body:python"

# Fuzzy クエリ（タイポ許容）
laurus search "body:programing~2"

# Wildcard クエリ
laurus search "title:intro*"

# Range クエリ
laurus search "price:[10 TO 50]"

# 東京に最も近いカフェ 10 件
laurus search "+category:cafe +location:geo_nearest(35.6895, 139.6917, 10)"

# 3D 地理クエリ（球 / バウンディングボックス / k-NN）
laurus search "position:geo3d_distance(-3955182, 3350553, 3700276, 5000)"
laurus search "position:geo3d_bbox(-4000000, 3300000, 3650000, -3900000, 3400000, 3750000)"
laurus search "position:geo3d_nearest(-3955182, 3350553, 3700276, 10)"

# "body" フィールドをハイライト
laurus search "body:rust" --highlight body

# 複数フィールドをハイライト
laurus search "body:rust" --highlight title --highlight body
```

**テーブル出力の例:**

```text
╭──────┬────────┬─────────────────────────────────────────╮
│ ID   │ Score  │ Fields                                  │
├──────┼────────┼─────────────────────────────────────────┤
│ doc1 │ 0.8532 │ body: Rust is a systems..., title: Intr │
│ doc3 │ 0.4210 │ body: JavaScript powers..., title: Web  │
╰──────┴────────┴─────────────────────────────────────────╯
```

`--highlight` を指定した場合のみ `Highlights` 列が追加されます。

```text
╭──────┬────────┬─────────────────────────┬──────────────────────────────╮
│ ID   │ Score  │ Fields                  │ Highlights                   │
├──────┼────────┼─────────────────────────┼──────────────────────────────┤
│ doc1 │ 0.8532 │ body: Rust is a syst... │ body: <mark>Rust</mark> is a │
╰──────┴────────┴─────────────────────────┴──────────────────────────────╯
```

**JSON 出力の例:**

JSON の出力は、[HTTP ゲートウェイ](../laurus-server/http_gateway.md#検索)や [MCP サーバー](../laurus-mcp/tools.md#search)の検索の応答と同じく、`"results"` に結果を持つオブジェクトです。Issue #1472 より前は、結果の配列をそのまま出していました。

```bash
laurus --format json search "body:rust" --limit 5
```

```json
{
  "results": [
    {
      "id": "doc1",
      "score": 0.8532,
      "fields": {
        "title": "Introduction to Rust",
        "body": "Rust is a systems programming language."
      }
    }
  ]
}
```

`--highlight body` を指定すると、マッチした結果には `"highlights"` キーが追加されます（少なくとも1つのフィールドが実際にハイライトされた場合のみ）。

```json
{
  "results": [
    {
      "id": "doc1",
      "score": 0.8532,
      "fields": {
        "title": "Introduction to Rust",
        "body": "Rust is a systems programming language."
      },
      "highlights": {
        "body": ["<mark>Rust</mark> is a systems programming language."]
      }
    }
  ]
}
```

完全な意味論（フィールド選択、フィールドごとのアナライザー、`filter_query` がハイライトされない理由など）は[ハイライト](../laurus/highlighting.md)を参照してください。

`--group-by` を指定すると、値を持つ結果には `"group_key"` が、グループにほかの結果がある結果には `"inner_hits"`（各要素は同じ形）が追加されます。

```bash
laurus --format json search "body:rust" --group-by _id --group-size 2
```

```json
{
  "results": [
    {
      "fields": {
        "body": "Rust ownership rules for Rust programs"
      },
      "group_key": "manual",
      "id": "manual",
      "inner_hits": [
        {
          "fields": {
            "body": "Borrowing in Rust"
          },
          "group_key": "manual",
          "id": "manual",
          "score": 0.012359549291431904
        }
      ],
      "score": 0.012571428902447224
    },
    {
      "fields": {
        "body": "Why Rust has no garbage collector"
      },
      "group_key": "faq",
      "id": "faq",
      "score": 0.010891089215874672
    }
  ]
}
```

### 総ヒット数

`--track-total-hits` を指定すると、ページの外まで一致する文書を数えます（Issue #1472）。値は HTTP ゲートウェイの [`track_total_hits`](../laurus-server/http_gateway.md#総ヒット数付き検索) と同じです。上のグループ化の例の 4 つの chunk（そのうち 3 つが "rust" を含む）に対して実行すると、表の後に総数が出ます。

```bash
laurus search "body:rust" --limit 1 --track-total-hits true
```

```text
╭────────┬────────┬──────────────────────────────────────────────╮
│ ID     │ Score  │ Fields                                       │
├────────┼────────┼──────────────────────────────────────────────┤
│ manual │ 0.0126 │ body: Rust ownership rules for Rust programs │
╰────────┴────────┴──────────────────────────────────────────────╯
Total hits: 3
```

`--track-total-hits 2` では、数えるのが上限で止まり、最後の行は `Total hits: at least 2` になります。JSON では、オブジェクトに `"total_hits"` が付き、その `"relation"` は、正確な件数なら `"eq"`、下限なら `"gte"` です。

```bash
laurus --format json search "body:rust" --limit 1 --track-total-hits 2
```

```json
{
  "results": [
    {
      "fields": {
        "body": "Rust ownership rules for Rust programs"
      },
      "id": "manual",
      "score": 0.012571428902447224
    }
  ],
  "total_hits": {
    "relation": "gte",
    "value": 2
  }
}
```

フラグを指定しないときと `false` のときは数えず、総数も出ません。数えることにはコストがあるので、必要な数までにとどめてください。ベクトル検索・ハイブリッド検索・グループ化した検索で何を数えるかは、[総ヒット数](../laurus/engine.md#総ヒット数)を参照してください。整数・`true`・`false` 以外の値は拒否されます。

```text
error: invalid value 'yes' for '--track-total-hits <N|true|false>': expected an integer from 0 to 18446744073709551615, true or false
```

### 並べ替え

`--sort-by` は、lexical のクエリの結果を、スコアの代わりに、`_id` か保存されたフィールドの値で並べます（Issue #2143）。順は `--sort-order` で指定します。

```bash
laurus search category:cafe --sort-by opened --sort-order desc
```

```text
╭────────────┬────────┬─────────────────────────────────────────────────────────────╮
│ ID         │ Score  │ Fields                                                      │
├────────────┼────────┼─────────────────────────────────────────────────────────────┤
│ ginza      │ 0.0100 │ category: cafe, location: (35.6717, 139.765), opened: 2023  │
│ online     │ 0.0100 │ category: cafe, opened: 2021                                │
│ ueno       │ 0.0100 │ category: cafe, location: (35.7141, 139.7774), opened: 2019 │
│ marunouchi │ 0.0100 │ category: cafe, location: (35.682, 139.765), opened: 2015   │
╰────────────┴────────┴─────────────────────────────────────────────────────────────╯
```

フィールドの値のないドキュメントは、どちらの順でも最後になります。

`--sort-center`（基準点）を付けると、`Geo`・`Geo3d` フィールドの点と基準点との距離で、近い順に並べ、`Distance` 列に距離を表示します。複数の点を持つドキュメントは、最も近い点で測ります。点のないドキュメントは、どちらの順でも最後になります。

```bash
laurus search category:cafe --sort-by location --sort-center 35.6812,139.7671
```

```text
╭────────────┬────────┬──────────┬─────────────────────────────────────────────────────────────╮
│ ID         │ Score  │ Distance │ Fields                                                      │
├────────────┼────────┼──────────┼─────────────────────────────────────────────────────────────┤
│ marunouchi │ 0.0100 │ 209.5 m  │ category: cafe, location: (35.682, 139.765), opened: 2015   │
│ ginza      │ 0.0100 │ 1073.2 m │ category: cafe, location: (35.6717, 139.765), opened: 2023  │
│ ueno       │ 0.0100 │ 3774.7 m │ category: cafe, location: (35.7141, 139.7774), opened: 2019 │
│ online     │ 0.0100 │ -        │ category: cafe, opened: 2021                                │
╰────────────┴────────┴──────────┴─────────────────────────────────────────────────────────────╯
```

JSON では、点を持つ結果に `"distance"`（メートル）が付きます。

```bash
laurus --format json search category:cafe --limit 1 --sort-by location --sort-center 35.6812,139.7671
```

```json
{
  "results": [
    {
      "distance": 209.49688969506573,
      "fields": {
        "category": "cafe",
        "location": {
          "lat": 35.682,
          "lon": 139.765
        },
        "opened": 2015
      },
      "id": "marunouchi",
      "score": 0.009999999776482582
    }
  ]
}
```

`--distance` と `--distance-center` は、並べ替えずに距離を表示します。ベクトルやハイブリッドのクエリでも使えます。

```bash
laurus search category:cafe --distance location --distance-center 35.6812,139.7671
```

ベクトルやハイブリッドのクエリの結果はスコア順に並ぶので、`--sort-by` はエラーになります。無いフィールド、保存しないフィールド、ベクトルのフィールドと、`--sort-center` のない `Geo`・`Geo3d` のフィールドも同じです。

```text
Error: Failed to execute search

Caused by:
    Invalid argument: sort_by: field 'location' holds points, which have no order of their own; give a center to sort by their distance from it
```

規則と、`geo_nearest` を使うほうがよい場合は、[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)を参照してください。

### スペル修正

`--spell-correction` を指定すると、検索で見つかった文書が少ないとき、クエリのスペルを修正します（Issue #1960）。HTTP ゲートウェイの [`spell_correction`](../laurus-server/http_gateway.md#スペル修正付き検索) と同じく、検索の件数が `suggest_below`（既定は 10）未満なら、クエリの各語がそのフィールドのタームから候補を受け、語を候補で置き換えたクエリ（collation）で検索して、文書が見つかるかを確かめます。既定では各語の最もよい候補で 1 回だけ試し、`max_collation_tries` と `max_collations` を指定すると、次の組み合わせもよい順に試します（Issue #1991）。文書が見つかった collation は、検索結果の下に 1 行ずつ表示されます。上のグループ化の例の 4 つの chunk に対して実行すると、次のようになります。

```bash
laurus search "body:ownrship body:ruls" --spell-correction
```

```text
No results found.
Did you mean: body:ownership body:rules
```

`=` に続けて JSON のオブジェクトを渡すと、ゲートウェイと同じキーを受け、同じように確かめます。件数が `replace_below` 未満なら、検索結果は collation のものになります。

```bash
laurus search "body:ownrship body:ruls" --spell-correction='{"replace_below": 1}'
```

```text
╭────────┬────────┬──────────────────────────────────────────────╮
│ ID     │ Score  │ Fields                                       │
├────────┼────────┼──────────────────────────────────────────────┤
│ manual │ 1.4912 │ body: Rust ownership rules for Rust programs │
╰────────┴────────┴──────────────────────────────────────────────╯
Showing results for: body:ownership body:rules
```

`num_sug` を 2 にすると、「ruls」は「rules」と「rust」を受け、2 つの組み合わせがどちらも文書を見つけます。2 つ目からは `Or:` で表示されます。

```bash
laurus search "body:ownrship body:ruls" --spell-correction='{"num_sug": 2, "max_collation_tries": 4, "max_collations": 3}'
```

```text
No results found.
Did you mean: body:ownership body:rules
Or: body:ownership body:rust
```

`language_model`（Issue #2004）は、collation を、shingle のフィールドの n-gram の言語モデルの点の順に試します。点の付け方は [`suggest-phrase`](#suggest-phrase) と同じで、単語の 2 つの修正候補のうち、次の単語に合うほうが先になります。[言語モデルの順](../laurus/spelling_correction.md#言語モデルの順)を参照してください。下の [`suggest-phrase`](#suggest-phrase) の例の索引では、「bxll」は、3 つの文書にある「bell」を、1 つの文書にある「ball」より先に受けるので、言語モデルが無いと「bell game」が先になります。

```bash
laurus search "bxll game" --spell-correction='{"num_sug": 2, "max_collations": 2, "max_collation_tries": 2}'
```

```text
╭────┬────────┬──────────────────╮
│ ID │ Score  │ Fields           │
├────┼────────┼──────────────────┤
│ 3  │ 1.2993 │ title: ball game │
╰────┴────────┴──────────────────╯
Did you mean: bell game
Or: ball game
```

「ball game」を持つ `title_shingles` の言語モデルでは、「ball game」が先になります。

```bash
laurus search "bxll game" --spell-correction='{"num_sug": 2, "max_collations": 2, "max_collation_tries": 2, "language_model": {"field": "title_shingles"}}'
```

```text
╭────┬────────┬──────────────────╮
│ ID │ Score  │ Fields           │
├────┼────────┼──────────────────┤
│ 3  │ 1.2993 │ title: ball game │
╰────┴────────┴──────────────────╯
Did you mean: ball game
Or: bell game
```

値を渡すには `=` が要ります。`=` がなければ次の引数は値として読まれないので、`laurus search --spell-correction "body:ownrship"` は `body:ownrship` をクエリとして受けます。JSON では、オブジェクトにゲートウェイと同じ `"spell_correction"` が付きます。

```bash
laurus --format json search "body:ownrship body:ruls" --spell-correction
```

```json
{
  "results": [],
  "spell_correction": {
    "collations": [
      {
        "corrections": [
          {
            "end_offset": 13,
            "start_offset": 5,
            "token": "ownrship",
            "word": "ownership"
          },
          {
            "end_offset": 23,
            "start_offset": 19,
            "token": "ruls",
            "word": "rules"
          }
        ],
        "query": "body:ownership body:rules"
      }
    ],
    "replaced": false,
    "suggestions": [
      {
        "end_offset": 13,
        "field": "body",
        "start_offset": 5,
        "suggestions": [
          {
            "freq": 1,
            "score": 0.875,
            "word": "ownership"
          }
        ],
        "token": "ownrship"
      },
      {
        "end_offset": 23,
        "field": "body",
        "start_offset": 19,
        "suggestions": [
          {
            "freq": 1,
            "score": 0.75,
            "word": "rules"
          }
        ],
        "token": "ruls"
      }
    ]
  }
}
```

`language_model` があるとき、`readings`（Issue #2019）は、各語に、そのフィールドで同じ読みの語も候補に出します。読みに対して違う漢字で打った日本語の語のためです。言語モデルの `confidence` は、書いたままのクエリの点にこれを掛けた値を超える collation だけを試します。[読みの候補](../laurus/spelling_correction.md#読みの候補)を参照してください。

オブジェクトが受けないキーや、型の違う値は、索引を開く前に拒否されます。

```text
error: invalid value '{"size": 3}' for '--spell-correction[=<JSON>]': unknown key "size" in spell_correction (expected "field", "suggest_below", "replace_below", "num_sug", "suggest_mode", "max_edits", "min_prefix", "max_inspections", "accuracy", "threshold_frequency", "min_query_length", "max_query_length", "max_query_frequency", "comparator", "max_collations", "max_collation_tries", "string_distance", "break_words", "combine_words", "language_model", or "readings")
```

---

## `suggest`

文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します。Elasticsearch の term suggester と同じ働きです（Issue #1945）。文字列をフィールドのアナライザーで解析し、各トークンに commit 済みの索引から候補を出します。[文字列の修正候補](../laurus/spelling_correction.md#文字列の修正候補)を参照してください。

```bash
laurus suggest <TEXT> --field <FIELD> [--num-sug <N>] [--suggest-mode <MODE>]
               [--max-edits <N>] [--min-prefix <N>] [--max-inspections <N>]
               [--accuracy <SCORE>] [--threshold-frequency <N>]
               [--min-query-length <N>] [--max-query-length <N>]
               [--max-query-frequency <N>] [--comparator <ORDER>]
               [--string-distance <NAME>]
```

**引数:**

| 引数 / フラグ | 必須 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `<TEXT>` | はい | — | 修正する文字列 |
| `--field <FIELD>` | はい | — | 文字列を解析するアナライザーを持ち、そのタームを候補にする、索引済みの Text フィールド。`_id` は不可 |
| `--num-sug <N>` | いいえ | `5` | 1 トークンあたりの候補の最大数。1 以上 |
| `--suggest-mode <MODE>` | いいえ | `when_not_in_index` | どのトークンに候補を出すか。`when_not_in_index`（どの文書にも無いトークンだけ）、`more_popular`（トークンより多くの文書にある語だけ）、`always` のいずれか。ASCII の大文字・小文字は区別しない |
| `--max-edits <N>` | いいえ | `2` | 候補とトークンの編集距離の上限。1 か 2 |
| `--min-prefix <N>` | いいえ | `1` | 候補がトークンと共有する先頭のコードポイントの数 |
| `--max-inspections <N>` | いいえ | `5` | 求める候補 1 つあたりに残す候補の数。1 以上 |
| `--accuracy <SCORE>` | いいえ | `0.5` | 候補のスコアの下限。スコアは `--string-distance` による（既定では `1 - 編集距離 / 長さ`） |
| `--threshold-frequency <N>` | いいえ | `0` | 候補が含まれていなければならない文書の数。1 以上なら、その数を超える文書の数（整数）。1 未満なら、文書の数に対する割合 |
| `--min-query-length <N>` | いいえ | `4` | 候補を出すトークンの最短の長さ（コードポイント） |
| `--max-query-length <N>` | いいえ | （上限なし） | 候補を出すトークンの最長の長さ（コードポイント）。`--min-query-length` 以上 |
| `--max-query-frequency <N>` | いいえ | `0.01` | 候補を出すトークンを含んでよい文書の数の上限。1 以上なら文書の数（整数）、1 未満なら文書の数に対する割合 |
| `--comparator <ORDER>` | いいえ | `noisy_channel` | 候補の順序。`noisy_channel`（文書頻度と編集距離による noisy channel のスコアの順）、`score`（スコア、次に文書頻度の順。Lucene の既定）か `frequency`（文書頻度、次にスコアの順） |
| `--string-distance <NAME>` | いいえ | `internal` | 候補に点を付ける文字列の距離（Issue #1994）。`internal`（`1 - 編集距離 / 長さ`。長さは短いほうのコードポイントの数）、`damerau_levenshtein`（同じ値）、`levenshtein`（`1 - 編集距離 / 長さ`。長さは長いほうの UTF-16 の code unit の数で、入れ替えは 2 回の編集）、`jaro_winkler` か `ngram`。Elasticsearch の `string_distance` と同じで、ASCII の大文字小文字を区別しない（[文字列の距離](../laurus/spelling_correction.md#文字列の距離)） |

設定は `SuggestRequest` のもので、[要求](../laurus/spelling_correction.md#要求)で説明しています。上のグループ化の例の 4 つの chunk に対して実行すると、次のようになります。

```bash
laurus suggest "Rust ownrship ruls" --field body
```

```text
╭──────────┬───────┬─────┬───────────┬────────┬──────╮
│ Token    │ Start │ End │ Word      │ Score  │ Freq │
├──────────┼───────┼─────┼───────────┼────────┼──────┤
│ rust     │ 0     │ 4   │ -         │        │      │
│ ownrship │ 5     │ 13  │ ownership │ 0.8750 │ 1    │
│ ruls     │ 14    │ 18  │ rules     │ 0.7500 │ 1    │
│          │       │     │ rust      │ 0.5000 │ 3    │
╰──────────┴───────┴─────┴───────────┴────────┴──────╯
```

各トークンを、文字列の中のバイトの位置とともに並べ、その候補を良い順に 1 行ずつ並べます。"rust" は索引にあるので、既定のモードでは候補が出ません（`-`）。JSON では、HTTP ゲートウェイの [`POST /v1/suggest`](../laurus-server/http_gateway.md#スペル修正の候補) が返すオブジェクトと同じになり、候補の無いトークンは空の配列を持ちます。

```bash
laurus --format json suggest "Rust ownrship ruls" --field body
```

```json
{
  "tokens": [
    {
      "end_offset": 4,
      "field": "body",
      "start_offset": 0,
      "suggestions": [],
      "token": "rust"
    },
    {
      "end_offset": 13,
      "field": "body",
      "start_offset": 5,
      "suggestions": [
        {
          "freq": 1,
          "score": 0.875,
          "word": "ownership"
        }
      ],
      "token": "ownrship"
    },
    {
      "end_offset": 18,
      "field": "body",
      "start_offset": 14,
      "suggestions": [
        {
          "freq": 1,
          "score": 0.75,
          "word": "rules"
        },
        {
          "freq": 3,
          "score": 0.5,
          "word": "rust"
        }
      ],
      "token": "ruls"
    }
  ]
}
```

索引済みの Text フィールドでないフィールドと、範囲外の設定は、エンジンのエラーで拒否されます。上に挙げた以外のモード・順序・文字列の距離の名前は、索引を開く前に拒否されます。

```text
error: invalid value 'missing' for '--suggest-mode <MODE>': unknown suggest mode "missing", expected one of: when_not_in_index, more_popular, always
```

---

## `suggest-phrase`

文字列全体の修正候補を、shingle で解析した索引済みの Text フィールドから提案します。Elasticsearch の phrase suggester と同じ働きです（Issue #2004）。単語ごとの候補はフィールドのタームから取り、候補の組み合わせのそれぞれに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、2 つの候補のうち、次の単語に合うほうが選ばれます。[句の修正候補](../laurus/spelling_correction.md#句の修正候補)を参照してください。

```bash
laurus suggest-phrase <TEXT> --field <FIELD> [--size <N>] [--gram-size <N>]
                      [--real-word-error-likelihood <SCORE>] [--confidence <FACTOR>]
                      [--max-errors <N>] [--separator <TEXT>] [--token-limit <N>]
                      [--smoothing <JSON>] [--pre-tag <TAG> --post-tag <TAG>]
                      [--num-sug <N>] [--suggest-mode <MODE>] [--max-edits <N>]
                      [--min-prefix <N>] [--max-inspections <N>] [--accuracy <SCORE>]
                      [--threshold-frequency <N>] [--min-query-length <N>]
                      [--max-query-length <N>] [--max-query-frequency <N>]
                      [--comparator <ORDER>] [--string-distance <NAME>]
                      [--readings]
```

**引数:**

| 引数 / フラグ | 必須 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `<TEXT>` | はい | — | 修正する文字列 |
| `--field <FIELD>` | はい | — | 候補と n-gram の頻度を取る、索引済みの Text フィールド。unigram も出す shingle フィルターで解析する。文字列はこのフィールドのアナライザーで解析する |
| `--size <N>` | いいえ | `5` | 返す修正候補の最大数。1〜100 |
| `--gram-size <N>` | いいえ | フィールドの shingle フィルターの `max_shingle_size`。無ければ `1` | 点を付ける n-gram の最大の長さ。1 以上 |
| `--real-word-error-likelihood <SCORE>` | いいえ | `0.95` | 元の単語を残したときの channel の点。0 より大きい |
| `--confidence <FACTOR>` | いいえ | `1.0` | 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。0 以上。`0` なら点にかかわらず良いものを返す |
| `--max-errors <N>` | いいえ | `0.5` | 修正候補が変える単語の最大数。0 より大きい。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1 |
| `--separator <TEXT>` | いいえ | 空白 1 つ | フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる |
| `--token-limit <N>` | いいえ | `10` | 単語がこの数以上の文字列には修正候補を返さない。1〜1000 |
| `--smoothing <JSON>` | いいえ | stupid backoff、`0.4` | フィールドにまれにしか無い、または無い n-gram に確率を与える方法。HTTP ゲートウェイの `smoothing` のオブジェクトで、`{"stupid_backoff": {"discount": 0.4}}`、`{"laplace": {"alpha": 0.5}}`、`{"linear_interpolation": {"trigram_lambda": 0.6, "bigram_lambda": 0.3, "unigram_lambda": 0.1}}` のどれか 1 つ |
| `--pre-tag <TAG>`, `--post-tag <TAG>` | いいえ | （なし） | 修正候補の強調した文字列で、変えた単語の連なりごとに前後に置くタグ。両方を指定するか、どちらも指定しない |
| `--num-sug <N>` | いいえ | `5` | 単語ごとの候補の最大数。1 以上 |
| `--suggest-mode <MODE>` | いいえ | `when_not_in_index` | 単語が候補を受けるとき。[`suggest`](#suggest) と同じ。`when_not_in_index` では、フィールドにある単語は候補を受けないので、実在する単語の誤りを直すには `always` が要る |
| `--comparator <ORDER>` | いいえ | `score` | 有望な候補を残す前の、単語の候補の並べ方。`score`（Elasticsearch の phrase suggester と同じ）、`noisy_channel`、`frequency` のいずれか |
| `--max-edits <N>`、`--min-prefix <N>`、`--max-inspections <N>`、`--accuracy <SCORE>`、`--threshold-frequency <N>`、`--min-query-length <N>`、`--max-query-length <N>`、`--max-query-frequency <N>`、`--string-distance <NAME>` | いいえ | [`suggest`](#suggest) と同じ | 候補を出すチェッカーの設定 |
| `--readings` | いいえ | （無効） | 各単語に、フィールドで同じ読みの語も候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |

設定は `PhraseSuggestRequest` のもので、[句の要求](../laurus/spelling_correction.md#句の要求)で説明しています。フィールドは、unigram も出す [`shingle`](schema_format.md#トークンフィルタ) フィルターで解析し、同じ文字列をこのフィールドにもう一度入れます。Elasticsearch の例の「noble warriors」と「nobel prize」に、[言語モデルの例](#スペル修正)の「ball game」と「bell tower」を加えると、次のようになります。

```toml
default_fields = ["title"]

[analyzers.words]
tokenizer = { type = "regex" }
token_filters = [{ type = "lowercase" }]

[analyzers.shingles]
tokenizer = { type = "regex" }
token_filters = [
    { type = "lowercase" },
    { type = "shingle", min_shingle_size = 2, max_shingle_size = 3 },
]

[fields.title.Text]
analyzer = "words"

[fields.title_shingles.Text]
analyzer = "shingles"
stored = false
```

```bash
cat > docs.jsonl <<'JSONL'
{"id": "1", "fields": {"title": "noble warriors", "title_shingles": "noble warriors"}}
{"id": "2", "fields": {"title": "nobel prize", "title_shingles": "nobel prize"}}
{"id": "3", "fields": {"title": "ball game", "title_shingles": "ball game"}}
{"id": "4", "fields": {"title": "bell tower", "title_shingles": "bell tower"}}
{"id": "5", "fields": {"title": "bell tower", "title_shingles": "bell tower"}}
{"id": "6", "fields": {"title": "bell tower", "title_shingles": "bell tower"}}
JSONL
laurus create index --schema schema.toml
laurus put docs --file docs.jsonl
```

「noble prize」は実在する単語の誤りです。「noble」はフィールドにある単語なので、`--suggest-mode always` のときだけ候補を受けます。`--pre-tag` と `--post-tag` で、変えた単語に印を付けます。

```bash
laurus suggest-phrase "noble prize" --field title_shingles --suggest-mode always --pre-tag '<em>' --post-tag '</em>'
```

```text
╭─────────────┬───────────┬──────────────────────╮
│ Text        │ Score     │ Highlighted          │
├─────────────┼───────────┼──────────────────────┤
│ nobel prize │ 2.7382e-1 │ <em>nobel</em> prize │
╰─────────────┴───────────┴──────────────────────╯
```

修正候補を良い順に 1 行ずつ並べます。`Highlighted` の列は、タグを指定したときだけ表示します。既定のモードでは、2 つの単語がどちらもフィールドにあるので、同じ文字列は `No suggestions.` になります。JSON では、HTTP ゲートウェイの [`POST /v1/suggest_phrase`](../laurus-server/http_gateway.md#句の修正候補) が返すオブジェクトと同じになります。

```bash
laurus --format json suggest-phrase "noble prize" --field title_shingles --suggest-mode always --pre-tag '<em>' --post-tag '</em>'
```

```json
{
  "suggestions": [
    {
      "highlighted": "<em>nobel</em> prize",
      "score": 0.2738218307495117,
      "text": "nobel prize"
    }
  ]
}
```

索引済みの Text フィールドでないフィールドと、範囲外の設定は、エンジンのエラーで拒否されます。不正な `--smoothing`、上に挙げた以外のモード・順序・文字列の距離の名前、`--post-tag` の無い `--pre-tag` とその逆は、索引を開く前に拒否されます。

```text
error: invalid value '{}' for '--smoothing <JSON>': smoothing must have exactly one of "stupid_backoff", "laplace" and "linear_interpolation"
```

---

## `repl`

対話型 REPL セッションを開始します。詳細は [REPL](repl.md) を参照してください。

```bash
laurus repl [OPTIONS]
```

**オプション:**

| フラグ | 環境変数 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `--max-cache-memory <BYTES>` | `LAURUS_MAX_CACHE_MEMORY` | `536870912` | 検索した語の posting list と統計が、インデックス全体で使うメモリの上限（`0` で無効） |
| `--max-filter-cache-memory <BYTES>` | `LAURUS_MAX_FILTER_CACHE_MEMORY` | `134217728` | filter がマッチしたドキュメントが、インデックス全体で使うメモリの上限（`0` で無効） |

`serve` にも同じ 2 つのオプションがあります。ほかのコマンドは、実行のたびにインデックスを
開き直すので、キャッシュが次の検索に使われることがなく、このオプションはありません。

---

## `serve`

gRPC サーバー（およびオプションで HTTP Gateway）を起動します。

```bash
laurus serve [OPTIONS]
```

起動オプション、設定、使用例については [laurus-server のドキュメント](../laurus-server.md)を参照してください:

- [はじめに](../laurus-server/getting_started.md) — 起動オプションと gRPC 接続例
- [設定](../laurus-server/configuration.md) — TOML 設定ファイル、環境変数、優先順位
- [ハンズオンチュートリアル](../laurus-server/tutorial.md) — ステップバイステップの操作ガイド

---

## `mcp`

[Model Context Protocol](https://modelcontextprotocol.io/)（MCP）サーバーを stdio 上で起動します。MCP サーバーを介して、Claude Code や Claude Desktop のような AI アシスタントが標準化されたツール群（`create_index`、`add_document`、`search` など）で稼働中の laurus-server を操作できます。

```bash
laurus mcp [--endpoint <URL>]
```

**引数:**

| フラグ | 環境変数 | 必須 | 説明 |
| :--- | :--- | :--- | :--- |
| `--endpoint <URL>` | `LAURUS_ENDPOINT` | いいえ | 稼働中の laurus-server の gRPC エンドポイント（例: `http://localhost:50051`）。省略すると未接続で起動し、クライアントから後で `connect` MCP ツールを呼び出して接続できます。 |

**使用例:**

```bash
# ローカルの laurus-server に事前接続して MCP サーバーを起動
laurus mcp --endpoint http://localhost:50051

# 未接続で起動し、クライアントが最初に `connect` を呼ぶ運用
laurus mcp
```

MCP サーバーが公開する全ツールの一覧、および Claude Code や Claude Desktop と連携する設定方法については [laurus-mcp のドキュメント](../laurus-mcp.md)を参照してください。

# 設定

laurus-server は CLI 引数、環境変数、TOML 設定ファイルで設定できます。

## 設定の優先順位

サーバーとインデックスの設定は以下の順序で解決されます（優先度が高い順）。

```text
CLI 引数 > 環境変数 > 設定ファイル > デフォルト値
```

インデックスのディレクトリは、この順序に入りません。どの `laurus` のコマンドとも同じく、グローバルオプション `--index-dir` か環境変数 `LAURUS_INDEX_DIR` だけで決まり（デフォルト: `./laurus_index`）、設定ファイルにはそのキーがありません（Issue #1718）。

ログの詳細度は `RUST_LOG` 環境変数でのみ制御します（デフォルト: `info`）。

例:

```bash
# CLI 引数が環境変数と設定ファイルより優先される
LAURUS_PORT=4567 laurus serve --config config.toml --port 1234
# -> ポート 1234 でリッスン

# 環境変数が設定ファイルより優先される
LAURUS_PORT=4567 laurus serve --config config.toml
# -> ポート 4567 でリッスン

# CLI 引数も環境変数も未設定の場合、設定ファイルの値が使用される
laurus serve --config config.toml
# -> config.toml のポートを使用（未設定の場合はデフォルト 50051）
```

## TOML 設定ファイル

### フォーマット

```toml
[server]
host = "0.0.0.0"
port = 50051
http_port = 8080  # オプション: HTTP ゲートウェイを有効化
max_result_window = 10000  # オプション: 1 回の検索の offset + limit の上限
search_timeout_ms = 30000  # オプション: 検索・suggest の 1 回の呼び出しの時間の上限。0 で無し

[index.wal]
sync_policy = "group"          # "per_record"（デフォルト） | "group"
group_max_records = 1024       # オプション; デフォルト 1024
group_max_bytes = 1048576      # オプション; デフォルト 1 MiB
group_max_interval_ms = 1000   # オプション; 未設定時は timer なし、0 は append ごとに sync（native のみ）

[index.commit]
policy = "every_docs"          # "manual"（デフォルト） | "every_docs" | "interval"
every_docs = 1000              # オプション; N 件ごとに commit（0/未設定で無効）
interval_ms = 1000             # "interval" のみ; 最低 N ミリ秒ごとに commit（0/未設定で無効、native のみ）

[index.query_limits]
max_clause_count = 1024        # オプション; デフォルト 1024
max_nested_depth = 30          # オプション; デフォルト 30
max_suggest_tokens = 1000      # オプション; デフォルト 1000
max_collation_tries = 100      # オプション; デフォルト 100

[index.query_cache]
max_cache_memory = 536870912         # オプション; バイト数、デフォルト 512 MiB、0 で無効
max_filter_cache_memory = 134217728  # オプション; バイト数、デフォルト 128 MiB、0 で無効
```

ログの詳細度は設定ファイルではなく、`RUST_LOG` 環境変数で制御します（デフォルト: `info`）。

### 知らないキー

どのテーブルも、[フィールドリファレンス](#フィールドリファレンス) がそのテーブルに挙げるキーだけを取り、ファイルにほかのテーブルはありません。挙げていないキー、たとえば `[server]` の下に書き間違えた `prot` や、`[server]` の外に書いた `port` は、黙ってデフォルト値のままにされるのではなく、サーバーが起動しないエラーになります。エラーはファイルとキーを名指しします（Issue #1708）。たとえば `[server]` の下に `prot = 50051` と書くと、次のようになります。

```text
$ laurus serve --config config.toml
Error: Failed to parse config file: config.toml

Caused by:
    TOML parse error at line 3, column 1
      |
    3 | prot = 50051
      | ^^^^
    unknown field `prot`, expected one of `host`, `port`, `http_port`, `max_result_window`, `search_timeout_ms`
```

### フィールドリファレンス

#### `[server]` セクション

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `host` | String | `"0.0.0.0"` | gRPC サーバーのリッスンアドレス |
| `port` | Integer | `50051` | gRPC サーバーのリッスンポート |
| `http_port` | Integer | -- | HTTP ゲートウェイポート。設定すると gRPC と並行して HTTP/JSON ゲートウェイが起動 |
| `max_result_window` | Integer | `10000` | 1 回の検索で要求できる `offset + limit` の上限（`limit` 未指定時は既定の 10 を数える）。超える検索（gRPC・HTTP・MCP）は `INVALID_ARGUMENT` / HTTP 400 で拒否される。1 以上。Elasticsearch の `index.max_result_window` に相当（Issue #1367） |
| `search_timeout_ms` | Integer | `30000` | `Search`・`SearchStream`・`SearchBatch`・`Suggest`・`SuggestPhrase` の 1 回の呼び出し（その上の HTTP・MCP の呼び出しも含む）の時間の上限。ミリ秒で、server が呼び出しを始めた時点から数える。超えた呼び出しは仕事を止め、index を放し、この設定を名指して `DEADLINE_EXCEEDED` / HTTP 504 で失敗する。client のより短い期限（gRPC の `grpc-timeout`）でも止まる。部分の結果を求めた検索（`allow_partial_results`）は、この 90% で止まり、集めたものを返す（Issue #1980）。`0` で上限無し（Issue #1965）。 |

#### `[index]` セクション

`[index]` テーブルは、下の `[index.wal]`・`[index.commit]`・`[index.query_limits]`・`[index.query_cache]` のテーブルをまとめるだけです。インデックスのディレクトリはここでは指定せず、`--index-dir` か `LAURUS_INDEX_DIR` で決まります（[CLI 引数](#cli-引数) を参照）。`data_dir` キーはエラーになり、サーバーは起動しません（Issue #1718）。以前はこのキーを受け付けたうえで無視し、`--index-dir` のデフォルトの `./laurus_index` を使っていました。たとえば `[index]` の下に `data_dir = "/var/lib/laurus/data"` と書くと、次のようになります。

```text
$ laurus serve --config config.toml
Error: Failed to parse config file: config.toml

Caused by:
    TOML parse error at line 2, column 12
      |
    2 | data_dir = "/var/lib/laurus/data"
      |            ^^^^^^^^^^^^^^^^^^^^^^
    the index directory is not read from the config file: `laurus serve` takes it from `--index-dir` or `LAURUS_INDEX_DIR` (default `./laurus_index`)
```

#### `[index.wal]` セクション

Write-Ahead Log（WAL）の耐久性ポリシーを制御します。セクション全体を省略した場合、
WAL は **per-record** fsync を使用します（各書き込みは返る前に durable 化されます）。
このポリシーは、起動時に開かれるインデックスと、後から `CreateIndex` で作成される
インデックスの両方に適用されます。耐久性のトレードオフについては
[永続化と WAL → WAL 耐久性ポリシー](../laurus/persistence.md#wal-耐久性ポリシー)
を参照してください。

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `sync_policy` | String | `"per_record"` | 耐久性ポリシー: `"per_record"`（書き込みごとに fsync）または `"group"`（fsync をバッチ化） |
| `group_max_records` | Integer | `1024` | グループコミットのみ。前回 sync 以降にこの件数のレコードが蓄積したら flush |
| `group_max_bytes` | Integer | `1048576` | グループコミットのみ。前回 sync 以降にこのバイト数が蓄積したら flush（デフォルト 1 MiB） |
| `group_max_interval_ms` | Integer | -- | グループコミットのみ。定期 background flush の間隔（ミリ秒）。未設定時は timer なし。`0` でも timer は動かないが、`group_max_records = 0` と同じく append ごとに sync する。**native ターゲットのみ** — `wasm32` では 0 以外の値は無視される |

`sync_policy = "group"` の場合、WAL は前回 sync 以降に **`group_max_records` 件**または
**`group_max_bytes` バイト**のいずれか（先に到達した方）が蓄積した時点、および commit 時に
無条件で flush します。クラッシュ時には未 sync の最終バッチまで失う可能性があります
（SQLite `synchronous = NORMAL` に相当）。途中で切れた末尾レコードはリカバリ時に
破棄されるため、復旧後のログにはギャップが生じません。

#### `[index.commit]` セクション

自動コミットポリシーを制御します。セクション全体を省略した場合、エンジンは
**manual** — サーバーがインデックスを materialize するときのみ commit します
（インジェスト中の自動コミットはありません）。このポリシーは、起動時に開かれる
インデックスと、後から `CreateIndex` で作成されるインデックスの両方に適用されます。
セマンティクスは
[永続化と WAL → 自動コミットポリシー](../laurus/persistence.md#自動コミットポリシーauto-commit-policy)
を参照してください。`"interval"` は `"every_docs"` の時間ベース版であり、**native のみ** —
WebAssembly では background thread がないため no-op になります。

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `policy` | String | `"manual"` | 自動コミットポリシー: `"manual"`（呼び出し側が commit を駆動）、`"every_docs"`（`every_docs` 件ごとに commit）、または `"interval"`（最低 `interval_ms` ミリ秒ごとに commit） |
| `every_docs` | Integer | -- | `every_docs` ポリシーのみ。適用ドキュメント数がこの値に達するごとに commit。未設定（または `0`）で自動コミット無効（`"manual"` と同等） |
| `interval_ms` | Integer | -- | `interval` ポリシーのみ。background timer により最低この間隔（ミリ秒）ごとに自動コミットするため、インジェストがアイドルでも末尾の部分バッチが commit されます — `every_docs` の時間ベース版。未設定（または `0`）で自動コミット無効（`"manual"` と同等）。**native ターゲットのみ** — `wasm32` では no-op として扱われます（background thread なし） |

`CommitPolicy` は `[index.wal]` と直交します。WAL セクションは *append がいつ fsync
されるか* を、このセクションは *ストアがいつ materialize するか* を制御します。commit は
必ず WAL flush から始まるため、自動コミットは任意の WAL ポリシー下で機能します。

#### `[index.query_limits]` セクション

1 つの検索・suggest の要求の形の上限です（Issue #1965）。engine は仕事を始める前に
これを確かめ、上限を超えた要求は、gRPC と MCP では `INVALID_ARGUMENT`、HTTP では 400
になり、`the query has 1500 clauses, more than max_clause_count (1024)` のように
上限を名指すメッセージが付きます。設定しないキーはデフォルトのままで、CLI と
バインディングに効く engine の [`QueryLimits`](../laurus/engine.md#クエリの上限) と
同じです。どのキーも 1 以上です。起動時に開いたインデックスにも、後から `CreateIndex`
で作ったインデックスにも効きます。

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `max_clause_count` | Integer | `1024` | 検索の節の数。語のクエリ（組み立てた後の数で、2 つのデフォルトフィールドに展開された語は 2、fuzzy・wildcard・prefix の語は 1 と数えます）・filter の節と、vector の節・クエリのベクトル 1 つずつを合わせて、埋め込みの前に数えます。Lucene の `IndexSearcher.maxClauseCount`、Solr の `maxBooleanClauses` と同じ |
| `max_nested_depth` | Integer | `30` | 組み立てた後の合成のクエリの入れ子の深さ。グループが 1 段で、複数のデフォルトフィールドに展開された語や `^=` の句も 1 段です。クエリ文字列のグループも、解析の前に数えます（phrase と range の値の中の `(` は数えず、geo の形の括弧はさらに 2 段まで）。最大 `256`（パーサーが安全に再帰できる深さ）で、それより大きい値はエラーです。Elasticsearch の `indices.query.bool.max_nested_depth` と同じ |
| `max_suggest_tokens` | Integer | `1000` | suggest の要求のテキストを解析した token の数と、phrase suggest の要求（`SuggestPhrase`）のテキストの単語の数（shingle は数えない）の上限。Elasticsearch の phrase suggester の `token_limit` の上限と同じ |
| `max_collation_tries` | Integer | `100` | 検索のスペル修正が求められる collation の試しの数。試しはそれぞれ 1 回の検索になりうる。Solr と Elasticsearch にこの上限は無い |

fuzzy の語の編集距離も 2 までです（`term~3` は断られます）。Lucene・Elasticsearch・
Solr と同じで、設定にはしていません。

#### `[index.query_cache]` セクション

検索のキャッシュが使うメモリの上限です。単位はバイトです（Issue #2105）。検索は、
読んだものと計算したものを残し、次の検索で使い回します。どちらの上限も、セグメントが
いくつあっても、インデックス全体に対するものです。設定しないキーはデフォルトのままで、
engine の [`QueryCacheLimits`](../laurus/engine.md#クエリのキャッシュの上限) と同じです。
`0` にするとキャッシュを使いません。検索で見つかるドキュメントは同じですが、毎回すべてを
読み、計算し直します。起動時に開いたインデックスにも、後から `CreateIndex` で作った
インデックスにも効きます。

| フィールド | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `max_cache_memory` | Integer | `536870912` | 検索した語の posting list と統計が使うメモリの上限（512 MiB）。増やす目安は [Posting キャッシュ](../concepts/search/lexical_search.md#posting-キャッシュposting-cache) を参照 |
| `max_filter_cache_memory` | Integer | `134217728` | filter がマッチしたドキュメントが使うメモリの上限（128 MiB）。入る filter の数は [フィルタ結果キャッシュ](../concepts/search/lexical_search.md#フィルタ結果キャッシュfilter-result-cache) を参照 |

メモリを先に確保することはありませんが、さまざまな検索を受けるサーバーでは、キャッシュは
やがて上限まで増えます。コンテナのメモリを決めるときは、サーバーがほかに使う分に加えて、
両方の上限の分を見込んでください。

## 環境変数

| 変数 | 対応する設定 | 説明 |
| :--- | :--- | :--- |
| `LAURUS_HOST` | `server.host` | リッスンアドレス |
| `LAURUS_PORT` | `server.port` | gRPC リッスンポート |
| `LAURUS_HTTP_PORT` | `server.http_port` | HTTP ゲートウェイポート |
| `LAURUS_MAX_RESULT_WINDOW` | `server.max_result_window` | 1 回の検索の `offset + limit` の上限 |
| `LAURUS_SEARCH_TIMEOUT_MS` | `server.search_timeout_ms` | 検索・suggest の 1 回の呼び出しの時間の上限（ミリ秒、`0` で無し） |
| `LAURUS_MAX_CACHE_MEMORY` | `index.query_cache.max_cache_memory` | 語の posting list と統計に使うメモリ（バイト数、`0` で無効） |
| `LAURUS_MAX_FILTER_CACHE_MEMORY` | `index.query_cache.max_filter_cache_memory` | filter がマッチしたドキュメントに使うメモリ（バイト数、`0` で無効） |
| `LAURUS_INDEX_DIR` | `--index-dir`（グローバルオプション） | インデックスデータディレクトリ |
| `RUST_LOG` | -- | ログフィルタディレクティブ（例: `info`, `debug`, `laurus=debug,tonic=warn`） |
| `LAURUS_CONFIG` | -- | TOML 設定ファイルのパス |

## CLI 引数

| オプション | 短縮形 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `--config <PATH>` | `-c` | -- | TOML 設定ファイルのパス |
| `--host <HOST>` | `-H` | `0.0.0.0` | リッスンアドレス |
| `--port <PORT>` | `-p` | `50051` | gRPC リッスンポート |
| `--http-port <PORT>` | -- | -- | HTTP ゲートウェイポート |
| `--max-result-window <N>` | -- | `10000` | 1 回の検索の `offset + limit` の上限 |
| `--search-timeout-ms <MS>` | -- | `30000` | 検索・suggest の 1 回の呼び出しの時間の上限（ミリ秒、`0` で無し） |
| `--max-cache-memory <BYTES>` | -- | `536870912` | 語の posting list と統計に使うメモリ（`0` で無効） |
| `--max-filter-cache-memory <BYTES>` | -- | `134217728` | filter がマッチしたドキュメントに使うメモリ（`0` で無効） |
| `--index-dir <PATH>` | -- | `./laurus_index` | インデックスデータディレクトリ（グローバルオプション） |

## よくある設定例

### 開発環境（gRPC のみ）

```toml
[server]
host = "127.0.0.1"
port = 50051
```

```bash
RUST_LOG=debug laurus --index-dir ./dev_data serve --config config.toml
```

### 本番環境（gRPC + HTTP ゲートウェイ）

```toml
[server]
host = "0.0.0.0"
port = 50051
http_port = 8080
```

```bash
laurus --index-dir /var/lib/laurus/data serve --config config.toml
```

### 最小構成（環境変数のみ）

```bash
export LAURUS_INDEX_DIR=/var/lib/laurus/data
export LAURUS_PORT=50051
export LAURUS_HTTP_PORT=8080
export RUST_LOG=info
laurus serve
```

# エラーハンドリング

Laurusはすべての操作に統一的なエラー型を使用します。エラーシステムを理解することで、障害を適切に処理する堅牢なアプリケーションを作成できます。

## LaurusError

Laurusのすべての操作は `Result<T>` を返します。これは `std::result::Result<T, LaurusError>` のエイリアスです。

`LaurusError` は、各カテゴリの障害に対応するバリアントを持つenumです。

| バリアント | 説明 | 一般的な原因 |
| :--- | :--- | :--- |
| `Io` | I/Oエラー | ファイルが見つからない、権限拒否、ディスク容量不足 |
| `Index` | インデックス操作エラー | インデックスの破損、セグメント読み取り失敗 |
| `Schema` | スキーマ関連のエラー | 不明なフィールド名、型の不一致 |
| `Analysis` | テキスト解析エラー | トークナイザーの失敗、読み込めない Lindera 辞書 |
| `Query` | クエリの解析/実行エラー | 不正なQuery DSL、位置を持たないフィールドへのフレーズ・span クエリ |
| `Storage` | ストレージバックエンドエラー | ストレージのオープン失敗、書き込み失敗 |
| `Field` | フィールド定義エラー | 無効なフィールドオプション、重複するフィールド名 |
| `InvalidArgument` | 呼び出し側が渡した引数が不正 | DSL クエリ・lexical クエリ・`filter_query` 内の不明なフィールド（後の 2 つではベクトルフィールドも）、ドキュメントの値の型の誤り、範囲外の値、定義のない、または設定の誤った（誤った正規表現など）アナライザー |
| `BenchmarkFailed` | ベンチマークエラー | ベンチマーク実行失敗 |
| `ThreadJoinError` | スレッド join エラー | ワーカースレッドでのパニック |
| `Json` | JSONシリアライズエラー | 不正なドキュメントJSON |
| `Anyhow` | anyhow ラップエラー | `anyhow` 経由のサードパーティクレートエラー |
| `InvalidOperation` | 無効な操作 | コミット前の検索、二重クローズ |
| `ResourceExhausted` | リソース制限超過 | メモリ不足、オープンファイル数超過 |
| `SerializationError` | バイナリシリアライズエラー | ディスク上のデータ破損 |
| `IncompatibleFormat` | このビルドが読めないディスク上の形式 | 新しいビルドが書いた、このビルドの知らないバージョンの WAL（open が失敗する。そのビルドで索引を開く）。量子化ヘッダより前のベクトルセグメント |
| `OperationCancelled` | 操作がキャンセルされた | `CancelFlag` が立った検索・suggest（Issue #1965）、ユーザーによるキャンセル |
| `DeadlineExceeded` | 検索・suggest が時間の上限を超えた | `Engine::search_with` の `Interrupt` の時間の上限、lexical の `timeout_ms`、server の `search_timeout_ms`。メッセージが上限を名指す（Issue #1965）。`allow_partial_results` を設定した検索は、代わりに `partial` の印の付いた応答を返す（Issue #1980） |
| `WritesStopped` | エンジンが書き込みの受け付けを止めた | それ以前の書き込みが WAL への追記以降に失敗した（I/O エラー、ディスク容量不足）か、終わる前に panic した。索引を開き直す |
| `NotImplemented` | 機能が利用不可 | 未実装の操作 |
| `Other` | 汎用エラー | タイムアウト、無効な設定、見つからない |

## 基本的なエラーハンドリング

### `?` 演算子の使用

最もシンプルなアプローチ -- エラーを呼び出し元に伝播します。

```rust
use laurus::{Engine, Result};

async fn index_documents(engine: &Engine) -> Result<()> {
    let doc = laurus::Document::builder()
        .add_text("title", "Rust Programming")
        .build();

    engine.put_document("doc1", doc).await?;
    engine.commit().await?;
    Ok(())
}
```

### エラーバリアントのマッチング

エラータイプごとに異なる動作が必要な場合:

```rust
use laurus::{Engine, LaurusError};

async fn safe_search(engine: &Engine, query: &str) {
    match engine.search(/* request */).await {
        Ok(response) => {
            for result in response.results {
                println!("{}: {}", result.id, result.score);
            }
        }
        Err(LaurusError::Query(msg)) => {
            eprintln!("Invalid query syntax: {}", msg);
        }
        Err(LaurusError::Io(e)) => {
            eprintln!("Storage I/O error: {}", e);
        }
        Err(e) => {
            eprintln!("Unexpected error: {}", e);
        }
    }
}
```

### `downcast` によるエラータイプの確認

`LaurusError` は `std::error::Error` を実装しているため、標準的なエラーハンドリングパターンを使用できます。

```rust
use laurus::LaurusError;

fn is_retriable(error: &LaurusError) -> bool {
    matches!(error, LaurusError::Io(_) | LaurusError::ResourceExhausted(_))
}
```

### エラーの表示

`LaurusError` は `Display`（`{}`）だけで全文になります。別のエラーを持つバリアント（`Io`、`Json`、`Anyhow` と、失敗したバッチが返す `BatchIngest`・`BatchSearch`）はそのエラーを文に含み、`Anyhow` は原因をすべて含みます。そのため `std::error::Error::source` はどのバリアントでも `None` で、`anyhow::Error` の `{:#}` や `{:?}` のように原因の連なりごと表示しても、持っているエラーは 1 回だけ出ます（Issue #1726）。

バリアントが持つエラーを取り出すには、バリアントでマッチします:

```rust
use laurus::LaurusError;

fn io_error(error: &LaurusError) -> Option<&std::io::Error> {
    match error {
        LaurusError::Io(e) => Some(e),
        LaurusError::BatchIngest { source, .. } | LaurusError::BatchSearch { source, .. } => {
            io_error(source)
        }
        _ => None,
    }
}
```

## よくあるエラーシナリオ

### スキーマの不一致

スキーマに一致しないフィールドを持つドキュメントの追加:

```rust
// スキーマには "title"（Text）と "year"（Integer）がある
let doc = Document::builder()
    .add_text("title", "Hello")
    .add_text("unknown_field", "this field is not in schema")
    .build();

// スキーマにないフィールドはインデキシング時に黙って無視されます。
// エラーは発生しません -- スキーマで定義されたフィールドのみが処理されます。
```

### クエリ解析エラー

無効なQuery DSL構文は `Query` エラーを返します。

```rust
use laurus::LaurusError;

let parser = engine.unified_query_parser()?;
match parser.parse("title:\"unclosed phrase").await {
    Ok(request) => { /* ... */ }
    Err(LaurusError::Query(msg)) => {
        // msgには解析失敗の詳細が含まれます
        eprintln!("Bad query: {}", msg);
    }
    Err(e) => { /* その他のエラー */ }
}
```

### ストレージI/Oエラー

ファイルベースのストレージではI/Oエラーが発生する可能性があります。

```rust
use laurus::storage::{StorageConfig, StorageFactory};

match StorageFactory::open(StorageConfig::File {
    path: "/nonexistent/path".into(),
    loading_mode: Default::default(),
}) {
    Ok(storage) => { /* ... */ }
    Err(LaurusError::Io(e)) => {
        eprintln!("Cannot open storage: {}", e);
    }
    Err(e) => { /* その他のエラー */ }
}
```

### 書き込みの停止

WAL への追記以降に失敗した書き込み（I/O エラーなど）は、自身のエラーを返し、エンジンに書き込みの受け付けを止めさせます。書き込みが適用し終わる前に panic した呼び出しも同じです。以後の書き込み・コミット・スキーマ変更は、索引を開き直すまで `WritesStopped` で失敗します。開き直すと WAL が再生され、失敗した書き込みは、レコードが WAL に完全に届いていれば丸ごと適用され、届いていなければ適用されません（[失敗した書き込み](persistence.md#失敗した書き込み)を参照）。その間も検索は動きます。呼び出しのキャンセル（future の破棄）では書き込みは止まりません。各ドキュメントの書き込みは、WAL への追記より前にキャンセルされる（何も残りません）か、終わるかのどちらかです。キャンセルされたバッチは、それまでに書いたドキュメントを残します。

```rust
match engine.put_document("doc-1", doc).await {
    Ok(()) => {}
    Err(LaurusError::WritesStopped(reason)) => {
        // それ以前の書き込みが書き込みを止めた。原因を取り除いてから索引を開き直す。
        eprintln!("Writes stopped: {reason}");
    }
    Err(e) => match engine.write_stop_reason() {
        // この書き込みは WAL への追記以降に失敗した。索引を開き直すと、
        // レコードが WAL に完全に届いていれば適用される。
        Some(reason) => eprintln!("Write failed at or after its WAL append: {reason}"),
        // この書き込みは何も変えていない。
        None => eprintln!("Write rejected: {e}"),
    },
}
```

### 保存できていないスキーマ

スキーマ変更（`Dynamic` の put がフィールドを追加する場合を含む）が、変更したフィールドをスキーマ永続化フックで保存できないときは、フックのエラーを返します。`laurus-server` と `laurus-cli` では、`schema.toml` の書き込みのエラーです。スキーマを保存できるまで、同じエンジンの put・`add_field`・`commit()` は、毎回まず保存をやり直し、失敗すれば何も書き込まずにそのエラーを返します（[共通の注意事項](../concepts/schema_and_fields.md#共通の注意事項)を参照）。上の「書き込みの停止」とは違い、原因を取り除いて put や commit を送り直せば、索引を開き直さずに続けられます。その間、`Engine::write_stop_reason()` は `None` を返します。

## 便利なコンストラクタ

`LaurusError` はカスタム実装でエラーを作成するためのファクトリメソッドを提供しています。

| メソッド | 作成されるバリアント |
| :--- | :--- |
| `LaurusError::index(msg)` | `Index` バリアント |
| `LaurusError::schema(msg)` | `Schema` バリアント |
| `LaurusError::analysis(msg)` | `Analysis` バリアント |
| `LaurusError::query(msg)` | `Query` バリアント |
| `LaurusError::storage(msg)` | `Storage` バリアント |
| `LaurusError::field(msg)` | `Field` バリアント |
| `LaurusError::other(msg)` | `Other` バリアント |
| `LaurusError::cancelled(msg)` | `OperationCancelled` バリアント |
| `LaurusError::deadline_exceeded(msg)` | `DeadlineExceeded` バリアント |
| `LaurusError::invalid_argument(msg)` | `InvalidArgument` バリアント |
| `LaurusError::writes_stopped(msg)` | `WritesStopped` バリアント |
| `LaurusError::invalid_config(msg)` | "Invalid configuration" プレフィックス付き `Other` |
| `LaurusError::not_found(msg)` | "Not found" プレフィックス付き `Other` |
| `LaurusError::timeout(msg)` | "Timeout" プレフィックス付き `Other` |

これらはカスタム [Analyzer、Embedder、またはStorage](extensibility.md) トレイトを実装する際に有用です。

```rust
use laurus::{LaurusError, Result};

fn validate_dimension(dim: usize) -> Result<()> {
    if dim == 0 {
        return Err(LaurusError::invalid_argument("dimension must be > 0"));
    }
    Ok(())
}
```

## 自動変換

`LaurusError` は一般的なエラー型に対して `From` を実装しているため、`?` で自動変換されます。

| ソース型 | ターゲットバリアント |
| :--- | :--- |
| `std::io::Error` | `LaurusError::Io` |
| `serde_json::Error` | `LaurusError::Json` |
| `anyhow::Error` | `LaurusError::Anyhow` |

## 次のステップ

- [拡張性](extensibility.md) -- 適切なエラーハンドリングでカスタムトレイトを実装
- [APIリファレンス](api_reference.md) -- 完全なメソッドシグネチャと戻り値の型

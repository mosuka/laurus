# Error Handling

Laurus uses a unified error type for all operations. Understanding the error system helps you write robust applications that handle failures gracefully.

## LaurusError

All Laurus operations return `Result<T>`, which is an alias for `std::result::Result<T, LaurusError>`.

`LaurusError` is an enum with variants for each category of failure:

| Variant | Description | Common Causes |
| :--- | :--- | :--- |
| `Io` | I/O errors | File not found, permission denied, disk full |
| `Index` | Index operation errors | Corrupt index, segment read failure |
| `Schema` | Schema-related errors | Unknown field name, type mismatch |
| `Analysis` | Text analysis errors | Tokenizer failure, a Lindera dictionary that cannot be loaded |
| `Query` | Query parsing/execution errors | Malformed Query DSL, a phrase or span query on a field without positions |
| `Storage` | Storage backend errors | Failed to open storage, write failure |
| `Field` | Field definition errors | Invalid field options, duplicate field name |
| `InvalidArgument` | The caller passed an invalid argument | Unknown field in a DSL query, a lexical query or a `filter_query` (or a vector field in the latter two), wrong value type in a document, out-of-range value, an analyzer that is not defined or has a wrong setting (such as a malformed regular expression) |
| `BenchmarkFailed` | Benchmark errors | Benchmark execution failure |
| `ThreadJoinError` | Thread join errors | Panic in a worker thread |
| `Json` | JSON serialization errors | Malformed document JSON |
| `Anyhow` | Wrapped anyhow errors | Errors from third-party crates via `anyhow` |
| `InvalidOperation` | Invalid operation | Searching before commit, double close |
| `ResourceExhausted` | Resource limits exceeded | Out of memory, too many open files |
| `SerializationError` | Binary serialization errors | Corrupt data on disk |
| `IncompatibleFormat` | An on-disk format this build cannot read | A WAL whose version this build does not know, which a newer build wrote (the open fails; open the index with that build); a vector segment from before quantization headers |
| `OperationCancelled` | Operation was cancelled | A search or suggest whose `CancelFlag` was raised (Issue #1965), user cancellation |
| `DeadlineExceeded` | A search or suggest ran past its time limit | The time limit of `Engine::search_with`'s `Interrupt`, a lexical `timeout_ms`, or a server's `search_timeout_ms`; the message names the limit (Issue #1965). A search that sets `allow_partial_results` returns a response marked `partial` instead (Issue #1980) |
| `WritesStopped` | The engine stopped accepting writes | An earlier write failed at or after its WAL append (an I/O error, disk full), or panicked before it finished; reopen the index |
| `NotImplemented` | Feature not available | Unimplemented operation |
| `Other` | Generic errors | Timeout, invalid config, not found |

## Basic Error Handling

### Using the `?` Operator

The simplest approach — propagate errors to the caller:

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

### Matching on Error Variants

When you need different behavior for different error types:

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

### Checking Error Types with `downcast`

Since `LaurusError` implements `std::error::Error`, you can use standard error handling patterns:

```rust
use laurus::LaurusError;

fn is_retriable(error: &LaurusError) -> bool {
    matches!(error, LaurusError::Io(_) | LaurusError::ResourceExhausted(_))
}
```

### Printing Errors

`Display` (`{}`) is the whole message of a `LaurusError`. The variants that hold another error (`Io`, `Json`, `Anyhow`, and `BatchIngest` and `BatchSearch`, which a failed batch returns) include it, and `Anyhow` includes all its causes. So `std::error::Error::source` is `None` for every variant, and an error printed with its chain, such as `{:#}` or `{:?}` of an `anyhow::Error`, names the error it holds once (Issue #1726).

To get at the error a variant holds, match the variant:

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

## Common Error Scenarios

### Schema Mismatch

Adding a document with fields that don't match the schema:

```rust
// Schema has "title" (Text) and "year" (Integer)
let doc = Document::builder()
    .add_text("title", "Hello")
    .add_text("unknown_field", "this field is not in schema")
    .build();

// Fields not in the schema are silently ignored during indexing.
// No error is raised — only schema-defined fields are processed.
```

### Query Parsing Errors

Invalid Query DSL syntax returns a `Query` error:

```rust
use laurus::LaurusError;

let parser = engine.unified_query_parser()?;
match parser.parse("title:\"unclosed phrase").await {
    Ok(request) => { /* ... */ }
    Err(LaurusError::Query(msg)) => {
        // msg contains details about the parse failure
        eprintln!("Bad query: {}", msg);
    }
    Err(e) => { /* other errors */ }
}
```

### Storage I/O Errors

File-based storage may encounter I/O errors:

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
    Err(e) => { /* other errors */ }
}
```

### Writes Stopped

A write that fails at or after its WAL append (for example on an I/O error) returns its own error and stops the engine from accepting writes, and so does a call that panics before its write finished applying: every later write, commit and schema change fails with `WritesStopped` until the index is reopened, which replays the WAL and applies the failed write whole if its record reached the WAL in full, or not at all (see [Failed Writes](persistence.md#failed-writes)). Searches keep working meanwhile. Cancelling a call (dropping its future) does not stop writes: each document's write is either cancelled before its WAL append, which leaves nothing behind, or finished, and a cancelled batch keeps the documents it already wrote.

```rust
match engine.put_document("doc-1", doc).await {
    Ok(()) => {}
    Err(LaurusError::WritesStopped(reason)) => {
        // An earlier write stopped writes: fix the cause, then reopen the index.
        eprintln!("Writes stopped: {reason}");
    }
    Err(e) => match engine.write_stop_reason() {
        // This write failed at or after its WAL append; reopening the index
        // applies it if its record reached the WAL in full.
        Some(reason) => eprintln!("Write failed at or after its WAL append: {reason}"),
        // This write changed nothing.
        None => eprintln!("Write rejected: {e}"),
    },
}
```

### Unsaved Schema

When a schema change, also one that a `Dynamic` put makes, cannot save the changed field through the schema-persist hook, it returns the hook's error, in `laurus-server` and `laurus-cli` that of writing `schema.toml`. Until the schema is saved, every put, `add_field` and `commit()` of the same engine tries again first, and returns that error, without writing anything, if it fails (see [Adding a Field](../concepts/schema_and_fields.md#adding-a-field)). Writes are not stopped as above: fix the cause, and send the put or the commit again, without reopening the index. `Engine::write_stop_reason()` returns `None` meanwhile.

## Convenience Constructors

`LaurusError` provides factory methods for creating errors in custom implementations:

| Method | Creates |
| :--- | :--- |
| `LaurusError::index(msg)` | `Index` variant |
| `LaurusError::schema(msg)` | `Schema` variant |
| `LaurusError::analysis(msg)` | `Analysis` variant |
| `LaurusError::query(msg)` | `Query` variant |
| `LaurusError::storage(msg)` | `Storage` variant |
| `LaurusError::field(msg)` | `Field` variant |
| `LaurusError::other(msg)` | `Other` variant |
| `LaurusError::cancelled(msg)` | `OperationCancelled` variant |
| `LaurusError::deadline_exceeded(msg)` | `DeadlineExceeded` variant |
| `LaurusError::invalid_argument(msg)` | `InvalidArgument` variant |
| `LaurusError::writes_stopped(msg)` | `WritesStopped` variant |
| `LaurusError::invalid_config(msg)` | `Other` with "Invalid configuration" prefix |
| `LaurusError::not_found(msg)` | `Other` with "Not found" prefix |
| `LaurusError::timeout(msg)` | `Other` with "Timeout" prefix |

These are useful when implementing custom [Analyzer, Embedder, or Storage](extensibility.md) traits:

```rust
use laurus::{LaurusError, Result};

fn validate_dimension(dim: usize) -> Result<()> {
    if dim == 0 {
        return Err(LaurusError::invalid_argument("dimension must be > 0"));
    }
    Ok(())
}
```

## Automatic Conversions

`LaurusError` implements `From` for common error types, so they convert automatically with `?`:

| Source Type | Target Variant |
| :--- | :--- |
| `std::io::Error` | `LaurusError::Io` |
| `serde_json::Error` | `LaurusError::Json` |
| `anyhow::Error` | `LaurusError::Anyhow` |

## Next Steps

- [Extensibility](extensibility.md) — implement custom traits with proper error handling
- [API Reference](api_reference.md) — full method signatures and return types

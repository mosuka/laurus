# Storage

Laurus uses a pluggable storage layer that abstracts how and where index data is persisted. All components — lexical index, vector index, and document log — share a single storage backend.

## The Storage Trait

All backends implement the `Storage` trait:

```rust
pub trait Storage: Send + Sync + Debug {
    fn loading_mode(&self) -> LoadingMode;
    fn open_input(&self, name: &str) -> Result<Box<dyn StorageInput>>;
    fn create_output(&self, name: &str) -> Result<Box<dyn StorageOutput>>;
    fn file_exists(&self, name: &str) -> bool;
    fn try_file_exists(&self, name: &str) -> Result<bool>;
    fn delete_file(&self, name: &str) -> Result<()>;
    fn list_files(&self) -> Result<Vec<String>>;
    fn file_size(&self, name: &str) -> Result<u64>;
    // ... additional methods
}
```

This interface is file-oriented: all data (index segments, metadata, WAL entries, documents) is stored as named files accessed through streaming `StorageInput` / `StorageOutput` handles.

`file_exists` can answer `false` also when the backend cannot tell, such as for a file whose metadata cannot be read. Where the index asks whether a file exists before acting on its absence, for example before reading a segment part as empty or creating an index, it asks `try_file_exists`, which returns that as an error. Such a file that is there but cannot be checked then fails the open or the read, rather than being taken as missing ([#1907](https://github.com/mosuka/laurus/issues/1907)). A listing of the storage likewise reports a directory it cannot list and a symbolic link whose target it cannot look up, and a read of a manifest reports a manifest that cannot be checked or opened, rather than leaving them out ([#1914](https://github.com/mosuka/laurus/issues/1914)). What cannot be a file the index wrote, such as a dangling symlink or a name that is not UTF-8, is still left out of a listing.

## Storage Backends

### MemoryStorage

All data lives in memory. Fast and simple, but not durable.

```rust
use std::sync::Arc;
use laurus::Storage;
use laurus::storage::memory::MemoryStorage;

let storage: Arc<dyn Storage> = Arc::new(
    MemoryStorage::new(Default::default())
);
```

| Property | Value |
| :--- | :--- |
| Durability | None (data lost on process exit) |
| Speed | Fastest |
| Use case | Testing, prototyping, ephemeral data |

### FileStorage

Standard file-system based persistence. Each key maps to a file on disk.

```rust
use std::sync::Arc;
use laurus::Storage;
use laurus::storage::file::{FileStorage, FileStorageConfig};

let config = FileStorageConfig::new("/tmp/laurus-data");
let storage: Arc<dyn Storage> = Arc::new(FileStorage::new("/tmp/laurus-data", config)?);
```

| Property | Value |
| :--- | :--- |
| Durability | Full (persisted to disk) |
| Speed | Moderate (disk I/O) |
| Use case | General production use |

When the directory does not exist, `FileStorage::new` creates it and any
missing parent. On Unix, it syncs each directory it creates into the
directory that holds it, so the storage root survives a crash once `new`
returns ([#1587](https://github.com/mosuka/laurus/issues/1587)). It
therefore fails when it cannot open such a parent, for example one with
write but no read permission. Opening an existing directory syncs nothing.

A file's contents are synced when its output is closed, and its name
survives a crash once the directory that holds it is synced. `sync()` syncs
only the directories whose entries changed since the last successful sync:
a file created, renamed or deleted there, or a directory created in it
([#1696](https://github.com/mosuka/laurus/issues/1696)). The first `sync()`
after `new` syncs every directory under the root, for what an earlier
process left unsynced. This relies on every change under the root going
through the one `FileStorage`, which an engine shares between its
components. The first `sync()` does not go into a directory below the root
that it cannot list for lack of permission, unless the storage changed
something in it or under it since `new`
([#1920](https://github.com/mosuka/laurus/issues/1920)). It syncs that
directory if it can, which Windows may allow, and otherwise leaves it out,
with a warning either way. Such a directory, for example the `lost+found`
of a mount point used as the root, no longer stops every write. A
directory of the index that cannot be listed still fails the open of the
store that lists it, and one that the storage changed still fails the
sync.

### FileStorage with Memory Mapping

`FileStorage` supports memory-mapped file access via the `use_mmap`
configuration flag. When enabled, the OS manages paging between memory
and disk; the lexical posting decoder (Issue #504) takes a zero-copy
path through `StorageInput::as_slice`, handing PFOR-bit-packed blocks
directly to `bitpacking::decompress*` instead of allocating an
intermediate `Vec<u8>` and copying through `Read`. A lexical segment's
term dictionary reads its mapped `.dict` in place too, instead of
copying the file into the heap
([#550](https://github.com/mosuka/laurus/issues/550)).

**Default is `true` on every platform:** Unix (Linux / macOS / *BSD)
as of Issue #504 and Windows as of Issue #508. Set the
`LAURUS_NO_MMAP=1` environment variable when constructing the config
(via `FileStorageConfig::new`) to fall back to buffered file I/O for
debug sessions or hosts where mmap misbehaves.

Windows refuses to truncate a file while it is memory-mapped
(`ERROR_USER_MAPPED_FILE`, os error 1224). `FileStorage` therefore drops
its cached mapping of a file before it truncates, deletes or renames
that file, and every file a reader may keep mapped is written under a
temporary name and renamed into place rather than truncated. The vector
readers under `Lazy` loading keep their segment files mapped while they
live, and a merge or the rebuild of a field deletes those files
meanwhile ([#1488](https://github.com/mosuka/laurus/issues/1488)). On
NTFS, deleting a mapped file and renaming another file onto its name
succeed, and the reader keeps reading the old contents until it is
dropped. Filesystems without NTFS's POSIX-style deletion, such as FAT,
exFAT and network shares, have not been verified. A lexical term
dictionary keeps its segment's `.dict` mapped too
([#550](https://github.com/mosuka/laurus/issues/550)). The files of a
lexical segment that a merge replaced stay until the last reader the
index built over the segment, and the last term dictionary taken from
one, are dropped. A lexical reader opened on its own, outside the
index, holds no such claim on the files, and relies on the deletion
semantics above, as the vector readers do.

```rust
use std::sync::Arc;
use laurus::Storage;
use laurus::storage::file::{FileStorage, FileStorageConfig};

// mmap is on by default on every platform unless LAURUS_NO_MMAP=1
// is set.
let config = FileStorageConfig::new("/tmp/laurus-data");
let storage: Arc<dyn Storage> = Arc::new(FileStorage::new("/tmp/laurus-data", config)?);

// Explicit opt-out without touching the env var (works on any OS).
let mut buffered_config = FileStorageConfig::new("/tmp/laurus-data");
buffered_config.use_mmap = false;

// Explicit opt-in, even when LAURUS_NO_MMAP=1 is set (works on any OS).
let mut mmap_config = FileStorageConfig::new("/tmp/laurus-data");
mmap_config.use_mmap = true;
```

| Property | Value |
| :--- | :--- |
| Durability | Full (persisted to disk) |
| Speed | Fast (OS-managed memory mapping; zero-copy posting decode) |
| Use case | Default for any production-scale workload |

## StorageFactory

You can also create storage via configuration:

```rust
use laurus::storage::{StorageConfig, StorageFactory};
use laurus::storage::memory::MemoryStorageConfig;

let storage = StorageFactory::create(
    StorageConfig::Memory(MemoryStorageConfig::default())
)?;
```

## PrefixedStorage

The engine uses `PrefixedStorage` to isolate components within a single storage backend:

```mermaid
graph TB
    E["Engine"]
    E --> P1["PrefixedStorage\nprefix = 'lexical/'"]
    E --> P2["PrefixedStorage\nprefix = 'vector/'"]
    E --> P3["PrefixedStorage\nprefix = 'documents/'"]
    P1 --> S["Storage Backend"]
    P2 --> S
    P3 --> S
```

When the lexical store writes a key `segments/seg-001.dict`, it is actually stored as `lexical/segments/seg-001.dict` in the underlying backend. This ensures no key collisions between components.

You do not need to create `PrefixedStorage` yourself — the `EngineBuilder` handles this automatically.

## ColumnStorage

In addition to the primary storage backends, Laurus provides a `ColumnStorage` layer for fast field-level access. This is used internally for operations like faceting, sorting, and aggregation, where accessing individual field values without deserializing entire documents is important.

### ColumnValue

`ColumnValue` represents a single stored column value:

| Variant | Description |
| :--- | :--- |
| `String(String)` | UTF-8 text |
| `I32(i32)` | 32-bit signed integer |
| `I64(i64)` | 64-bit signed integer |
| `U32(u32)` | 32-bit unsigned integer |
| `U64(u64)` | 64-bit unsigned integer |
| `F32(f32)` | 32-bit floating point |
| `F64(f64)` | 64-bit floating point |
| `Bool(bool)` | Boolean |
| `DateTime(i64)` | Unix timestamp (seconds) |
| `Null` | Absent value |

ColumnStorage is managed internally by the Engine -- you do not need to interact with it directly.

## Choosing a Backend

| Factor | MemoryStorage | FileStorage | FileStorage (mmap) |
| :--- | :--- | :--- | :--- |
| **Durability** | None | Full | Full |
| **Read speed** | Fastest | Moderate | Fast |
| **Write speed** | Fastest | Moderate | Moderate |
| **Memory usage** | Proportional to data size | Low | OS-managed |
| **Max data size** | Limited by RAM | Limited by disk | Limited by disk + address space |
| **Best for** | Tests, small datasets | General use | Large read-heavy datasets |

### Recommendations

- **Development / Testing**: Use `MemoryStorage` for fast iteration without file cleanup
- **Production (general)**: Use `FileStorage` for reliable persistence
- **Production (large scale)**: Use `FileStorage` with `use_mmap = true` when you have large indexes and want to leverage OS page cache

## Next Steps

- Learn how the lexical index works: [Lexical Indexing](indexing/lexical_indexing.md)
- Learn how the vector index works: [Vector Indexing](indexing/vector_indexing.md)

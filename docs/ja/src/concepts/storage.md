# ストレージ

Laurus はプラガブルなストレージレイヤーを使用し、インデックスデータの永続化方法と保存場所を抽象化します。すべてのコンポーネント（Lexical インデックス、Vector インデックス、ドキュメントログ）は単一のストレージバックエンドを共有します。

## Storage トレイト

すべてのバックエンドは `Storage` トレイトを実装します。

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

このインターフェースはファイル指向です。すべてのデータ（インデックスセグメント、メタデータ、WAL エントリ、ドキュメント）は名前付きファイルとして保存され、ストリーミング `StorageInput` / `StorageOutput` ハンドルを通じてアクセスされます。

`file_exists` は、メタデータを読めないファイルのように、バックエンドが確かめられないときも `false` を返すことがあります。インデックスは、ファイルが無いことを理由に何かをする前に在るかを確かめる箇所（セグメントの部品を空として読む前、インデックスを作る前、など）では `try_file_exists` を使い、確かめられないことをエラーとして受け取ります。そのため、そうした箇所で在るのに確かめられないファイルは、無いものとして扱われず、開くときか読むときのエラーになります（[#1907](https://github.com/mosuka/laurus/issues/1907)）。ストレージの一覧も、一覧できないディレクトリと、先を確かめられないシンボリックリンクを、外さずにエラーにします。manifest の読み込みも、在るかを確かめられない manifest と開けない manifest をエラーにします（[#1914](https://github.com/mosuka/laurus/issues/1914)）。ぶら下がったシンボリックリンクや UTF-8 でない名前のように、インデックスが書いたファイルではありえないものは、今も一覧から外します。

## ストレージバックエンド

### MemoryStorage

すべてのデータがメモリ上に保持されます。高速でシンプルですが、耐久性はありません。

```rust
use std::sync::Arc;
use laurus::Storage;
use laurus::storage::memory::MemoryStorage;

let storage: Arc<dyn Storage> = Arc::new(
    MemoryStorage::new(Default::default())
);
```

| プロパティ | 値 |
| :--- | :--- |
| 耐久性 | なし（プロセス終了時にデータ消失） |
| 速度 | 最速 |
| ユースケース | テスト、プロトタイピング、一時的なデータ |

### FileStorage

標準的なファイルシステムベースの永続化です。各キーがディスク上のファイルにマッピングされます。

```rust
use std::sync::Arc;
use laurus::Storage;
use laurus::storage::file::{FileStorage, FileStorageConfig};

let config = FileStorageConfig::new("/tmp/laurus-data");
let storage: Arc<dyn Storage> = Arc::new(FileStorage::new("/tmp/laurus-data", config)?);
```

| プロパティ | 値 |
| :--- | :--- |
| 耐久性 | 完全（ディスクに永続化） |
| 速度 | 中程度（ディスク I/O） |
| ユースケース | 一般的な本番利用 |

ディレクトリが存在しない場合、`FileStorage::new` はそのディレクトリと、
存在しない親ディレクトリを作成します。Unix では、作成した各ディレクトリを、
それを含むディレクトリに sync するので、`new` が返った時点でストレージの
ルートはクラッシュ後も残ります（[#1587](https://github.com/mosuka/laurus/issues/1587)）。
そのため、そうした親ディレクトリを開けない場合（書き込みはできるが読み取りは
できないディレクトリなど）は失敗します。既存のディレクトリを開くときは何も
sync しません。

ファイルの中身は出力を閉じるときに sync され、ファイルの名前は、それを含む
ディレクトリが sync された時点でクラッシュ後も残ります。`sync()` は、前に成功した
sync の後に中身が変わったディレクトリだけを sync します。中身が変わるのは、そこで
ファイルを作る・名前を変える・消すとき、またはそこにディレクトリを作るときです
（[#1696](https://github.com/mosuka/laurus/issues/1696)）。`new` の後の最初の
`sync()` は、前のプロセスが sync せずに残した分のために、ルートの下のすべての
ディレクトリを sync します。これは、ルートの下の変更がすべて 1 つの `FileStorage`
を通ることを前提にしています。engine は、その `FileStorage` を部品の間で共有します。
ただし最初の `sync()` は、ルートより下で、権限が無くて一覧できないディレクトリの
中へは入りません。`new` の後にストレージがその中か下を変えていれば、この扱いには
しません（[#1920](https://github.com/mosuka/laurus/issues/1920)）。そうした
ディレクトリ自身は、sync できれば sync し（Windows では一覧できなくても sync
できることがあります）、できなければ外します。どちらの場合も警告を出します。
ルートにしたマウントポイントの `lost+found` のようなディレクトリで、
書き込みがすべて止まることはなくなりました。一覧できない index のディレクトリは、
それを一覧する store を開くときに今もエラーになり、ストレージが変えたディレクトリは
今も sync のエラーになります。

### メモリマッピング付き FileStorage

`FileStorage` は `use_mmap` 設定フラグによるメモリマップドファイル
アクセスをサポートします。有効にすると OS がメモリとディスク間の
ページングを管理し、レキシカルの posting デコーダ (Issue #504) は
`StorageInput::as_slice` 経由の zero-copy パスを取り、PFOR
ビットパック済みブロックを `bitpacking::decompress*` に直接渡します
（`Read` 経由の `Vec<u8>` 確保とコピーを省略）。レキシカルの
セグメントの Term Dictionary も、マップした `.dict` をヒープへコピー
せずにその場で読みます
（[#550](https://github.com/mosuka/laurus/issues/550)）。

**デフォルトはすべてのプラットフォームで `true`:** Unix (Linux /
macOS / *BSD) は Issue #504 以降、Windows は Issue #508 以降です。
デバッグセッションや mmap が機能しないホストでバッファード I/O に
切り替えるには、`FileStorageConfig::new` 呼び出し時に
`LAURUS_NO_MMAP=1` 環境変数を設定します。

Windows は、メモリマップされているファイルの truncate を許可しません
(`ERROR_USER_MAPPED_FILE`、os error 1224)。そのため `FileStorage` は、
ファイルを truncate・削除・リネームする前に、そのファイルについて
自身がキャッシュしているマップを破棄します。また、reader がマップした
ままにしうるファイルは、truncate せずに一時的な名前で書いてから
リネームします。`Lazy` で読むベクトルの reader は、生きている間
セグメントファイルをマップしたままにし、マージやフィールドの作り直しは
その間にそのファイルを削除します
（[#1488](https://github.com/mosuka/laurus/issues/1488)）。NTFS では、
マップされているファイルの削除と、別のファイルをその名前へリネーム
することは成功し、reader は捨てられるまで古い内容を読み続けます。
NTFS のような POSIX 風の削除を持たないファイルシステム（FAT、exFAT、
ネットワーク共有など）は確かめていません。レキシカルの Term Dictionary
もセグメントの `.dict` をマップしたままにします
（[#550](https://github.com/mosuka/laurus/issues/550)）。マージが
置き換えたレキシカルのセグメントのファイルは、インデックスがその
セグメントについて作った最後の reader と、そこから取り出した最後の
Term Dictionary が捨てられるまで残ります。インデックスの外で単独に
開いたレキシカルの reader は、ファイルをこのように押さえないので、
ベクトルの reader と同じく、上に書いた削除の振る舞いに頼ります。

```rust
use std::sync::Arc;
use laurus::Storage;
use laurus::storage::file::{FileStorage, FileStorageConfig};

// mmap はすべてのプラットフォームでデフォルトで有効。LAURUS_NO_MMAP=1
// を設定したときだけ無効。
let config = FileStorageConfig::new("/tmp/laurus-data");
let storage: Arc<dyn Storage> = Arc::new(FileStorage::new("/tmp/laurus-data", config)?);

// 環境変数に触れずに明示的にオプトアウト（OS 不問）。
let mut buffered_config = FileStorageConfig::new("/tmp/laurus-data");
buffered_config.use_mmap = false;

// 明示的にオプトイン。LAURUS_NO_MMAP=1 を設定していても有効（OS 不問）。
let mut mmap_config = FileStorageConfig::new("/tmp/laurus-data");
mmap_config.use_mmap = true;
```

| プロパティ | 値 |
| :--- | :--- |
| 耐久性 | 完全（ディスクに永続化） |
| 速度 | 高速（OS 管理のメモリマッピング、zero-copy posting デコード） |
| ユースケース | プロダクション規模ワークロードのデフォルト |

## StorageFactory

設定を使用してストレージを作成することもできます。

```rust
use laurus::storage::{StorageConfig, StorageFactory};
use laurus::storage::memory::MemoryStorageConfig;

let storage = StorageFactory::create(
    StorageConfig::Memory(MemoryStorageConfig::default())
)?;
```

## PrefixedStorage

Engine は `PrefixedStorage` を使用して、単一のストレージバックエンド内でコンポーネントを分離します。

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

Lexical ストアがキー `segments/seg-001.dict` を書き込む場合、実際には基盤バックエンドでは `lexical/segments/seg-001.dict` として保存されます。これにより、コンポーネント間のキー衝突が防止されます。

`PrefixedStorage` を自分で作成する必要はありません。`EngineBuilder` が自動的に処理します。

## ColumnStorage

主要なストレージバックエンドに加えて、Laurus はフィールドレベルの高速アクセスのための `ColumnStorage` レイヤーを提供します。これはファセッティング、ソート、集計などの操作で内部的に使用され、ドキュメント全体をデシリアライズせずに個々のフィールド値にアクセスすることが重要な場合に利用されます。

### ColumnValue

`ColumnValue` は単一の格納されたカラム値を表します。

| バリアント | 説明 |
| :--- | :--- |
| `String(String)` | UTF-8 テキスト |
| `I32(i32)` | 32 ビット符号付き整数 |
| `I64(i64)` | 64 ビット符号付き整数 |
| `U32(u32)` | 32 ビット符号なし整数 |
| `U64(u64)` | 64 ビット符号なし整数 |
| `F32(f32)` | 32 ビット浮動小数点数 |
| `F64(f64)` | 64 ビット浮動小数点数 |
| `Bool(bool)` | ブール値 |
| `DateTime(i64)` | Unix タイムスタンプ（秒） |
| `Null` | 値なし |

ColumnStorage は Engine が内部的に管理するため、直接操作する必要はありません。

## バックエンドの選択

| 要因 | MemoryStorage | FileStorage | FileStorage (mmap) |
| :--- | :--- | :--- | :--- |
| **耐久性** | なし | 完全 | 完全 |
| **読み取り速度** | 最速 | 中程度 | 高速 |
| **書き込み速度** | 最速 | 中程度 | 中程度 |
| **メモリ使用量** | データサイズに比例 | 少ない | OS 管理 |
| **最大データサイズ** | RAM による制限 | ディスクによる制限 | ディスク + アドレス空間による制限 |
| **最適な用途** | テスト、小規模データセット | 一般的な利用 | 大規模な読み取り負荷の高いデータセット |

### 推奨事項

- **開発 / テスト**: ファイルクリーンアップなしで高速に反復するために `MemoryStorage` を使用
- **本番（一般）**: 信頼性の高い永続化のために `FileStorage` を使用
- **本番（大規模）**: 大規模なインデックスがあり OS のページキャッシュを活用したい場合は `FileStorage` の `use_mmap = true` を使用

## 次のステップ

- Lexical インデックスの仕組みを学ぶ: [Lexical インデクシング](indexing/lexical_indexing.md)
- Vector インデックスの仕組みを学ぶ: [Vector インデクシング](indexing/vector_indexing.md)

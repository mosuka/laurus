# API リファレンス

## 整数の引数

件数・大きさ・位置・距離を表す整数の引数と options の欄（`limit`、`offset`、`k`、`dimension`、`m`、`groupSize`、トークンの `position` など）は、0 から 4294967295 までの整数を受け付けます。それ以外の値（負の数、小数、`NaN`、`Infinity`、4294967295 を超える数）を渡すと、メソッドと引数の名前を含むエラーを投げます。Promise を返すメソッドは、そのエラーで reject します（Issue #1612）。laurus-wasm のほかのエラーと同じく、エラーは文字列です。

```text
Schema.addHnswField: m must be an integer from 0 to 4294967295, got -1
Index.search: highlight.fragmentSize must be an integer from 0 to 4294967295, got 1.5
```

以前は、引数がエラーにならずに別の数に変わっていました（`-1` は 4294967295、`1.5` は 1、4294967296 は 0）。`highlight`・`rescore`・`groupBy` のオブジェクトの欄と、`SynonymGraphFilter.apply` に渡すトークンの欄は以前から拒んでいましたが、メッセージに欄の名前が入っていませんでした。範囲内の整数の扱いは変わらず、エンジンの検査（`dimension` は 0 より大きい、など）もこれまでどおり行われます。`WalSyncPolicy.group` の `maxIntervalMs` はミリ秒の数値で、この規則の対象ではありません。[WAL 同期ポリシー / 永続性](#wal-同期ポリシー--永続性)を参照してください。

## オブジェクトの引数

文書、options オブジェクト（`highlight`・`rescore`・`groupBy`・`fusion`・`spellCorrection`・`sortBy`・`distance`、`suggest` と `suggestPhrase` の options）、アナライザーの定義、`addEmbedder` の設定は、どの深さでも、オブジェクト自身の列挙できるキーだけを読みます。`Object.entries` が並べるキーで、Node.js バインディングとも同じです（Issue #2014、#2016）。prototype やクラスの getter から継承しただけのキーは、読みも拒否もしません。HTTP ゲートウェイには、そうしたキーが届かないのと同じです。値の読み方はこれまでどおりで、`NaN` も検査まで届き、列を受ける位置には `Set` のような iterable も渡せます。

```javascript
// prototype の `extra` は拒否されず、prototype の `numSug` は読まれない。
await index.suggest("body", "serch", Object.assign(Object.create({ extra: 1, numSug: 3 }), { maxEdits: 1 }));
```

以前は、options オブジェクトと `addEmbedder` の設定は、宣言しているキーを prototype からも読み、prototype の無い設定は拒否し（`Embedder config must be an object`）、設定のキーを持つ関数を設定として受けていました。関数は、今は拒否します。地理のクエリの頂点と、`SynonymGraphFilter.apply` が受け取るトークンは、これまでどおり、宣言したキーを継承したものも含めて読みます。

## モジュール関数

### `version()`

laurus-wasm のビルドバージョン文字列（例: `"0.12.1"`）を返します。
laurus の状態を OPFS に永続化するアプリケーションは、この値を
スタンプとして保存しておくことで、オンディスクフォーマットが
変わった可能性のある別ビルド由来の状態を検出できます（デモの
サンプルが実際にこの方式を使っています）。

## Index

検索インデックスの作成・クエリを行うメインエントリポイントです。

### 静的メソッド

`Index.create` と `Index.open` は、渡されたオブジェクトを複製して使います。同じ
`Schema`・ポリシー・上限を、何度でも渡せます。失敗した呼び出しに渡したものも、
もう一度渡せます。呼び出しの後でオブジェクトを変えても、インデックスは変わり
ません。クラスの違う値や、`free()` で解放したオブジェクトを渡すと、
`Index.create: schema must be a Schema that has not been freed` のようなエラーで
Promise が reject されます。以前は、1 つのオブジェクトを一度しか渡せず、もう一度
渡すと、エラーにならずに、省略したものとして扱われていました（Issue #2115）。

#### `Index.create(schema?, walSyncPolicy?, commitPolicy?, queryCacheLimits?)`

新しいインメモリ（一時）インデックスを作成します。

- **引数:**
  - `schema` (Schema, 省略可) -- スキーマ定義。省略時は空のスキーマが使用されます
  - `walSyncPolicy` (WalSyncPolicy, 省略可) -- WAL の永続性ポリシー。省略すると
    デフォルトのレコードごとの同期を使用します。
    [WAL 同期ポリシー / 永続性](#wal-同期ポリシー--永続性)を参照してください。
  - `commitPolicy` (CommitPolicy, 省略可) -- 自動コミットポリシー。省略すると
    デフォルト（manual: 呼び出し側がコミットを駆動）を使用します。
    [コミットポリシー / 自動コミット](#コミットポリシー--自動コミット)を参照してください。
  - `queryCacheLimits` (QueryCacheLimits, 省略可) -- クエリのキャッシュが使う
    メモリの上限。省略するとデフォルトを使用します。
    [クエリのキャッシュの上限](#クエリのキャッシュの上限)を参照してください。
- **戻り値:** `Promise<Index>`

#### `Index.open(name, schema?, walSyncPolicy?, commitPolicy?, queryCacheLimits?)`

OPFS で永続化されたインデックスを開くか、新規作成します。

- **引数:**
  - `name` (string) -- インデックス名（OPFS サブディレクトリ）
  - `schema` (Schema, 省略可) -- スキーマ定義、およびそのセッションで必要な
    embedder コールバック・ランタイムアナライザー。インデックスを初めて作成する
    とき、またはスキーマ永続化に対応する前に永続化されたインデックスを開くとき
    （後述）は**必須**。それ以降は**省略可能**です — フィールドスキーマ部分は
    インデックスのデータと一緒に永続化され、自動的に再読み込みされるためです。
    スキーマが既に永続化された状態で `schema` を渡した場合、そのフィールド定義
    は無視され永続化済みのものが使われます。embedder コールバック・ランタイム
    アナライザーだけは永続化できないため、必要なセッションでは毎回渡す必要が
    あります
  - `walSyncPolicy` (WalSyncPolicy, 省略可) -- WAL の永続性ポリシー。省略すると
    デフォルトのレコードごとの同期を使用します。
    [WAL 同期ポリシー / 永続性](#wal-同期ポリシー--永続性)を参照してください。
  - `commitPolicy` (CommitPolicy, 省略可) -- 自動コミットポリシー。省略すると
    デフォルト（manual: 呼び出し側がコミットを駆動）を使用します。
    [コミットポリシー / 自動コミット](#コミットポリシー--自動コミット)を参照してください。
  - `queryCacheLimits` (QueryCacheLimits, 省略可) -- クエリのキャッシュが使う
    メモリの上限。省略するとデフォルトを使用します。
    [クエリのキャッシュの上限](#クエリのキャッシュの上限)を参照してください。
- **戻り値:** `Promise<Index>`
- **例外:** この OPFS インデックスにスキーマ永続化対応前のデータが既に存在し、
  かつ一度きりの移行を完了するための `schema` が渡されなかった場合に発生します
  （スキーマはその場で永続化され、以降の再オープンには不要になります）。

### インスタンスメソッド

#### `putDocument(id, document)`

ドキュメントを置換（upsert）します。

- **引数:**
  - `id` (string) -- ドキュメント識別子
  - `document` (object) -- スキーマフィールドに対応するキーバリューペア
- **戻り値:** `Promise<void>`

#### `addDocument(id, document)`

ドキュメントバージョンを追加します（マルチバージョン RAG パターン）。

- **引数・戻り値:** `putDocument` と同じ

#### `putDocuments(docs)`

バッチ upsert。ペアをバッチ全体で WAL fsync 1 回で順に適用します。1 バッチ内で重複した ID はデデュープされます（最後が勝ち）。最初の不正エントリで fail-fast し、適用済みの prefix はロールバックされません（再試行は冪等）。

- **引数:**
  - `docs` (`Array<[string, object]>`) -- `[id, document]` ペアの配列
- **戻り値:** `Promise<void>`

#### `addDocuments(docs)`

バッチチャンク追記。`putDocuments` と同様ですが、繰り返した ID は別バージョンとして蓄積されます。

- **引数・戻り値:** `putDocuments` と同じ

#### `getDocuments(id)`

ドキュメントの全バージョンを取得します。

- **引数:** `id` (string)
- **戻り値:** `Promise<object[]>`

#### `deleteDocuments(id)`

ドキュメントの全バージョンを削除します。

- **引数:** `id` (string)
- **戻り値:** `Promise<void>`

#### `commit()`

書き込みをフラッシュし、変更を検索可能にします。
`Index.open()` で作成したインデックスの場合、OPFS にも自動永続化されます。

- **戻り値:** `Promise<void>`

#### `flushWal()`

インメモリエンジンの WAL に対して永続性バリアを強制します。wasm 固有の
注意点については [WAL 同期ポリシー / 永続性](#wal-同期ポリシー--永続性) を
参照してください — 特にこれは OPFS への永続化を**行いません**。永続的な
永続化には `commit()` を呼び出してください。

- **戻り値:** `Promise<void>`

#### `search(query, limit?, offset?, highlight?, rescore?, groupBy?, fusion?, trackTotalHits?, spellCorrection?, sortBy?, distance?)`

DSL 文字列クエリで検索します。

- **引数:**
  - `query` (string) -- クエリ DSL（例: `"title:hello"`）
  - `limit` (number, デフォルト 10)
  - `offset` (number, デフォルト 0)
  - `highlight` (`HighlightOptions`, 省略可) -- フィールドごとのハイライト済みフラグメントを要求する（Issue #1134）。詳細は下記の[ハイライト](#ハイライト)を参照。`rescore`、`groupBy`、`fusion` だけを使う場合は `undefined` を渡す
  - `rescore` (`RescoreOptions`, 省略可) -- 上位の結果を、MultiVector フィールドに対する late interaction で並べ替える（Issue #1351）。詳細は下記の [Late interaction による再採点](#late-interaction-による再採点)を参照
  - `groupBy` (`GroupByOptions`, 省略可) -- 結果をフィールドの値でグループ化する（Issue #1297）。詳細は下記の[検索結果のグループ化](#検索結果のグループ化)を参照
  - `fusion` (`FusionOptions`, 省略可) -- ハイブリッドのクエリが lexical と vector の結果を融合する方法を、RRF と WeightedSum から選ぶ（Issue #1554）。詳細は下記の[ハイブリッド検索の融合](#ハイブリッド検索の融合)を参照
  - `trackTotalHits` (number または boolean, 省略可) -- 総ヒット数をレスポンスの `totalHits` に入れるよう求める（Issue #1472）。詳細は下記の[総ヒット数](#総ヒット数)を参照
  - `spellCorrection` (object, 省略可) -- 検索で見つかる文書が少ないときにクエリのスペルを修正し、その結果をレスポンスの `spellCorrection` に入れる（Issue #1960）。詳細は下記の[スペル修正](#スペル修正)を参照
  - `sortBy` (`SortByOptions`, 省略可) -- 結果をフィールドの値か、ある点からの距離の順に並べる（Issue #2143）。詳細は下記の[並べ替えと距離](#並べ替えと距離)を参照
  - `distance` (`DistanceFromOptions`, 省略可) -- 各結果のある点からの距離を返す（Issue #2143）。詳細は下記の[並べ替えと距離](#並べ替えと距離)を参照
- **戻り値:** `Promise<SearchResponse>`

#### `searchTerm(field, term, limit?, offset?, highlight?)`

完全一致タームで検索します。

- **引数:**
  - `field` (string) -- フィールド名
  - `term` (string) -- 検索ターム
  - `limit`, `offset` (number, 省略可)
  - `highlight` (`HighlightOptions`, 省略可) -- `search` の `highlight` 引数と同じ
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

#### `searchDateTimeRange(field, min?, max?, limit?, offset?, highlight?)`

`DateTime` フィールドを両端を含む範囲で検索します（Issue #1179）。クエリクラスは JS に公開されていないため、これは `created_at:[2024-01-01 TO 2024-12-31]` のような DSL の範囲指定（`search()` でも使用可能）に対応する、クエリオブジェクト不要の検索メソッドです。

- **引数:**
  - `field` (string) -- DateTime フィールド名
  - `min`, `max` (string, 省略可) -- 両端を含む境界。省略（または `null`/`undefined`）でその側を開放。DSL の日時リテラルのいずれか: RFC 3339（`"2024-01-01T09:00:00+09:00"`、UTC に正規化）、オフセットなしの `"YYYY-MM-DDTHH:MM:SS[.fff]"`（UTC）、または `"YYYY-MM-DD"`（その日の 0 時 UTC）。`Date` は `date.toISOString()` で渡す
  - `limit`, `offset` (number, 省略可)
  - `highlight` (`HighlightOptions`, 省略可) -- `search` の `highlight` 引数と同じ
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）
- **例外:** 境界が認識できる日時リテラルでない場合、エラーで reject されます

#### ハイライト

`search`、`searchTerm`、`searchDateTimeRange` は省略可能な `highlight` 引数を受け付けます。以下の形の単純なオブジェクトです。

```typescript
interface HighlightOptions {
  fields: string[];
  fragmentSize?: number;
  maxFragments?: number;
  tag?: string;
  cssClass?: string;
  requireFieldMatch?: boolean;
}
```

必須なのは `fields` のみで、それ以外はエンジンの既定 `HighlightConfig`（タグ `"mark"`、約150文字のフラグメントを最大5件、`requireFieldMatch: true`）にフォールバックします。ハイライトは `search`/`searchTerm` に渡したクエリに従い、`stored: true` のテキストフィールドのみハイライト可能です — 保存されていない、テキスト型でない、またはマッチしなかったフィールドは結果の `highlights` オブジェクトに現れません。`highlight` を省略する（または `undefined` を渡す）と、すべての結果の `highlights` は空のままになります。

オブジェクトが受けないキーを渡すと、そのキーを名指しする例外になります（Issue #1969）。たとえば ``Index.search: unknown field `tagg` in highlight, expected one of `fields`, `fragmentSize`, `maxFragments`, `tag`, `cssClass`, `requireFieldMatch` `` です。以前は、このようなキーは無視されていました。値が `null` か `undefined` の未知のキーは、省いたものとして扱います。読むのはオブジェクト自身のキーだけです（[オブジェクトの引数](#オブジェクトの引数)を参照）。`rescore`、`groupBy`、`fusion` も、同じように未知のキーを断ります。

```js
const { results } = await index.search("body:rust", 10, 0, {
  fields: ["body"],
  tag: "em",
});
// results[0].highlights => { body: ["<em>Rust</em> is a systems programming language"] }
```

#### `searchVector(field, vector, limit?, offset?, rescore?, groupBy?, distance?)`

ベクトル類似度で検索します。

- **引数:**
  - `field` (string) -- ベクトルフィールド名
  - `vector` (number[]) -- クエリ埋め込みベクトル。成分はすべて有限で、32 ビットの浮動小数点数に収まる値でなければならず、それ以外では Promise がエラーメッセージで reject される（Issue #1573）。長さはフィールドの次元と同じでなければならず、違えば、インデックスの中身によらず Promise が reject される（Issue #1575）
  - `limit`, `offset` (number, 省略可)
  - `rescore` (`RescoreOptions`, 省略可) -- `search` の `rescore` 引数と同じ
  - `groupBy` (`GroupByOptions`, 省略可) -- `search` の `groupBy` 引数と同じ
  - `distance` (`DistanceFromOptions`, 省略可) -- `search` の `distance` 引数と同じ
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

#### `searchVectorText(field, text, limit?, offset?, rescore?, groupBy?, distance?)`

テキストで検索します（登録された埋め込み器で変換）。

- **引数:**
  - `field` (string) -- ベクトルフィールド名
  - `text` (string) -- 埋め込み対象テキスト
  - `limit`, `offset` (number, 省略可)
  - `rescore` (`RescoreOptions`, 省略可) -- `search` の `rescore` 引数と同じ
  - `groupBy` (`GroupByOptions`, 省略可) -- `search` の `groupBy` 引数と同じ
  - `distance` (`DistanceFromOptions`, 省略可) -- `search` の `distance` 引数と同じ
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

#### Late interaction による再採点

`search`、`searchVector`、`searchVectorText` は、末尾に省略可能な `rescore` 引数を受け付けます（Issue #1351）。1 段目（lexical・vector・ハイブリッド）の上位の結果を、[MultiVector フィールド](#addmultivectorfieldname-dimension-distance-embedder-storage-poolfactor)のトークンベクトルに対する ColBERT 型の late interaction（MaxSim）で並べ替えます。ほかの検索メソッドには `rescore` 引数はありません。引数は以下の形の単純なオブジェクトです。

```typescript
interface RescoreOptions {
  field: string;
  vectors?: number[][];
  text?: string;
  windowSize?: number;
}
```

| キー | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | string | -- | 採点に使う MultiVector フィールド |
| `vectors` | `number[][]` | -- | クエリのトークンベクトル。文書のトークンベクトルを作ったのと同じモデルで計算する |
| `text` | string | -- | クエリのテキスト。フィールドの `"token_callback"` Embedder が role `"query"` で埋め込む |
| `windowSize` | number | `100` | 再採点する 1 段目の上位件数。`1`〜`10,000` |

`vectors` と `text` はどちらか一方だけを指定します。そうでない場合は `Invalid rescore options: set exactly one of vectors or text` で例外になります。型の合わない値（`vectors` の数値でない要素など）も `Invalid rescore options: ...` で例外になり、オブジェクトが受けないキーは、``Index.search: unknown field `windowsize` in rescore, expected one of `field`, `vectors`, `text`, `windowSize` `` のようにキーを名指しする例外になります（Issue #1969）。それ以外の値はエンジンが検索の実行時に検査し、不正な値は `rescore: ...` を含むエラーになります。たとえば、トークン単位の Embedder がないフィールドへの `text`、MultiVector ではないフィールド、範囲外の `windowSize`、次元の合わないクエリベクトルです。

上位 `windowSize` 件の結果は MaxSim の降順に並び、再採点した結果の `score` は MaxSim の値になります。window の外の結果（および window 内でフィールドにトークンベクトルを持たない結果）は、1 段目の順序とスコアのまま、再採点した結果の後に続きます。採点・並び順・ページングの詳細は [Vector 検索 → Late Interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore) を参照してください。

```js
// 事前計算したクエリのトークンベクトルで、lexical 検索の上位を再採点する。
const { results } = await index.search("title:rust", 10, 0, undefined, {
  field: "tokens",
  vectors: [[1, 0], [0, 1]],
});

// フィールドの token_callback Embedder にクエリのテキストを埋め込ませることもできる。
const { results: reranked } = await index.searchVectorText("embedding", "how do lifetimes work", 10, 0, {
  field: "body_colbert",
  text: "how do lifetimes work",
  windowSize: 50,
});
```

#### 検索結果のグループ化

`search`、`searchVector`、`searchVectorText` は、末尾に省略可能な `groupBy` 引数を受け付けます（Issue #1297）。結果をフィールドの値でグループ化し、1 つの文書の chunk がページを埋めないようにします。グループ化は、融合と再採点の後の最終的な順位に対して行い、lexical・vector・ハイブリッドのどの検索でも同じように動きます。ほかの検索メソッドには `groupBy` 引数はありません。引数は以下の形の単純なオブジェクトです。

```typescript
interface GroupByOptions {
  field: string;
  groupSize?: number;
}
```

| キー | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `field` | string | -- | `_id`（`addDocument` で登録した chunk は元の文書の `_id` を共有する）、または単一値で、stored で、`docValues` が有効（いずれも既定値）な Text・Integer・Float・Boolean・DateTime のフィールド |
| `groupSize` | number | `1` | 各グループに残す hit の数。返す結果自身を含み、`1`〜`100` |

このとき、返る各結果はグループの最上位の hit です。`groupKey` はグループが共有する値で、`innerHits` にはグループの残りの hit が順位順に最大 `groupSize - 1` 件入ります（[SearchResult](#searchresult) を参照）。`limit` と `offset` はグループの数を数えます。並び順、候補の数、グループの hit が `groupSize` 件に満たないことがある理由は、[検索結果のグループ化](../concepts/search/result_grouping.md) を参照してください。

`field` のないオブジェクトや、型の合わない値は `Invalid groupBy options: ...` で例外になり、オブジェクトが受けないキーは、``Index.search: unknown field `groupsize` in groupBy, expected `field` or `groupSize` `` のようにキーを名指しする例外になります（Issue #1969）。それ以外の値はエンジンが検索の実行時に検査し、`field` が未知のフィールド、対象外の型、複数値、stored でない、または `docValues` がない場合、`groupSize` が範囲外の場合、`offset + limit` が 10,000 を超える場合に、`group_by: ...` を含むエラーになります。

```js
// 同じ id で登録した chunk は、その id でまとまる。
await index.addDocument("manual", { body: "Lifetimes tie a reference to its owner." });
await index.addDocument("manual", { body: "Elided lifetimes follow three rules." });
await index.addDocument("faq", { body: "Why do lifetimes appear in signatures?" });
await index.commit();

const { results } = await index.search("body:lifetimes", 10, 0, undefined, undefined, {
  field: "_id",
  groupSize: 2,
});
results.map((r) => [r.groupKey, r.innerHits.map((hit) => hit.document.body)]);
// => [["faq", []], ["manual", ["Elided lifetimes follow three rules."]]]
```

#### 並べ替えと距離

`search` は、末尾に省略可能な 2 つの引数を受け付けます（Issue #2143）。`sortBy` は、結果をスコアの代わりに、フィールドの値か、フィールドの点と基準点との距離の順に並べます。`distance` は、結果の順を変えずに、各結果の基準点からの距離を返します。`searchVector` と `searchVectorText` も `distance` を受け付けます。ほかの検索メソッドは、どちらも取りません。

```typescript
interface SortByOptions {
  field: string;
  order?: "asc" | "desc";  // デフォルト "asc"
  center?: DistanceCenter;
}

interface DistanceFromOptions {
  field: string;
  center: DistanceCenter;
}

interface DistanceCenter {
  lat: number;  // Geo フィールド。度
  lon: number;
  // Geo3d フィールドでは、地球の中心からのメートル:
  // x: number; y: number; z: number;
}
```

| キー | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `sortBy.field` | `string` | -- | `center` を渡さない場合は、`_id` か、点でもベクトルでもない stored のフィールド。渡す場合は、stored の Geo か Geo3d のフィールド。 |
| `sortBy.order` | `string` | `"asc"` | `"asc"`（`center` を渡した場合は近い順）か `"desc"`。 |
| `sortBy.center` | `DistanceCenter` | -- | 距離を測る基準点。文書に書く形と同じ。 |
| `distance.field` | `string` | -- | stored の Geo か Geo3d のフィールド。 |
| `distance.center` | `DistanceCenter` | -- | 返す距離を測る基準点。 |

`sortBy` は、フィールドの値の無い文書を、昇順でも降順でも最後に置きます。

`sortBy.center` か `distance` を渡すと、各結果は `distance` に距離をメートルで持ちます。複数の点を持つ文書は、最も近い点で測ります。点の無い文書は距離を持たず、並べ替えでは昇順でも降順でも最後になります。両方を渡すと、結果は `distance` で求めた距離を持ちます。距離の測り方と、[`searchGeoNearest`](#searchgeonearestfield-lat-lon-k-limit-offset-maxradiusm) のほうが向く場合は、[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)を参照してください。

ベクトルのクエリを含む検索は、スコアの順に並ぶので並べ替えられませんが、`distance` は受け付けます。

`field`（`distance` では `center` も）のないオブジェクトや、型の合わない値は `Invalid sortBy options: ...` か `Invalid distance options: ...` で例外になります。オブジェクトが受けないキー、ほかの `order`、`{ lat, lon }` でも `{ x, y, z }` でもない `center` は、`Index.search: sortBy.center must be { lat, lon } for a Geo field or { x, y, z } for a Geo3d field` のように、名指しする例外になります。それ以外は、検索を始める前にエンジンが検査します。フィールドが存在しないか stored でない、点のフィールドなのに `center` が無い、`center` の種類と合わない、`center` が範囲の外、`sortBy` をベクトルのクエリと一緒に渡した場合に、`sort_by: ...` か `distance: ...` を含むエラーになります。

```javascript
const schema = new Schema();
schema.addTextField("category");
schema.addIntegerField("opened");
schema.addGeoField("location");
const index = await Index.create(schema);
await index.putDocument("ginza", { category: "cafe", opened: 2023, location: { lat: 35.6717, lon: 139.765 } });
await index.putDocument("ueno", { category: "cafe", opened: 2019, location: { lat: 35.7141, lon: 139.7774 } });
await index.putDocument("online", { category: "cafe", opened: 2021 });
await index.putDocument("marunouchi", { category: "cafe", opened: 2015, location: { lat: 35.682, lon: 139.765 } });
await index.commit();

// 東京駅に近い順。
const center = { lat: 35.6812, lon: 139.7671 };
const nearest = { field: "location", center };
let response = await index.search("category:cafe", 10, 0, null, null, null, null, null, null, nearest);
for (const { id, distance } of response.results) console.log(id, distance);
// marunouchi 209.49688969506568
// ginza 1073.2472049841074
// ueno 3774.7006110803723
// online null

// 新しい順。
const newest = { field: "opened", order: "desc" };
response = await index.search("category:cafe", 10, 0, null, null, null, null, null, null, newest);
console.log(response.results.map((r) => r.id));
// [ 'ginza', 'online', 'ueno', 'marunouchi' ]

// スコアの順のまま、距離を付ける。
response = await index.search("category:cafe", 2, 0, null, null, null, null, null, null, null, nearest);
console.log(response.results.map((r) => [r.id, r.distance]));
// [ [ 'ginza', 1073.2472049841074 ], [ 'ueno', 3774.7006110803723 ] ]
```

#### ハイブリッド検索の融合

`search` は、末尾に省略可能な `fusion` 引数を受け付けます（Issue #1554）。`title:rust embedding:"systems programming"` のように lexical と vector の両方の節を持つクエリで、2 つの結果のリストをどう融合するかを選びます。指定しない場合は、RRF（`k = 60`）で融合します。ほかの検索メソッドはハイブリッドにならないため、`fusion` 引数はありません。引数は、次の 2 つのキーのちょうど 1 つを持つ単純なオブジェクトです。

```typescript
type FusionOptions =
  | { rrf: { k?: number } }
  | { weightedSum: { lexicalWeight?: number; vectorWeight?: number } };
```

| キー | 型 | デフォルト | 説明 |
| :--- | :--- | :--- | :--- |
| `rrf.k` | number | `60` | Reciprocal Rank Fusion の平滑化の定数。有限で `0` 以上 |
| `weightedSum.lexicalWeight` | number | `0.5` | min-max 正規化した lexical のスコアの重み。`0`〜`1` |
| `weightedSum.vectorWeight` | number | `0.5` | min-max 正規化した vector のスコアの重み。`0`〜`1`。2 つの重みの少なくとも一方は `0` より大きくする |

`null` はキーを省略したのと同じなので、`{ rrf: {} }` は既定の融合と同じです。各アルゴリズムのスコアの計算は、[ハイブリッド検索 → フュージョンアルゴリズム](../concepts/search/hybrid_search.md#フュージョンアルゴリズムfusion-algorithms) を参照してください。

`rrf` と `weightedSum` のちょうど 1 つを指定しない場合は、`Invalid fusion options: set exactly one of rrf or weightedSum` で例外になります。型の合わない値（文字列の `k` など）も `Invalid fusion options: ...` で例外になり、`fusion`、`rrf`、`weightedSum` が受けないキーは、``Index.search: unknown field `window` in fusion.rrf, expected `k` `` のように、キーとその場所を名指しする例外になります（Issue #1969）。値はエンジンが検索の実行時に検査し、ハイブリッドでないクエリでも、範囲外の値は `fusion: ...` を含むエラーになります。たとえば `fusion: rrf: k must be finite and at least 0, got -1` です。

```js
// キーワードの一致よりもベクトルの類似度を重くする。
const { results } = await index.search(
  'title:rust embedding:"systems programming"',
  10,
  0,
  undefined,
  undefined,
  undefined,
  { weightedSum: { lexicalWeight: 0.3, vectorWeight: 0.7 } },
);
```

#### 総ヒット数

`search` の `trackTotalHits`（Issue #1472）は、一致する文書の数をレスポンスの `totalHits` に入れるよう求めます。HTTP gateway の `"track_total_hits"` と同じ値を受けます。これを受けるのは `search` だけで、ほかの検索メソッドは `totalHits` の無いレスポンスを返します。

| 値 | 数えるもの |
| :--- | :--- |
| `false`・`null`・`undefined`（既定） | 何も数えません。レスポンスに `totalHits` はありません。 |
| 1 から 4294967295 までの整数 | 一致がその数より少なければ正確に数えます。数がその数に届くと、`totalHits.value` はその数で、relation は `"gte"` です。 |
| `true` | すべての一致を数えます。 |

数えるにはコストがかかります。数が上限に届くまで、block-max pruning が飛ばすはずの文書を飛ばせないためです。ベクトル・ハイブリッド・グループ化の検索で総数が何を数えるかは、エンジンが決めます。[総ヒット数](../laurus/engine.md#総ヒット数)を参照してください。`0` はエンジンのエラー（`track_total_hits must count at least 1 match, got UpTo(0)`）で reject されます。ほかの値は、[整数の引数](#整数の引数)と同じく、引数の名前を含むエラー（`Index.search: trackTotalHits must be true, false or an integer from 0 to 4294967295, got "1000"`）で reject されます。

`body:rust` に一致する 5 つの文書に対して実行すると、次のようになります。

```javascript
let response = await index.search("body:rust", 2, 0, null, null, null, null, 3);
console.log(response.results.length); // 2
console.log(response.totalHits);      // { relation: 'gte', value: 3 }

response = await index.search("body:rust", 2, 0, null, null, null, null, true);
console.log(response.totalHits);      // { relation: 'eq', value: 5 }

console.log((await index.search("body:rust", 2)).totalHits); // undefined
```

#### スペル修正

`search` の `spellCorrection`（Issue #1960）は、検索で見つかる文書が少ないときに、Solr の spell-check コンポーネントの collation と同じく、クエリのスペルを修正します。各語が候補を得て、候補の組み合わせでよい順に collation を作り、その collation で検索します。[検索の中のスペル修正](../laurus/spelling_correction.md#検索の中のスペル修正)を参照してください。これを受けるのは `search` だけです。値は、HTTP ゲートウェイの `"spell_correction"` のキーを camelCase にして任意に持つオブジェクトです。省いたキー、`undefined` や `null` にしたキーは既定値になり、`{}` は既定値で修正します。

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `field` | スキーマの最初のデフォルトのフィールド | クエリの中のフィールドの無い語を調べるフィールド。索引済みの Text フィールドでなければならない |
| `suggestBelow` | `10` | 検索の件数がこれ未満のとき、各語が候補を得る。`0` では候補を求めない |
| `replaceBelow` | `0` | 検索の件数がこれ未満で、collation で文書が見つかったとき、レスポンスの結果と件数を、最初に見つかった collation のものにする |
| `maxCollations` | `1` | 返す collation の最大数。1 以上。どれも文書を見つけたもの |
| `maxCollationTries` | `1` | collation を探すために、候補の組み合わせを、よい順にいくつ取り出すか。1 以上で、エンジンの上限（既定値は 100）以下。クエリ文字列を変える組み合わせは、それぞれ検索する。組み合わせを増やすには、`numSug` を 2 以上にする |
| `breakWords` | `false` | 語を、そのフィールドのターム 2 つに分ける候補も出すか（"icecream" を "ice cream" に。collation では句にする）。Solr の `WordBreakSolrSpellChecker` と同じ（Issue #1998。[語の分割と結合](../laurus/spelling_correction.md#語の分割と結合)） |
| `combineWords` | `false` | 隣り合う 2 語を、そのフィールドのターム 1 つにつなぐ候補も出すか（"ice cream" を "icecream" に。Issue #1998） |
| `languageModel` | なし（Solr の順） | 試す collation を、shingle のフィールドの n-gram の言語モデルで並べる（Issue #2004。[言語モデルの順](../laurus/spelling_correction.md#言語モデルの順)）。オブジェクトは、必須の `field`（n-gram を数える shingle の索引済みの Text フィールド）と、`smoothing`（[`suggestPhrase`](#suggestphrasefield-text-options) と同じ）、`realWordErrorLikelihood`（`0.95`）、`maxErrors`（1 以上なら数、1 未満ならクエリの単語の数に対する割合。既定ではすべての単語）、`gramSize`（フィールドの shingle フィルターの `max_shingle_size`。無ければ 1）、`separator`（`" "`）、`confidence`（Issue #2019。書いたままのクエリの点にこれを掛けた値を超える collation だけを試す。既定は制限なし、`readings` のときは 1）を持つ。省いたキー、`undefined`、`null` は既定値になる |
| `readings` | `false` | `languageModel` があるとき、各単語に、そのフィールドで同じ読みの語も修正候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)） |
| `numSug` | `1` | 1 語あたりの候補の最大数。1 以上。`"always"` モードでは、索引にある語は、これらの候補の前に、それ自身を最初の候補にする |
| `suggestMode`、`maxEdits`、`minPrefix`、`maxInspections`、`accuracy`、`thresholdFrequency`、`minQueryLength`、`maxQueryLength`、`maxQueryFrequency`、`comparator`、`stringDistance` | `suggest` と同じ | [`suggest`](#suggestfield-text-options) のオプション。型も同じ |

候補の例と同じ 4 つの chunk に対しては、次のようになります。

```javascript
const response = await index.search(
  "body:ownrship body:ruls",
  undefined, undefined, undefined, undefined, undefined, undefined,
  true,
  { replaceBelow: 1 },
);
console.log(JSON.stringify(response.spellCorrection));
// {"collations":[{"corrections":[{"endOffset":13,"startOffset":5,"token":"ownrship","word":"ownership"},{"endOffset":23,"startOffset":19,"token":"ruls","word":"rules"}],"query":"body:ownership body:rules","totalHits":{"relation":"eq","value":1}}],"replaced":true,"suggestions":[{"endOffset":13,"field":"body","startOffset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"endOffset":23,"field":"body","startOffset":19,"suggestions":[{"freq":1,"score":0.75,"word":"rules"}],"token":"ruls"}]}
console.log(JSON.stringify(response.results.map((r) => r.id))); // ["manual"]
```

クエリに一致する文書は無いので、各語が、`suggest` のトークンの形で、クエリ文字列の中のバイトの位置とともに候補を得ます。collation は 1 件の文書を見つけ、`replaceBelow` が 1 なので、その結果がレスポンスの結果になります。レスポンスの `spellCorrection` は `{ suggestions, collations, replaced }` で、検索が修正を求めなかったときはありません。`collations` は、文書を見つけた collation を、よい順に `maxCollations` 個まで持ちます。各 collation は `{ query, totalHits, corrections: [{ token, startOffset, endOffset, word }] }` で、修正したクエリ、`trackTotalHits` の求めに従って数えた総ヒット数（総数を求めないときはありません）、置き換えた各語（クエリ文字列の中のバイトの位置と、置き換えた候補）を持ちます（Issue #1991）。候補を求めなかったとき、または試したどの collation も文書を見つけなかったときは、`collations` は空です。`replaced` は、レスポンスの結果と件数が、最初の collation のものかを示します。[結果](../laurus/spelling_correction.md#結果)を参照してください。

`numSug` を 2 にすると、「ruls」は「rules」と「rust」を候補に得て、2 つの組み合わせがどちらも文書を見つけます（Issue #1991）。

```javascript
const several = await index.search(
  "body:ownrship body:ruls",
  undefined, undefined, undefined, undefined, undefined, undefined, undefined,
  { numSug: 2, maxCollationTries: 4, maxCollations: 3 },
);
console.log(JSON.stringify(several.spellCorrection.collations.map((c) => c.query)));
// ["body:ownership body:rules","body:ownership body:rust"]
```

`languageModel` は、collation を、Solr の順の代わりに、shingle のフィールドの n-gram の言語モデルの点の順に試します（Issue #2004）。[`suggestPhrase`](#suggestphrasefield-text-options) の索引では、「bxll」は、3 つの文書にある「bell」を、1 つの文書にある「ball」より先に受けるので、Solr の順では「bell game」を先に試します。shingle のフィールドは「ball game」を持つので、言語モデルではこちらを先に試します。

```javascript
const correction = { numSug: 2, maxCollations: 2, maxCollationTries: 2 };
const queries = (response) => response.spellCorrection.collations.map((c) => c.query);
const search = (query, spellCorrection) =>
  index.search(query, undefined, undefined, undefined, undefined, undefined, undefined, undefined, spellCorrection);
console.log(JSON.stringify(queries(await search("bxll game", correction))));
// ["bell game","ball game"]
console.log(JSON.stringify(queries(await search("bxll game", {
  ...correction,
  languageModel: { field: "title_shingles" },
}))));
// ["ball game","bell game"]
```

数の設定（`numSug` など）と `maxCollations`、`maxCollationTries`、`suggestBelow`、`replaceBelow` は、[整数の引数](#整数の引数)と同じく、0 から 4294967295 までの整数です。オブジェクトは `suggest` のオプションと同じように読みます。オブジェクトでない値、受けないキー、型の違う値、範囲外の数では、`search` は `spellCorrection` を示すエラー（数なら `spellCorrection.numSug`、言語モデルのキーなら `spellCorrection.languageModel`）で reject します。受けないキーでも、`undefined` か `null` なら報告しません。laurus が読まないモード・並べ方・文字列の距離の名前と、エンジンが断る値（`NaN` と無限大を含む）は、`suggest` と同じくエンジンのエラーで reject します。

```text
Error: Index.search: unknown field `size` in spellCorrection, expected one of `field`, `suggestBelow`, `replaceBelow`, `maxCollations`, `maxCollationTries`, `breakWords`, `combineWords`, `languageModel`, `readings`, `numSug`, `suggestMode`, `maxEdits`, `minPrefix`, `maxInspections`, `accuracy`, `thresholdFrequency`, `minQueryLength`, `maxQueryLength`, `maxQueryFrequency`, `comparator`, `stringDistance`
Error: Invalid argument: spell_correction: num_sug must be 1 or more, got 0
```

#### `searchGeoNearest(field, lat, lon, k, limit?, offset?, maxRadiusM?)`

`Geo` フィールドへの k 最近傍検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_nearest` と同じです（Issue #2142）。`(lat, lon)` に最も近い `k` 件を返します。
`maxRadiusM` メートルより遠いドキュメントは返しません。`d` メートル離れた
ドキュメントの点数は `1 / (1 + d / 1000)` です。緯度か経度が範囲外のときは
reject します。

- **引数:**
  - `field` (string) -- Geo フィールド名
  - `lat`, `lon` (number) -- 中心の緯度と経度
  - `k` (number) -- 返す近傍件数
  - `limit`, `offset` (number, 省略可)
  - `maxRadiusM` (number, 省略可) -- ヒットの最大の距離（メートル）
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

ほかの句に合うドキュメントの中から近い順に選ぶときは、`search` のクエリで
`geo_nearest` をその句と並べます（[どの句が効くか](../concepts/search/lexical_search.md#geonearestquery)）。

```javascript
// 東京駅に近い 10 件
await index.searchGeoNearest("location", 35.6812, 139.7671, 10);
// 東京駅に近いカフェ 10 件
await index.search("+category:cafe +location:geo_nearest(35.6812, 139.7671, 10)", 10);
```

#### `searchGeoPolygon(field, exterior, holes?, limit?, offset?)`

`Geo` フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo_polygon` と同じです。外周の中にあり、どの穴の中にもない点を持つドキュメントを
返します。外周の上の点はマッチし、穴の辺の上の点はマッチしません。どの一致も点数は
1.0 です。

頂点は、ドキュメントの点と同じ `{ lat, lon }` のオブジェクトです。環は、最後の頂点が
最初の頂点と違えば閉じられます。辺は 2 つの頂点の間の近いほう（経度の差が 180° 以下の
ほう）を通るので、多角形は日付変更線をまたげます。頂点が `{ lat, lon }` のオブジェクト
でない、環の異なる頂点が 3 つ未満、緯度か経度が範囲外、経度の差がちょうど 180° の辺が
ある、環が極を囲む、のどれかのときは reject します。

- **引数:**
  - `field` (string) -- Geo フィールド名
  - `exterior` (`{ lat, lon }[]`) -- 外周
  - `holes` (`{ lat, lon }[][]`, 省略可) -- `exterior` と同じ形の環。穴がなければ
    `null` か `undefined`
  - `limit`, `offset` (number, 省略可)
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

```javascript
const exterior = [
  { lat: 35.0, lon: 139.0 }, { lat: 35.0, lon: 140.0 },
  { lat: 36.0, lon: 140.0 }, { lat: 36.0, lon: 139.0 },
];
const hole = [
  { lat: 35.4, lon: 139.4 }, { lat: 35.4, lon: 139.6 },
  { lat: 35.6, lon: 139.6 }, { lat: 35.6, lon: 139.4 },
];
const { results } = await index.searchGeoPolygon("location", exterior, [hole], 10);
```

#### `searchGeoPolyline(field, vertices, distanceM, limit?, offset?)`

`Geo` フィールドへの、折れ線からの距離の検索で、[クエリ DSL](../concepts/query_dsl.md)
の `geo_polyline` と同じです。折れ線から `distanceM` メートル以内の点を持つドキュメントを
返します。距離は `geo_distance` と同じく地表の距離（半径 6,371,000 m）です。各辺は 2 つの
頂点の間の短いほうの大円の弧で、頂点が 1 つなら点です。点数は、最も近い点の距離を `d`
として `1 - d / distanceM` です。頂点が `{ lat, lon }` のオブジェクトでない、頂点がない、
緯度か経度が範囲外、対蹠点（とそこから約 640 m 以内の点）を結ぶ辺がある、のどれかの
ときは reject します。対蹠点を結ぶ辺には、間に頂点を置いてください。

- **引数:**
  - `field` (string) -- Geo フィールド名
  - `vertices` (`{ lat, lon }[]`) -- 折れ線
  - `distanceM` (number) -- 折れ線からの最大距離（メートル）
  - `limit`, `offset` (number, 省略可)
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

#### `searchGeo3dDistance(field, x, y, z, distanceM, limit?, offset?)`

3D ECEF 座標フィールドへの球距離検索。中心 `(x, y, z)` から `distanceM` メートル以内
の座標を持つドキュメントを返します。ECEF の理論については
[Geo3d の概念](../concepts/geo3d.md) を参照。

- **引数:**
  - `field` (string) -- Geo3d フィールド名
  - `x`, `y`, `z` (number) -- 中心 ECEF 座標（メートル）
  - `distanceM` (number) -- 中心からの最大距離（メートル）
  - `limit`, `offset` (number, 省略可)
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

#### `searchGeo3dBoundingBox(field, minX, minY, minZ, maxX, maxY, maxZ, limit?, offset?)`

3D ECEF 座標フィールドへの軸並行範囲（AABB）検索。

- **引数:**
  - `field` (string) -- Geo3d フィールド名
  - `minX`, `minY`, `minZ`, `maxX`, `maxY`, `maxZ` (number) -- 範囲境界（メートル）
  - `limit`, `offset` (number, 省略可)
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

#### `searchGeo3dNearest(field, x, y, z, k, limit?, offset?, maxRadiusM?)`

3D ECEF 座標フィールドへの k 最近傍検索。`(x, y, z)` から最も近い `k` 件のドキュ
メントを返します。`maxRadiusM` メートルより遠いドキュメントは返しません。

- **引数:**
  - `field` (string) -- Geo3d フィールド名
  - `x`, `y`, `z` (number) -- 中心 ECEF 座標（メートル）
  - `k` (number) -- 返す近傍件数
  - `limit`, `offset` (number, 省略可)
  - `maxRadiusM` (number, 省略可) -- ヒットの最大の距離（メートル）
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

#### `searchGeo3dPolyline(field, vertices, distanceM, limit?, offset?)`

3D ECEF 座標フィールドへの、折れ線からの距離の検索で、
[クエリ DSL](../concepts/query_dsl.md) の `geo3d_polyline` と同じです。折れ線から
`distanceM` メートル以内の点を持つドキュメントを返します。各辺は 2 つの頂点を結ぶ線分で、
地表の下を通る弦です（[Geo3d の概念](../concepts/geo3d.md) を参照）。頂点が 1 つなら点
です。点数は、最も近い点の距離を `d` として `1 - d / distanceM` です。頂点が
`{ x, y, z }` のオブジェクトでない、頂点がない、座標が有限でない、のどれかのときは
reject します。

- **引数:**
  - `field` (string) -- Geo3d フィールド名
  - `vertices` (`{ x, y, z }[]`) -- 折れ線（ECEF、メートル）
  - `distanceM` (number) -- 折れ線からの最大距離（メートル）
  - `limit`, `offset` (number, 省略可)
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

#### `searchGeo3dPolygon(field, exterior, holes?, limit?, offset?)`

3D ECEF 座標フィールドへの多角形の検索で、[クエリ DSL](../concepts/query_dsl.md) の
`geo3d_polygon` と同じです。地球の中心から見た点の方向が、外周の中にあり、どの穴の
中にもないドキュメントを、高さによらず返します。外周の上の点はマッチし、穴の辺の上の
点はマッチしません。各辺は中心と 2 つの頂点を通る平面なので、多角形は日付変更線を
またげ、極を囲めます（[Geo3d の概念](../concepts/geo3d.md) を参照）。どの一致も点数は
1.0 です。

頂点は、ドキュメントの点と同じ `{ x, y, z }`（メートル）のオブジェクトです。環は、最後の
頂点が最初の頂点と違えば閉じられます。多角形は半球に収まる必要があります。頂点が
`{ x, y, z }` のオブジェクトでない、座標が有限でない、頂点が中心にある、環の頂点の
中心から見た異なる方向が 3 つ未満、多角形が半球に収まらない、のどれかのときは reject
します。

- **引数:**
  - `field` (string) -- Geo3d フィールド名
  - `exterior` (`{ x, y, z }[]`) -- 外周（ECEF、メートル）
  - `holes` (`{ x, y, z }[][]`, 省略可) -- `exterior` と同じ形の環。穴がなければ
    `null` か `undefined`
  - `limit`, `offset` (number, 省略可)
- **戻り値:** `Promise<SearchResponse>`（`totalHits` なし）

#### `stats()`

インデックス統計を返します。

- **戻り値:** `{ documentCount: number, vectorFields: { [name]: { count, dimension } } }`

#### `suggest(field, text, options?)`

文字列の各語のスペル修正の候補を、索引済みの Text フィールドのタームから提案します。Elasticsearch の term suggester と同じ働きです（Issue #1945）。文字列をフィールドのアナライザーで解析し、すべてのトークンを commit 済みの索引の 1 つのスナップショットで確かめます。[文字列の修正候補](../laurus/spelling_correction.md#文字列の修正候補)を参照してください。[HTTP ゲートウェイのグループ化の例](../laurus-server/http_gateway.md#グループ化付き検索)の 4 つの chunk に対しては、次のようになります。

```javascript
console.log(JSON.stringify(await index.suggest("body", "Rust ownrship ruls")));
// {"tokens":[{"endOffset":4,"field":"body","startOffset":0,"suggestions":[],"token":"rust"},{"endOffset":13,"field":"body","startOffset":5,"suggestions":[{"freq":1,"score":0.875,"word":"ownership"}],"token":"ownrship"},{"endOffset":18,"field":"body","startOffset":14,"suggestions":[{"freq":1,"score":0.75,"word":"rules"},{"freq":3,"score":0.5,"word":"rust"}],"token":"ruls"}]}
```

- **引数:**
  - `field`（string）-- `text` を解析するアナライザーを持ち、そのタームを候補にする、索引済みの Text フィールド。`_id` は不可。
  - `text`（string）-- 修正する文字列。
  - `options`（object、省略可）-- `SuggestRequest` の設定を camelCase にしたもので、[要求](../laurus/spelling_correction.md#要求)で説明しています。省いたもの、`undefined` や `null` にしたものは既定値になります。
    - `numSug`（既定 5）-- 1 トークンあたりの候補の最大数。1 以上。
    - `suggestMode`（既定 `"when_not_in_index"`）-- どのトークンに候補を出すか。`"when_not_in_index"`（どの文書にも無いトークンだけ）、`"more_popular"`（トークンより多くの文書にある語だけ）、`"always"` のいずれか。ASCII の大文字・小文字は区別しない。
    - `maxEdits`（既定 2）-- 候補とトークンの編集距離の上限。1 か 2。
    - `minPrefix`（既定 1）-- 候補がトークンと共有する先頭のコードポイントの数。
    - `maxInspections`（既定 5）-- 求める候補 1 つあたりに残す候補の数。1 以上。
    - `accuracy`（既定 0.5）-- 候補のスコアの下限。スコアは文字列の距離による（既定では `1 - 編集距離 / 長さ`）。
    - `thresholdFrequency`（既定 0）-- 候補が含まれていなければならない文書の数。1 以上なら、その数を超える文書の数（整数）。1 未満なら、文書の数に対する割合。
    - `minQueryLength`（既定 4）-- 候補を出すトークンの最短の長さ（コードポイント）。
    - `maxQueryLength`（既定は上限なし）-- 候補を出すトークンの最長の長さ（コードポイント）。`minQueryLength` 以上。
    - `maxQueryFrequency`（既定 0.01）-- 候補を出すトークンを含んでよい文書の数の上限。1 以上なら文書の数（整数）、1 未満なら文書の数に対する割合。
    - `comparator`（既定 `"noisy_channel"`）-- 候補の順序。`"noisy_channel"`（文書頻度と編集距離による noisy channel のスコアの順）、`"score"`（スコア、次に文書頻度の順。Lucene の既定）か `"frequency"`（文書頻度、次にスコアの順）。
    - `stringDistance`（既定 `"internal"`）-- 候補に点を付ける文字列の距離（Issue #1994）。`"internal"`、`"damerau_levenshtein"`（同じ値）、`"levenshtein"`、`"jaro_winkler"` か `"ngram"`。Elasticsearch の `string_distance` と同じ（[文字列の距離](../laurus/spelling_correction.md#文字列の距離)）。
- **戻り値:** `Promise<{ tokens }>`。アナライザーが返す順に、トークンごとに 1 つの要素を持ち、各要素は `field`（Issue #1960）、`token`、文字列の中のバイトの位置（`startOffset`、`endOffset`。UTF-8）、良い順の `suggestions` を持ちます。候補はそれぞれ `word`、`score`、`freq` を持ちます。候補の無いトークンは空の配列を持ちます。"rust" は索引にあるので、既定のモードでは候補が出ません。トークンそのものが候補になることはありません。
- **reject:** メソッドが受けないオプション、型の違う値、0 から 4294967295 までの整数でない数、laurus が読まないモード・順序・文字列の距離の名前、索引済みの Text フィールドでないフィールド、範囲外の設定（`NaN` と無限大を含む）。例: ``Index.suggest: unknown field `size`, expected one of `numSug`, ...``。`undefined` や `null` にしたオプションは、受けるものも受けないものも、省いたものとして扱います。

#### `suggestPhrase(field, text, options?)`

Elasticsearch の phrase suggester と同じく、文字列全体の修正候補を提案します（Issue #2004）。単語ごとの候補は索引済みの Text フィールドのタームから取り、候補の組み合わせのそれぞれに、「各単語がその候補の書き損じである確からしさ」と「フィールドの中で候補どうしが続いて現れる確からしさ」から点を付けます。そのため、2 つの候補のうち、次の単語に合うほうが選ばれます。[句の修正候補](../laurus/spelling_correction.md#句の修正候補)を参照してください。フィールドは、unigram も出す `shingle` フィルターで解析します。こうすると、フィールドのタームが、単語と、2〜3 語の並びを持ちます。同じ文字列をこのフィールドにもう一度入れます。HTTP ゲートウェイの[句の修正候補の例](../laurus-server/http_gateway.md#句の修正候補)では、次のようになります。

```javascript
const schema = new Schema();
schema.addAnalyzerDefinition("words", {
  tokenizer: { type: "regex" },
  tokenFilters: [{ type: "lowercase" }],
});
schema.addAnalyzerDefinition("shingles", {
  tokenizer: { type: "regex" },
  tokenFilters: [{ type: "lowercase" }, { type: "shingle", min_shingle_size: 2, max_shingle_size: 3 }],
});
schema.addTextField("title", undefined, undefined, undefined, undefined, "words");
schema.addTextField("title_shingles", false, undefined, undefined, undefined, "shingles");
schema.setDefaultFields(["title"]);
const index = await Index.create(schema);
const titles = ["noble warriors", "nobel prize", "ball game", "bell tower", "bell tower", "bell tower"];
for (const [i, title] of titles.entries()) {
  await index.putDocument(String(i + 1), { title, title_shingles: title });
}
await index.commit();

console.log(JSON.stringify(await index.suggestPhrase("title_shingles", "noble prize", {
  suggestMode: "always",
  preTag: "<em>",
  postTag: "</em>",
})));
// {"suggestions":[{"highlighted":"<em>nobel</em> prize","score":0.2738218307495117,"text":"nobel prize"}]}
console.log(JSON.stringify(await index.suggestPhrase("title_shingles", "noble prize", {
  suggestMode: "always",
  confidence: 0,
})));
// {"suggestions":[{"score":0.2738218307495117,"text":"nobel prize"},{"score":0.06113471835851669,"text":"noble prize"}]}
```

「noble prize」は実在する単語の誤りです。「noble」はフィールドにある単語なので、`suggestMode: "always"` のときだけ候補を受けます。返すのは、元の文字列の点の `confidence` 倍（既定は 1.0）を上回る修正候補だけです。`confidence` を 0 にすると、元の文字列が後に続きます。既定のモードでは、フィールドに無い単語が候補を受けます。`"nobl prize"` は「nobel prize」、続いて「noble prize」を受けます。

- **引数:**
  - `field`（string）-- 候補と n-gram の頻度を取る、索引済みの Text フィールド。`text` はこのフィールドのアナライザーで解析する。`_id` は不可。
  - `text`（string）-- 修正する文字列。
  - `options`（object、省略可）-- `PhraseSuggestRequest` の設定を camelCase にしたもので、[句の要求](../laurus/spelling_correction.md#句の要求)で説明しています。省いたもの、`undefined` や `null` にしたものは既定値になります。
    - `size`（既定 5）-- 返す修正候補の最大数。1〜100。
    - `gramSize`（既定はフィールドの shingle フィルターの `max_shingle_size`。無ければ 1）-- 点を付ける n-gram の最大の長さ。1 以上。
    - `realWordErrorLikelihood`（既定 0.95）-- 元の単語を残したときの channel の点。0 より大きい。
    - `confidence`（既定 1.0）-- 修正候補の点は、元の文字列の点のこの倍を上回らなければならない。0 以上。0 なら点にかかわらず良いものを返す。
    - `maxErrors`（既定 0.5）-- 修正候補が変える単語の最大数。0 より大きい。1 以上なら数、1 未満なら単語の数に対する割合で、少なくとも 1。
    - `separator`（既定 `" "`）-- フィールドのタームの中で n-gram の単語をつなぐ文字列。shingle フィルターの `token_separator` に合わせる。空は不可。
    - `tokenLimit`（既定 10）-- 単語がこの数以上の文字列には修正候補を返さない。1〜1000。
    - `smoothing`（既定は stupid backoff、0.4）-- フィールドにまれにしか無い、または無い n-gram に確率を与える方法。キー `stupidBackoff`（`{ discount: 0.4 }`）、`laplace`（`{ alpha: 0.5 }`）、`linearInterpolation`（`{ trigramLambda: 0.6, bigramLambda: 0.3, unigramLambda: 0.1 }`）のどれか 1 つだけを持つオブジェクト。`discount` と `alpha` は省くと示した値になる。3 つの lambda は必須で、和が 1 でなければならない。
    - `preTag`、`postTag`（既定はなし）-- 修正候補の `highlighted` で、変えた単語の連なりごとに前後に置くタグ。両方を指定するか、どちらも指定しない。
    - `numSug`（既定 5）-- 単語ごとの候補の最大数。1 以上。
    - `suggestMode`（既定 `"when_not_in_index"`）-- 単語が候補を受けるとき。`suggest` と同じ。`"when_not_in_index"` では、フィールドにある単語は候補を受けないので、実在する単語の誤りを直すには `"always"` が要る。
    - `comparator`（既定 `"score"`）-- 有望な候補を残す前の、単語の候補の並べ方。`"score"`、`"noisy_channel"`、`"frequency"` のいずれか。
    - `maxEdits`、`minPrefix`、`maxInspections`、`accuracy`、`thresholdFrequency`、`minQueryLength`、`maxQueryLength`、`maxQueryFrequency`、`stringDistance` -- 候補を出すチェッカーの設定。`suggest` と同じ。
    - `readings`（既定 false） -- 各単語に、フィールドで同じ読みの語も候補に出す。読みに対して違う漢字で打った日本語の語のため。フィールドが読みを記録していなければならない（Issue #2019。[読みの候補](../laurus/spelling_correction.md#読みの候補)）。
- **戻り値:** `Promise<{ suggestions }>`。良い順の修正候補で、それぞれ `text`（解析した単語を空白でつないだもの）、`score`、`preTag` と `postTag` を指定したときの `highlighted` を持ちます。
- **reject:** `suggest` と同じ場合に加え、`postTag` の無い `preTag` とその逆、不正な `smoothing` でも、キーを示して reject します。

```text
Error: Index.suggestPhrase: smoothing must have exactly one of `stupidBackoff`, `laplace` and `linearInterpolation`
Error: Index.suggestPhrase: unknown field `beta` in smoothing.laplace, expected `alpha`
Error: Invalid argument: suggest_phrase: size must be 1 to 100, got 0
```

## WAL 同期ポリシー / 永続性

各書き込みは、エンジンのインメモリ先行書き込みログ（WAL）に追記されます。
`Index.create` と `Index.open` はオプションの `walSyncPolicy` を受け付け、
WAL をどの頻度でフラッシュするかを制御します。デフォルト（引数を省略）は
レコードごとの同期です。

```typescript
class WalSyncPolicy {
  static perRecord(): WalSyncPolicy;
  static group(
    maxRecords?: number,
    maxBytes?: number,
    maxIntervalMs?: number,
  ): WalSyncPolicy;
}
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `WalSyncPolicy.perRecord()` | デフォルト。WAL レコードごとにフラッシュします。 |
| `WalSyncPolicy.group(...)` | グループコミット。複数の書き込みにまたがってフラッシュをまとめます。 |

`group(...)` のパラメータ（引数を省略するとそのデフォルトを維持）:

| パラメータ | デフォルト | 説明 |
| :--- | :--- | :--- |
| `maxRecords` | `1024` | この件数のレコードが蓄積されたらフラッシュします。 |
| `maxBytes` | `1048576`（1 MiB） | この量の未同期バイトが蓄積されたらフラッシュします。 |
| `maxIntervalMs` | なし | 定期フラッシュタイマー（ミリ秒）。0 以外の値は **wasm では no-op**（注意点を参照）。`0`（または `1` 未満の値）は append ごとに sync します。 |

グループコミットでは、`maxRecords` または `maxBytes` の**いずれか**に達した
時点でエンジン WAL がフラッシュされ、`commit()` 時にも必ずフラッシュされます。
クラッシュ時には最後の未同期バッチまでを失う可能性があります — これは
SQLite の `synchronous = NORMAL` と同じトレードオフです。

### `flushWal()`（永続性バリア）

`flushWal()` はインメモリエンジンの WAL を必要なときにフラッシュします。

- **戻り値:** `Promise<void>`

### WASM の注意点

WebAssembly にはバックグラウンドスレッドや直接のファイルシステムがないため、
ネイティブバインディングとは 2 点で動作が異なります:

- **0 以外の `maxIntervalMs` は no-op です。** 定期フラッシュタイマーには
  バックグラウンドスレッドが必要ですが、wasm では利用できません。
  グループコミットは `maxRecords` / `maxBytes` のしきい値到達時と
  `commit()` 時にはフラッシュされます。0 の `maxIntervalMs` はタイマーを
  必要としないので wasm でも効き、append ごとに sync します。
- **`flushWal()` はインメモリエンジンの WAL のみをフラッシュします。**
  OPFS への永続化は引き続き `commit()` で行われます。wasm で永続的に
  永続化するには `commit()` を呼び出してください。

```javascript
import { Index, Schema, WalSyncPolicy } from "./pkg/laurus_wasm.js";

const schema = new Schema();
schema.addTextField("title");

// グループコミットを有効化。maxIntervalMs は受け付けられますが wasm では無視されます。
const policy = WalSyncPolicy.group(4096, undefined, 1000);
const index = await Index.open("my-index", schema, policy);

for (let i = 0; i < 10000; i++) {
  await index.putDocument(`doc${i}`, { title: `Document ${i}` });
}

await index.flushWal(); // エンジン WAL をフラッシュ（OPFS ではない）
await index.commit();   // 変更を検索可能にし、かつ OPFS に永続化する
```

## コミットポリシー / 自動コミット

コミットはバッファされた書き込みを検索可能なストアに反映します。
`Index.create` と `Index.open` はオプションの `commitPolicy` を受け付け、
エンジンが代わりにコミットするかどうかを制御します。デフォルト（引数を省略）は
manual で、すべての `commit()` を自分で駆動します。

```typescript
class CommitPolicy {
  static manual(): CommitPolicy;
  static everyDocs(n: number): CommitPolicy;
  static intervalMs(ms: number): CommitPolicy;
}
```

| コンストラクタ | 説明 |
| :--- | :--- |
| `CommitPolicy.manual()` | デフォルト。自動コミットなし。呼び出し側がすべての `commit()` を駆動します。 |
| `CommitPolicy.everyDocs(n)` | `n` 件のドキュメントを適用するたびに自動コミットします。 |
| `CommitPolicy.intervalMs(ms)` | バックグラウンドタイマーで少なくとも `ms` ミリ秒ごとに自動コミットします（デフォルト: なし）。**ネイティブ専用 — wasm では no-op。** |

`everyDocs(n)` では、エンジンは `n` 件のドキュメントを適用するたびに 1 回
コミットします。カウンタは単発とバッチの両方の取り込みにまたがり、バッチの
**内部**でも発火します — `n` より大きい `putDocuments` 呼び出しはバッチの
途中で 1 回以上のコミットを引き起こします。`everyDocs(0)` は有効で、自動
コミットを無効化します。これは `CommitPolicy.manual()` と等価です。

`intervalMs(ms)` は `everyDocs` の時間ベース版です: バックグラウンドタイマーが
少なくとも `ms` ミリ秒ごとにコミットするため、取り込みがアイドル状態でも
末尾の部分的なバッチがコミットされます。これは**ネイティブ専用**です — 下記の
WASM の注意点を参照してください。

`commitPolicy` は `walSyncPolicy` と**直交**します: `walSyncPolicy` は永続性の
ために WAL をどの頻度で fsync するかを制御し、`commitPolicy` はバッファされた
書き込みをいつ検索可能な状態へ反映するかを制御します。両者は独立して設定
できます。

### WASM の注意点

`walSyncPolicy` の `maxIntervalMs` バックグラウンドタイマー（wasm では no-op）
とは異なり、`everyDocs` はバックグラウンドスレッドを**必要としません** —
ドキュメントカウンタは取り込み中にインラインでチェックされます — そのため
自動コミットは WebAssembly 上でも完全に動作します。

一方 `intervalMs` は `walSyncPolicy` の `maxIntervalMs` と同じくバックグラウンド
タイマーに依存しますが、wasm にはバックグラウンドスレッドがありません。
ファクトリはポータブルなポリシーコードがコンパイルできるよう値を構築します
が、タイマーは WebAssembly 上では決して動作せず、**`intervalMs` は wasm では
効果がありません** — タイマーによるコミットは一切発火しません。wasm での自動
コミットには `everyDocs` を使用してください。

```javascript
import { Index, Schema, CommitPolicy } from "./pkg/laurus_wasm.js";

const schema = new Schema();
schema.addTextField("title");

// 1000 件のドキュメントを適用するたびに自動コミット。
const index = await Index.open(
  "my-index",
  schema,
  undefined,
  CommitPolicy.everyDocs(1000),
);

for (let i = 0; i < 10000; i++) {
  await index.putDocument(`doc${i}`, { title: `Document ${i}` });
}
// エンジンは 10 回自動コミット済み。明示的な commit() は不要。
```

## クエリのキャッシュの上限

検索は、読んだものと計算したものを残し、次の検索で使い回します。`queryCacheLimits` は、
それに使うメモリの上限をバイト数で指定します。どちらの上限も、セグメントがいくつ
あっても、インデックス全体に対するものです（Issue #2105）。

```typescript
class QueryCacheLimits {
  constructor(maxCacheMemory?: number, maxFilterCacheMemory?: number);
  get maxCacheMemory(): number;
  get maxFilterCacheMemory(): number;
}
```

| パラメータ | デフォルト | 説明 |
| :--- | :--- | :--- |
| `maxCacheMemory` | 512 MiB | 検索した語の posting list と統計が使うメモリの上限。増やす目安は [Posting キャッシュ](../concepts/search/lexical_search.md#posting-キャッシュposting-cache) を参照してください。 |
| `maxFilterCacheMemory` | 128 MiB | filter がマッチしたドキュメントが使うメモリの上限。入る filter の数は [フィルタ結果キャッシュ](../concepts/search/lexical_search.md#フィルタ結果キャッシュfilter-result-cache) を参照してください。 |

省略した上限はデフォルトのままです。`0` にするとキャッシュを使いません。検索で
見つかるドキュメントは同じですが、毎回すべてを読み、計算し直します。メモリを先に
確保することはありません。上限はインデックスに保存されないので、開くたびに渡して
ください。

ページが使えるメモリが少ない場合は、上限を下げてください。WebAssembly が扱える
メモリは全部で 4 GiB までで、一度増えたメモリはブラウザーに返されません。

```javascript
import { Index, Schema, QueryCacheLimits } from "./pkg/laurus_wasm.js";

const schema = new Schema();
schema.addTextField("title");

// posting list と語の統計に 64 MiB まで、filter の結果に 16 MiB まで使います。
const limits = new QueryCacheLimits(64 * 1024 * 1024, 16 * 1024 * 1024);
console.log(limits.maxCacheMemory, limits.maxFilterCacheMemory);
// 67108864 16777216

const index = await Index.open("my-index", schema, undefined, undefined, limits);
```

## Schema

インデックスフィールドと埋め込み器を定義するビルダーです。

### コンストラクタ

#### `new Schema()`

空のスキーマを作成します。

### メソッド

#### `addTextField(name, stored?, indexed?, termVectors?, docValues?, analyzer?, multiValued?, positionIncrementGap?, highlightOffsets?, readings?)`

全文検索テキストフィールドを追加します。`docValues` は値を DocValues
（ソート・ファセット・集計が読み取る列指向ストア）にもコピーするかどうかを
制御します（Issue #1047、デフォルト `true`）。`stored` も `true` の場合のみ
有効です。`analyzer` にはパラメータ不要の組込名（`"standard"` /
`"english"` / `"keyword"` / `"simple"` / `"noop"`）または `addAnalyzer()`
で登録したランタイム analyzer 名を指定します。`multiValued: true` を指定すると
文字列の配列を受け付け（Issue #1175）、term クエリは**いずれかの要素**がタームを含めばマッチし、
フレーズクエリは slop が `positionIncrementGap`（デフォルト `100`。`0` にすると要素を連結したものとして付番）
に達しない限り 2 つの要素をまたぎません。値は文字列の配列として読み戻されます。
`highlightOffsets` に `true` を渡すと、フィールドのトークンをハイライトのために
保存し（Issue #1879）、検索は hit ごとに本文を解析し直さずにハイライトします。効くのは、
indexed かつ stored のフィールドだけです。最後の引数 `readings` に `true` を渡すと、
フィールドの語がどう読まれたかを記録し（Issue #2019）、綴りの訂正が、打った語と同じ読みの語を
候補にできるようにします。アナライザが読みを出す必要があり（`reading` を指定して構築した
`JapaneseAnalyzer`）、効くのは indexed のフィールドだけです。

日本語の形態素解析を行う場合は、まず `JapaneseAnalyzer` を IPADIC の
バイト列から構築し、`addAnalyzer()` で登録してください。
[`JapaneseAnalyzer.fromBytes`](#japaneseanalyzerfrombytesmetadata-dicttrie--mode-reading)
と [`addAnalyzer`](#addanalyzername-analyzer) を参照。

#### `addIntegerField(name, stored?, indexed?, multiValued?, docValues?)`

64 ビット整数フィールドを追加します。`multiValued: true` を指定すると整数配列を受け付け、
範囲クエリは**いずれかの値**が条件を満たせばマッチ（Lucene 流の "any match"、constant スコア）します。
`docValues` は上記を参照。

#### `addFloatField(name, stored?, indexed?, multiValued?, docValues?)`

64 ビット浮動小数点フィールドを追加します。`multiValued: true` を指定すると浮動小数点配列を受け付け、
範囲クエリは**いずれかの値**が条件を満たせばマッチ（Lucene 流の "any match"、constant スコア）します。
`docValues` は上記を参照。

#### `addBooleanField(name, stored?, indexed?, multiValued?, docValues?)`

真偽値フィールドを追加します。`multiValued: true` を指定すると真偽値の配列を受け付け、
`flags:true` のような term クエリは**いずれかの要素**がクエリの値と等しければマッチ
（Lucene 流の "any match"。各要素が独立した term posting になるため、要素の重複はヒット数ではなく
term frequency を増やします）します。値は真偽値の配列として読み戻されます。`docValues` は上記を参照。

#### `addDatetimeField(name, stored?, indexed?, multiValued?, docValues?)`

日時フィールドを追加します。`multiValued: true` を指定すると RFC 3339 文字列の配列を受け付け、
範囲クエリ（`searchDateTimeRange` および DSL の日付範囲）は**いずれかの時刻**が条件を満たせばマッチ
（Lucene 流の "any match"、constant スコア）します。値は UTC に正規化した RFC 3339 文字列の配列として
読み戻されます。`docValues` は上記を参照。

#### `addGeoField(name, stored?, indexed?, multiValued?, docValues?)`

地理座標フィールドを追加します。`multiValued: true` を指定すると `{ lat, lon }` オブジェクトの配列を受け付け、
距離 / バウンディングボックスクエリは**いずれかのポイント**が条件を満たせばマッチ（Lucene 流の "any match"）し、
スコアはドキュメント内で最も近いポイントで決まります。`docValues` は上記を参照。

#### `addGeo3dField(name, stored?, indexed?, multiValued?, docValues?)`

3D ECEF カルテシアン座標フィールド（x, y, z はメートル）を追加します。値は
`{ x, y, z }` オブジェクトで投入します。`multiValued: true` を指定すると `{ x, y, z }` オブジェクトの配列を受け付け、
3D クエリは**いずれかのポイント**が条件を満たせばマッチ（Lucene 流の "any match"）し、
スコアはドキュメント内で最も近いポイントで決まります。詳細は
[Geo3d の概念](../concepts/geo3d.md) を参照。`docValues` は上記を参照。

WASM バインディングは `GeoNearestQuery` / `GeoPolygonQuery` / `GeoPolylineQuery` /
`Geo3dDistanceQuery` / `Geo3dBoundingBoxQuery` / `Geo3dNearestQuery` /
`Geo3dPolylineQuery` / `Geo3dPolygonQuery` を JS クラスとして公開していません
（wasm-bindgen は `dyn Query` トレイトオブジェクトを公開できないため）。代わりに上記の
`Index.searchGeoNearest` / `Index.searchGeoPolygon` / `Index.searchGeoPolyline` /
`Index.searchGeo3dDistance` / `Index.searchGeo3dBoundingBox` /
`Index.searchGeo3dNearest` / `Index.searchGeo3dPolyline` /
`Index.searchGeo3dPolygon` メソッドを使用して
ください。ほかの句と組み合わせるときはクエリ DSL を使います。

#### `addBytesField(name, stored?, multiValued?)`

バイナリデータフィールドを追加します。`docValues` オプションはありません
—— `Bytes` の値は設定にかかわらず DocValues に一切書き込まれないためです。
`multiValued: true` を指定すると base64 文字列の配列を受け付け（Issue #1176）、
単一の base64 文字列と同じ方法でスキーマ対応の変換が要素ごとにデコードします。
`Bytes` はそもそもインデックスされないため、他の `multiValued` オプションと異なり
クエリ一致の意味論はなく、保存時の形と取り込み時の許容個数を変えるだけです。
値は MIME を落としたバイト整数配列の配列として読み戻され、スカラーフィールドと
同じ入出力の非対称性を持ちます。

#### `addHnswField(name, dimension, distance?, m?, efConstruction?, defaultEfSearch?, embedder?, quantizer?, subvectorCount?, rerankStorage?, pqCodebookPath?, baseWeight?)`

HNSW ベクトルインデックスフィールドを追加します。

- `distance`: `"cosine"`（デフォルト）、`"euclidean"`、`"dot_product"`、`"manhattan"`、`"angular"`
- `m`: 分岐係数（デフォルト 16）
- `efConstruction`: 構築時の探索幅（デフォルト 200）
- `defaultEfSearch`: クエリ時の `ef_search`（候補リストサイズ）のスキーマレベルデフォルト。省略時は `efConstruction` と 50 の大きいほうの 2 倍を使い、既定の `efConstruction`（200）では 400 です（[スキーマとフィールド](../concepts/schema_and_fields.md#default_ef_search-検索時の-recall-調整パラメータ)を参照）
- `quantizer`: `"scalar_8bit"`（デフォルト）、`"float16"`、または `"product_quantization"`（`subvectorCount` が必須）
- `subvectorCount`: PQ サブベクトル数。`dimension` を割り切れる値を指定します
- `rerankStorage`: 省略（デフォルト）するか、`"f32"` を指定して完全精度のリランクサイドカーを保存します
- `pqCodebookPath`: 省略（デフォルト）するか、segment 間で再利用する共有 PQ codebook のストレージ相対ファイル名（Issue #631）を指定します（segment ごとの学習の代替）
- `baseWeight`: 他の vector フィールドと同時に検索されたときの、このフィールドの相対的なスコアリング優先度（デフォルト `1.0`、Issue #1084）。[ウェイト](../concepts/search/vector_search.md#ウェイト)を参照してください

#### `addFlatField(name, dimension, distance?, embedder?, baseWeight?, quantizer?)`

全探索ベクトルインデックスフィールドを追加します。

- `quantizer`: `"scalar_8bit"`（デフォルト）または `"float16"`。`"product_quantization"` は HNSW 専用で、指定すると例外を投げます

#### `addIvfField(name, dimension, distance?, nClusters?, nProbe?, embedder?, baseWeight?, quantizer?)`

IVF ベクトルインデックスフィールドを追加します。

- `nClusters`: パーティショニングクラスタ数（デフォルト 100）
- `nProbe`: 検索時にプローブするクラスタ数の下限（デフォルト 1）
- `quantizer`: `"scalar_8bit"`（デフォルト）または `"float16"`。`"product_quantization"` は HNSW 専用で、指定すると例外を投げます

**ベクトル量子化とリランクストレージ**（HNSW フィールド。`quantizer` は Flat・IVF フィールドでも指定可）:

- `quantizer` — `"scalar_8bit"`（デフォルト、4 倍圧縮）、`"float16"`（IEEE 754 半精度、2 倍圧縮、学習不要。Issue #623）、または高圧縮率の `"product_quantization"`。Product quantization では `subvectorCount`（`dimension` を割り切れる値）が必須で、HNSW 専用です。
- `rerankStorage` — `"f32"` を指定すると完全精度の `*.hnsw.f32` サイドカーを書き出し、厳密な Stage-2 リランクを有効化します。省略すると int8 のみのセグメントを維持します。
- `pqCodebookPath` — 共有 PQ codebook のストレージ相対ファイル名（Issue #631）。`laurus train pq-codebook` CLI コマンドで一度だけ学習します。`quantizer: "product_quantization"` との組み合わせでのみ意味を持ち、以後の commit は segment ごとの k-means 再学習の代わりに学習済み codebook で encode します。省略すると segment ごとの学習を維持します。

#### `addMultiVectorField(name, dimension, distance?, embedder?, storage?, poolFactor?)`

MultiVector フィールドを追加します（Issue #1351）。ColBERT 型モデルのトークンごとの埋め込みのように、文書ごとに可変本数のトークンベクトルを保持します。ANN 索引は持たず、検索の対象にもなりません。読むのは [late interaction による再採点](#late-interaction-による再採点)だけです。[スキーマとフィールド → MultiVector フィールド](../concepts/schema_and_fields.md#multivector-フィールド)を参照してください。

- `dimension`: 各トークンベクトルの長さ。0 より大きい値
- `distance`: `"cosine"`（デフォルト。書き込み時に L2 正規化）または `"dot_product"`
- `embedder`: [`addEmbedder`](#addembeddername-config) で登録した `"token_callback"` Embedder の名前（省略可）。テキストの値と再採点のクエリテキストを埋め込みます
- `storage`: トークンベクトルのディスク上の要素種別（Issue #1346）— `"f32"`（デフォルト、正確）、`"f16"`（2倍小さい）、`"int8"`（約4倍小さい）、`"binary"`（32倍小さい、要素あたり 1 bit。`"cosine"` が必要）
- `poolFactor`: Token pooling（Issue #1346）— インデックス時に似たトークンベクトルを平均して、各文書のトークンベクトルを約 `1 / poolFactor` に減らす（デフォルト `1` はすべて保存、`0` は例外）

オプションはフィールドの追加時に検証され、`dimension` が 0 の場合、上記以外の `distance`、または認識できない `storage` は例外になります。

値は、トークンごとに 1 つの配列を持つ入れ子の数値配列（`tokens: [[0.1, 0.2], [0.3, 0.4]]`）で、フィールドの次元のベクトルを 1〜8,192 本保持します。フィールドに `"token_callback"` Embedder がある場合は文字列の値も使え、文書のインデックス時にコールバックが role `"document"` で埋め込みます。トークンベクトルは保存されないため、`getDocuments` や検索結果にこのフィールドは含まれません。

```javascript
schema.addMultiVectorField("tokens", 2, "dot_product");
// ...
await index.putDocument("doc1", { title: "Rust", tokens: [[0.9, 0.2], [0.1, 0.8]] });
```

上記のどの `add*Field` メソッドも、`name` が `_`（`_id` を除く）で始まる場合と、`:` を含む場合は例外を投げ、何も追加しない。`fromToml` で読み込んだスキーマはそのようなフィールドを引き続き受け付けるため、永続化済みのスキーマも読み込めるが、そのスキーマから新しい `Index` を作成すると例外を投げる。`:` を含むフィールド名をスキーマかセグメントに持つ既存のインデックスを開くときも、例外を投げる。詳細は[フィールド命名規則](../laurus-cli/schema_format.md#フィールド命名規則)を参照。

#### `addAnalyzer(name, analyzer)`

事前に構築した analyzer インスタンスを `name` で登録します。テキスト
フィールドが `Named` 形式で analyzer を参照するときに、組込名や
`schema.analyzers` 定義よりも先に解決されます。

現状は [`JapaneseAnalyzer.fromBytes`](#japaneseanalyzerfrombytesmetadata-dicttrie--mode-reading)
で構築した `JapaneseAnalyzer` のみ受け付けます。ブラウザ WASM では
`{ "language": "japanese", "dict": ... }` プリセットがファイルシステム
パスを解決できないため、ランタイムレジストリ経由が日本語 analyzer を
利用する唯一の現実的な経路です。

```javascript
import { JapaneseAnalyzer, Schema } from "laurus-wasm";
import { downloadDictionary, loadDictionaryFiles } from "laurus-wasm/opfs";

await downloadDictionary("./dict/lindera-ipadic.zip", "ipadic");
const f = await loadDictionaryFiles("ipadic");
const ja = JapaneseAnalyzer.fromBytes(
  f.metadata, f.dictTrie, f.dictValsIdx, f.dictVals,
  f.dictWordsIdx, f.dictWords, f.matrixMtx, f.charDef, f.unk, "normal",
);

const schema = new Schema();
schema.addAnalyzer("ja-ipadic", ja);
schema.addTextField("body", undefined, undefined, undefined, undefined, "ja-ipadic");
```

#### `addEmbedder(name, config)`

名前付き埋め込み器を登録します。WASM では以下の 3 種類の `type` をサポートします:

- `"precomputed"` — 埋め込みは行いません。ベクトルは `putDocument()` /
  `searchVector()` 経由で直接渡します。
- `"callback"` — JavaScript コールバック `embed: (text) => Promise<number[]>` を
  登録します。エンジンがインジェスト時および `searchVectorText()` で呼び出します。
  Transformers.js などのブラウザ内埋め込みライブラリと組み合わせることで、
  エンジン内自動埋め込みが可能になります。
- `"token_callback"` — [MultiVector フィールド](#addmultivectorfieldname-dimension-distance-embedder-storage-poolfactor)
  用に、JavaScript コールバック
  `embed: (text, role) => number[][] | Promise<number[][]>` と `dimension`
  （正の整数）を登録します（Issue #1351）。late interaction モデルはクエリと
  文書を別々にエンコードするため、`role` には `"query"` または `"document"` が
  渡されます。コールバックはトークンごとに長さ `dimension` のベクトルを 1 本ずつ
  返します。値をそのまま返しても Promise で返しても構いません。エンジンは
  フィールドのテキストの値に対して role `"document"` で、再採点の `text` に
  対して role `"query"` で呼び出します。`dimension` はインデックスの作成時・
  オープン時に MultiVector フィールドと照合され、一致しない場合は
  `Index.create` / `Index.open` が例外を投げます
  （`... produces N-dimensional token vectors`）。返された配列に数値でない要素が
  あるとエラーになります（0 として黙って扱われることはありません）。

関数はシリアライズできないため、どちらのコールバック型もスキーマ TOML
（`toToml()` や `Index.open` が永続化するスキーマ）には `"precomputed"` として
記録されます。コールバックが必要なセッションでは、`Index.open` に渡すスキーマで
毎回登録し直してください。

`"token_callback"` は、WASM にはないネイティブの `candle_colbert` Embedder の
代わりになります（[Embedding 戦略](../laurus-wasm.md#embedding-戦略)を参照）。

`"precomputed"` の `model` や `"callback"` の `dimension` のように、その `type` が
取らないキーは、キーを名指しする例外になります（Issue #1700）。他のバインディングの
エンベダーの定義と同じです。

```javascript
// Precomputed embedder
schema.addEmbedder("precomputed-embedder", { type: "precomputed" });

// Callback embedder（例: Transformers.js）
schema.addEmbedder("callback-embedder", {
  type: "callback",
  embed: async (text) => {
    const output = await pipeline(text, { pooling: "mean", normalize: true });
    return Array.from(output.data);
  },
});

// MultiVector フィールド用の Token callback embedder（例: ブラウザで動く ColBERT モデル）
schema.addEmbedder("colbert", {
  type: "token_callback",
  embed: async (text, role) => myColbert.encode(text, role), // number[][]
  dimension: 128,
});
schema.addMultiVectorField("body_colbert", 128, "cosine", "colbert");
```

#### `addAnalyzerDefinition(name, definition)`

カスタムアナライザ定義を登録します。必須のトークナイザに加え、省略可能な文字フィルタ・
トークンフィルタのチェーンで構成されます。上記の
[`addAnalyzer`](#addanalyzername-analyzer) とは別概念です。あちらは事前構築済みの
ランタイムアナライザオブジェクト（現状 `JapaneseAnalyzer` のみ）を登録するのに対し、
こちらはシリアライズ可能な JSON 形式のコンポーネント（`laurus-cli create index --schema`
や他の言語バインディングと同じ形式）からアナライザを宣言します。

`definition.tokenizer` は必須、`definition.charFilters` と
`definition.tokenFilters` は省略可能な配列です。各コンポーネントはスキーマ TOML/JSON
形式と同じ `{ type: "...", ... }` 形式を使います（下記参照）。コンポーネント内部の
キーはこのワイヤ形式に合わせて snake_case のままです。外側のラッパーキー
（`charFilters`/`tokenFilters`）のみ、このバインディング独自の camelCase 規約に従います。

`definition` のこの 3 つ以外のキーと、コンポーネントが取らないキー（引数を取らない
コンポーネントも同じで、`{ type: "lowercase" }` の `words` などが当たります）は、
キーを名指しする例外になります（Issue #1700）。値が `undefined` のプロパティは、
書かないのと同じです。

組み込みアナライザ用に予約された名前（`standard`、`keyword`、`english`、`simple`、
`noop`）は例外になり、その名前を定義したスキーマ（`fromToml` で読み込んだものなど）で
`Index.create` や初回の `Index.open` をする場合も同じです。`addAnalyzer` は対象外です。
ランタイムアナライザは組み込みより先に解決されるため、組み込みと同じ名前で登録しても効きます。

```javascript
const schema = new Schema();
schema.addAnalyzerDefinition("ngram3", {
  tokenizer: { type: "ngram", min_gram: 3, max_gram: 3 },
});
schema.addTextField("title", undefined, undefined, undefined, undefined, "ngram3");
```

#### `analyzerNames()`

`addAnalyzerDefinition` で登録された、または TOML から読み込まれたカスタムアナライザの
名前一覧を返します。

#### `Schema.fromToml(tomlStr)` *(静的メソッド)*

`laurus-cli create index --schema` と同じ形式の TOML 文字列からスキーマを読み込みます。
ファイルパス版は提供しません（ブラウザ WASM ターゲットにはファイルシステムがないため）。
フォーマットが宣言していないキーは、キーを名指しする例外になります（Issue #1700）。

#### `toToml()`

このスキーマを `laurus-cli` と同じ形式の TOML 文字列にシリアライズします。

#### `setDefaultFields(fields)`

デフォルト検索フィールドを設定します。

#### `setDynamicFieldPolicy(policy)`

ドキュメントに含まれるがスキーマに宣言されていないフィールドの扱いを設定します。`policy` は `"strict"` / `"dynamic"`（デフォルト）/ `"ignore"` のいずれか（大文字小文字を無視）。不正な値を渡すと例外をスローします。

- `"strict"` — ドキュメントを拒否
- `"dynamic"` — 各未宣言フィールドの型を推論してスキーマに追加。**警告**: integer フィールドに入ってきた float 値は静かに切り捨てられます（`3.14` → `3`）
- `"ignore"` — 未宣言フィールドを静かに破棄

詳細な挙動マトリクスは [スキーマとフィールド](../concepts/schema_and_fields.md#動的スキーマ) を参照してください。

#### `dynamicFieldPolicy()`

現在のポリシーを小文字の文字列で返します。

#### `fieldNames()`

定義済みフィールド名の配列を返します。

#### `toString()`

スキーマの文字列表現（`"Schema(fields=[...])"` 形式）を返します。

### アナライザコンポーネント

`addAnalyzerDefinition(name, definition)` と `[analyzers.<name>]` TOML
セクションで使用します。`definition.tokenizer` は単一のオブジェクト、
`definition.charFilters`/`definition.tokenFilters` はオブジェクトの配列で、
配列の順序どおりに適用されます。

各コンポーネントの説明を含む正規のリファレンスは [スキーマフォーマットリファレンス → アナライザ](../laurus-cli/schema_format.md#アナライザ) を参照してください。

**トークナイザ**（`tokenizer`、必ず1つ）:

| `type` | 必須キー | 省略可能キー |
| :--- | :--- | :--- |
| `"whitespace"` | -- | -- |
| `"unicode_word"` | -- | -- |
| `"regex"` | -- | `pattern`（デフォルト `\w+`）、`gaps`（デフォルト `false`） |
| `"ngram"` | `min_gram`、`max_gram` | -- |
| `"lindera"` | `mode`、`dict` | `user_dict`、`reading` |
| `"whole"` | -- | -- |

**文字フィルタ**（`charFilters`、トークン化前の生テキストに適用）:

| `type` | 必須キー | 省略可能キー |
| :--- | :--- | :--- |
| `"unicode_normalization"` | `form`（`"nfc"`/`"nfd"`/`"nfkc"`/`"nfkd"`） | -- |
| `"pattern_replace"` | `pattern`、`replacement` | -- |
| `"mapping"` | `mapping`（置換用のオブジェクト） | -- |
| `"japanese_iteration_mark"` | -- | `kanji`（デフォルト `true`）、`kana`（デフォルト `true`） |

**トークンフィルタ**（`tokenFilters`、トークン化後のトークン列に適用）:

| `type` | 必須キー | 省略可能キー |
| :--- | :--- | :--- |
| `"lowercase"` | -- | -- |
| `"stop"` | -- | `words`（デフォルト: 英語のストップワード）、`remove_stopped`（デフォルト `true`。`false` なら後ろの `"shingle"` のために印を付ける。Issue #2004） |
| `"stem"` | -- | `stem_type`（`"porter"`/`"simple"`/`"identity"`） |
| `"boost"` | `boost` | -- |
| `"limit"` | `limit` | -- |
| `"strip"` | -- | -- |
| `"remove_empty"` | -- | -- |
| `"flatten_graph"` | -- | -- |
| `"shingle"` | -- | `min_shingle_size`、`max_shingle_size`、`output_unigrams`、`output_unigrams_if_no_shingles`、`token_separator`、`filler_token`（Issue #2004。[スキーマの形式](../laurus-cli/schema_format.md#トークンフィルタ)を参照） |

ここでの `"lindera"` トークナイザは、上記の `JapaneseAnalyzer.fromBytes` で構築する
日本語アナライザとは別の経路である点に注意してください。`lindera` トークナイザ定義の
`dict` は*ファイルシステムパス*を指定するため、ブラウザでは解決できません。
`laurus-wasm` を実ファイルシステムを持つブラウザ以外の WASM ホストで動かす場合にのみ
有用です。ブラウザから呼び出す場合は、引き続き `JapaneseAnalyzer.fromBytes` +
`addAnalyzer` を使用してください。

## SearchResponse

検索メソッドが返す値です（Issue #1472）。

```typescript
interface SearchResponse {
  results: SearchResult[]; // 結果のページ
  totalHits?: {            // search の trackTotalHits を指定したときの総ヒット数
    value: number;           // 数えた一致する文書の数
    relation: "eq" | "gte";  // value が正確な数なら "eq"、下限なら "gte"
  };
}
```

`totalHits` は、求めなければありません。HTTP gateway が `"total_hits"` を省くのと同じ扱いです。relation は、HTTP gateway・MCP・CLI と同じ値です。[総ヒット数](#総ヒット数)を参照してください。

## SearchResult

検索の 1 件の結果で、`SearchResponse.results` の要素です。

```typescript
interface SearchResult {
  id: string;
  score: number;
  document: object | null;
  highlights: Record<string, string[]>;
  groupKey: string | number | boolean | null;
  innerHits: SearchResult[];
  distance: number | null;
}
```

`highlights` はリクエストの `highlight.fields` で指定した各フィールドをハイライト済みフラグメント（最も良いものが先頭）にマッピングします。ハイライトされなかったフィールドはオブジェクトに現れず、`highlight` を要求しなかった場合 `highlights` は `{}` になります。詳細は[ハイライト](#ハイライト)を参照してください。

`groupBy` を指定した場合、`groupKey` は結果のグループが共有する値です（DateTime の値は RFC 3339 の文字列。値を持たない hit では `null`）。`innerHits` にはグループの残りの hit が順位順に入り、それぞれ同じ `groupKey` を持ち、自身の inner hits は持ちません。グループ化しない検索では、`groupKey` は `null`、`innerHits` は空です。詳細は[検索結果のグループ化](#検索結果のグループ化)を参照してください。

`distance` か、`center` のある `sortBy` を指定した場合、`distance` は文書の最も近い点と基準点との距離（メートル）です。グループの inner hits も持ちます。点の無い文書と、どちらも指定しなかった検索では `null` です。詳細は[並べ替えと距離](#並べ替えと距離)を参照してください。

## Analysis

### JapaneseAnalyzer

Lindera 辞書のバイト列から構築する日本語形態素解析 analyzer。
ブラウザ WASM には実ファイルシステムが無いため、標準の
`{ "language": "japanese", "dict": "/path/to/ipadic" }` プリセットは
利用できません。代わりに Lindera 辞書アーカイブ（典型的には
`lindera-ipadic-X.Y.Z.zip`）を取得して [OPFS ヘルパ](#opfs-ヘルパ) で
OPFS に保存し、9 つのコンポーネントバイト配列を
`JapaneseAnalyzer.fromBytes` に渡してください。アーカイブは laurus が使う
Lindera の版（7.1.0）のものでなければなりません。Lindera 6.x のアーカイブの
ように辞書の形式が違うものは、合う辞書を作り直すか取得するよう促す
メッセージで拒否されます（Issue #1795）。

#### `JapaneseAnalyzer.fromBytes(metadata, dictTrie, ..., mode?, reading?)`

IPADIC のバイト列から analyzer を構築する static ファクトリ。

引数（`mode` と `reading` 以外はすべて `Uint8Array`）:

| 引数 | 対応するファイル |
| ---- | ---- |
| `metadata` | `metadata.json` |
| `dictTrie` | `dict.trie`（prefix trie） |
| `dictValsIdx` | `dict.valsidx` |
| `dictVals` | `dict.vals` |
| `dictWordsIdx` | `dict.wordsidx` |
| `dictWords` | `dict.words` |
| `matrixMtx` | `matrix.mtx` |
| `charDef` | `char_def.bin` |
| `unk` | `unk.bin` |
| `mode` | `"normal"`（デフォルト）/ `"decompose"` |
| `reading` | 各トークンの読みを取る辞書の欄の名前（Issue #2019）。IPADIC は `"reading"`、UniDic は `"phonological_surface_form"`。省略するとトークンに読みは付かない。`readings` のフィールドに要る |

いずれかのコンポーネントの deserialization に失敗した場合、mode 文字列が
不正な場合、または辞書に `reading` という名前の欄が無い場合は throw します。

```javascript
import { JapaneseAnalyzer } from "laurus-wasm";
import { loadDictionaryFiles } from "laurus-wasm/opfs";

const f = await loadDictionaryFiles("ipadic");
const ja = JapaneseAnalyzer.fromBytes(
  f.metadata, f.dictTrie, f.dictValsIdx, f.dictVals,
  f.dictWordsIdx, f.dictWords, f.matrixMtx, f.charDef, f.unk,
  "normal",
);
```

パイプラインは
`NFKC 正規化 → 日本語 iteration mark 正規化 → Lindera 形態素解析 → lowercase → 日本語 stop word フィルタ`
で、ネイティブ側の `japanese` プリセットと完全に一致します。

### OPFS ヘルパ

`laurus-wasm/opfs` サブパスは、Lindera 辞書をブラウザの Origin
Private File System にダウンロード・保存・読込するヘルパを提供します。
`JapaneseAnalyzer.fromBytes` と組み合わせて使用します。

```javascript
import {
  downloadDictionary,
  getDictionaryVersion,
  loadDictionaryFiles,
  hasDictionary,
  listDictionaries,
  removeDictionary,
} from "laurus-wasm/opfs";
```

| 関数 | 説明 |
| ---- | ---- |
| `downloadDictionary(url, name, options?)` | `.zip` を fetch し、Web の `DecompressionStream` API で展開して、Lindera 9 ファイルを OPFS の `laurus/dictionaries/<name>/` 配下に保存します。`options.onProgress({ phase, loaded?, total? })` で進捗通知を受け取れます。`options.version` を渡すとファイルと並べてバージョンスタンプを保存します（下記参照）。 |
| `getDictionaryVersion(name)` | `downloadDictionary` が保存したバージョンスタンプを返します。辞書またはスタンプが存在しない場合は `null` を返します。 |
| `loadDictionaryFiles(name)` | 9 ファイルを `{ metadata, dictTrie, dictValsIdx, dictVals, dictWordsIdx, dictWords, matrixMtx, charDef, unk }` オブジェクトとして読み出し、`JapaneseAnalyzer.fromBytes` にそのまま渡せる形にします。 |
| `hasDictionary(name)` | 辞書ディレクトリが OPFS にあれば `true`。 |
| `listDictionaries()` | 保存済み辞書名の配列を返します。 |
| `removeDictionary(name)` | 辞書ディレクトリを削除します。 |

辞書のバイナリ形式は WASM バイナリにコンパイルされた Lindera
（およびその依存 daachorse）のバージョンに紐づいており、アプリが
Lindera を更新すると OPFS にキャッシュ済みの辞書は読めなくなります
（`InvalidAutomatonError` でデシリアライズに失敗します）。ダウンロード時に
zip の対象 Lindera バージョンを `options.version` として渡し、起動時に
`getDictionaryVersion(name)` を現在のビルドが期待するバージョンと比較して、
不一致なら再ダウンロードしてください。スタンプが `null` の場合も
不一致として扱います。

ブラウザ CORS の制約により GitHub Releases から直接 fetch できないため、
zip はアプリと同一オリジンで配信してください（Laurus デモではデプロイ
時に `./dict/lindera-ipadic.zip` を WASM と同じパスに同梱します）。

### WhitespaceTokenizer

```javascript
const tokenizer = new WhitespaceTokenizer();
const tokens = tokenizer.tokenize("hello world");
// [{ text, position, startOffset, endOffset, boost, stopped, positionIncrement, positionLength, tokenType }]
```

空白を境界としてテキストを分割し、`Token` オブジェクトの配列を返します。

`startOffset` と `endOffset` は、元テキストの UTF-8 バイトオフセットです。非 ASCII のテキストでは JavaScript の文字列（UTF-16）の添字と一致しないため、エンコードしたバイト列を切り出します: `new TextDecoder().decode(new TextEncoder().encode(text).slice(tok.startOffset, tok.endOffset))`。

`tokenType` は `"alphanum"`、`"num"`、`"cjk"`、`"katakana"`、`"hiragana"`、`"hangul"`、`"punctuation"`、`"whitespace"`、`"synonym"`、`"email"`、`"url"`、`"other"` のいずれかです。

### SynonymDictionary

```javascript
const dict = new SynonymDictionary();
dict.addSynonymGroup(["ml", "machine learning"]);
```

同義語グループの辞書。グループ内のすべての語句が互いに同義語として扱われます。

### SynonymGraphFilter

```javascript
new SynonymGraphFilter(dictionary, keepOriginal = true, boost = 1.0)
```

- `dictionary` (`SynonymDictionary`) — 同義語グループのソース。
- `keepOriginal` (boolean, デフォルト `true`) — 元のトークンを挿入された同義語と
  並べて保持します。
- `boost` (number, デフォルト `1.0`、重みなし) — 同義語ごとの重み。同義語の最初の
  語のトークンに付き、複数語の同義語のほかの語は `1` のままです。

```javascript
const filter = new SynonymGraphFilter(dict, true, 0.8);
const expanded = filter.apply(tokens);
```

`SynonymDictionary` の同義語でトークンを展開するトークンフィルターです。

`apply` は各トークンのオフセットと種別を保ち、挿入する同義語には種別 `"synonym"` と、置き換える語のオフセットを付けます。未知の `tokenType` を渡すと例外を投げます。手で組み立てたトークンでは `tokenType` を省略できますが、その場合、複数語の同義語は語のオフセットが連続しているときだけ一致するため、空白で区切られた語には `tokenType: "alphanum"` を付けてください。

`apply` に渡すトークンの位置とオフセットも[整数の引数](#整数の引数)で、エラーはトークンを示します（例: `SynonymGraphFilter.apply: tokens[1].position must be an integer from 0 to 4294967295, got -1`）。

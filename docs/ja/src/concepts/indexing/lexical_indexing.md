# Lexical インデキシング

Lexical インデキシングは、キーワードベースの検索を支える仕組みです。ドキュメントのテキストフィールドがインデキシングされると、Laurus は**転置インデックス（Inverted Index）** を構築します。これは、タームからそのタームを含むドキュメントへのマッピングを行うデータ構造です。

## Lexical インデキシングの仕組み

```mermaid
sequenceDiagram
    participant Doc as Document
    participant Analyzer
    participant Writer as IndexWriter
    participant Seg as Segment

    Doc->>Analyzer: "The quick brown fox"
    Analyzer->>Analyzer: Tokenize + Filter
    Analyzer-->>Writer: ["quick", "brown", "fox"]
    Writer->>Writer: Buffer in memory
    Writer->>Seg: Flush to segment when the buffer fills, and on commit()
```

### ステップごとの流れ

1. **解析（Analyze）**: テキストが設定されたアナライザー（トークナイザー + フィルター）を通過し、正規化されたタームのストリームが生成される
2. **バッファリング（Buffer）**: タームはフィールドごとに、インメモリのポスティングリストへすぐに追加される。書き込みバッファには、フラッシュに必要な文書の格納値・フィールド長・数値ポイントだけが残る
3. **フラッシュとコミット（Flush and commit）**: バッファが `max_buffered_docs`（デフォルト 10,000 件）か推定メモリ `max_buffer_memory`（デフォルト 64 MiB。バッファ中の文書とポスティングリストの合計）に達すると、まだ見えない新しいセグメントにフラッシュされる。`commit()` は残りをフラッシュし、それらのセグメントをまとめて公開する

## 転置インデックス（Inverted Index）

転置インデックスは、基本的にタームからドキュメントリストへのマップです。

```mermaid
graph LR
    subgraph "Term Dictionary"
        T1["'brown'"]
        T2["'fox'"]
        T3["'quick'"]
        T4["'rust'"]
    end

    subgraph "Posting Lists"
        P1["doc_1, doc_3"]
        P2["doc_1"]
        P3["doc_1, doc_2"]
        P4["doc_2, doc_3"]
    end

    T1 --> P1
    T2 --> P2
    T3 --> P3
    T4 --> P4
```

| コンポーネント | 説明 |
| :--- | :--- |
| **Term Dictionary** | インデックス内のユニークなタームのソート済み辞書。**ディスク形式**は Lucene `BlockTreeTermsWriter` 互換のブロックツリー（FST + 128 ターム単位の front-coded ブロック + bit-packed `TermInfo`）でファイルサイズを最小化。このバイト列は、マップした `.dict` からその場で読み、それ以外のときはヒープのコピーから読む。**メモリ**には、各ブロックの最後のタームの先頭 16 バイトを持つ block index（1 ブロック 24 バイト）だけを持ち、タームは持たない。`get` は block index でブロックを特定してその中を走査し、タームの `TermInfo` をブロックから復号する。順にたどるときはカーソルを使う。完全一致検索、順序イテレーション、プレフィックススキャンに対応 |
| **Posting Lists** | 各タームに対する、ドキュメント ID とメタデータ（ターム頻度、位置情報）のリスト |
| **Doc Values** | 数値フィールドや日付フィールドでのソート/フィルター操作のためのカラム指向ストレージ |

### Posting List の内容

Posting List の各エントリには以下の情報が含まれます。

| フィールド | 説明 |
| :--- | :--- |
| Document ID | 内部 `u64` 識別子 |
| Term Frequency | そのドキュメント内でタームが出現する回数 |
| Positions（オプション） | ドキュメント内でタームが出現する位置（フレーズクエリに必要）。多値テキストフィールドの各要素は、フィールドの `position_increment_gap` で区切られた 1 本の昇順の位置列を共有する |
| Weight | このポスティングのスコアウェイト。既定値は `1.0` で、Laurus が書き出すポスティングは常にこの値を持つ。リスト内のすべてのウェイトが `1.0` の場合、ウェイトセクションはディスクから完全に省かれる（v3 と v4） |

### On-Disk Posting レイアウト

Posting list は **structure-of-arrays** レイアウトで保存され、各フィールドが
それぞれ連続したセクションに書かれます。ドキュメント ID とターム頻度は
固定長の **128 整数ブロック**単位でビットパックされ（ドキュメント ID は
Frame-of-Reference + ソート済みデルタ）、端数の末尾ブロックは varint に
フォールバックします。これは Tantivy および Lucene 9 が採用する on-disk
形式と同じで、[`bitpacking`](https://crates.io/crates/bitpacking) クレートに
よる SIMD デコードが効きます。

```text
[term, total_frequency, doc_frequency, posting_count N, any_positions, any_weights]
[Skip levels              — v2 と v3 だけ: num_levels + レベルごと (len + u32 doc_ids)]
[Section 1: doc_ids       — N/128 ビットパックブロック + varint 末尾]
[Section 2: frequencies   — N/128 ビットパックブロック + varint 末尾]
[Section 3: weights       — N 個の生 f32（any_weights == 1 のときのみ）]
[Section 4: positions     — ポスティングごとのフラグ + varint デルタ（存在する場合のみ）]
```

2 つのヘッダフラグが 2 つの省略可能セクションを制御します。`any_positions` は
従来から Section 4 を制御しており、`any_weights` は **v3** で追加され、同じ形で
Section 3 を制御します。Laurus が書き出すポスティングは常に既定値 `1.0` の
ウェイトを持つため、writer が生成するセグメントでは Section 3 が常に省かれ、
posting list は v2 と比べて `4N - 1` バイト小さくなります ── ポスティング
あたり 4 バイトの削減から、リストあたり 1 バイトのフラグを差し引いた値です。
10 億ポスティングでは、書き込み・読み出し・キャッシュのいずれもしなくて
済むバイト数が約 4 GB になります。

この削減によって形式が lossy になることはありません。`1.0` 以外のウェイトが
1 つでもあればフラグが立って Section 3 が復活し、すべての値が厳密に往復します。

セグメント内のドキュメント ID は `u32` に収まる必要があります。`u32::MAX` を
超える値のエンコードは、ビットパックされたセグメントを黙って破損させないよう、
明確なエラーで即座に失敗します。

デコーダは SoA ネイティブの高速パス（`PostingList::decode_soa`）を提供し、
中間的な `Vec<Posting>` の再構築を挟まずに `doc_id` と `frequency` の
parallel な `Vec<u32>` スライスをディスクから直接生成します。クエリ
イテレータはこのスライスを保持するため、`next()` は 40 バイトの `Posting`
構造体をストライドせず、密なスライス上で `u32` カーソルを 1 つ進めるだけで
済みます。

### Multi-Level Skip Table

v2 と v3 の形式で `N ≥ 8` ポスティングを持つ posting list はヘッダ直後に
Lucene-90 互換のマルチレベルスキップテーブル（v2 フォーマットで導入）を
持ちます。各レベルは `doc_ids` 上の固定ストライド窓の "末尾 doc id" を
保持し、レベル 0 は `SKIP_INTERVAL = 8` ポスティングごとに 1 エントリ、
レベル 1 は `8²`、トップレベルは 1 エントリに収束するまで重ねます。
Issue #1854 から `skip_to` はこの表を読みません（次の段落）。さらに
Issue #1929 から書く側も表を書きません。新しいセグメントを書く形式 v4 は、
v3 から表を除いたものです。MS MARCO の 1,000,000 passage では、表は
posting のバイト数の 6.3%（10,000 文書のセグメント）〜9.3%（1 セグメント）、
encode の命令数の 4.9%、decode の 2.7% を占めていました。デコーダは
v2・v3 の表を doc id と照合するためだけに読み（後の段落）、照合した後は
捨てます。
デコードした posting list は表をメモリに持たず、posting キャッシュも
持ちません（Issue #1858）。

`PostingIterator::skip_to(target)` は、デコード済みの `doc_ids` を
iterator の今の位置から探します（Issue #1854）。今の doc id が目標に
届いていれば、その場に留まります。届いていなければ galloping
（指数探索）で進みます。1 件先、2 件先、4 件先と間を倍にして目標に
届く posting を探し、最後の区間を二分探索します。`d` 件先の目標には
およそ `2 · log2(d)` 回の比較で着き、遠い目標でも `O(log N)` を
超えません。AND の目標はたいてい数件先にあるので、#503 の走査のように
呼ぶたびに表の一番上の段から降りる手間を払わずに済みます。Lucene の
postings の `advance` も、今のブロックの内側は今の位置から探し、
その先に出るときだけ skip のデータを使います。

セグメントが複数ある reader は、語の posting を、セグメントごとの
iterator を doc id の順に束ねた iterator から読みます。その `skip_to` は、
まず `next()` と同じく 1 件進みます。まだ目標に届かなければ、目標より
手前にあるセグメントの iterator だけを、それぞれ上の `skip_to` で進め、
ほかには触れません（Issue #1859）。1 件先の目標は 1 歩で、遠い目標は
手前のセグメントごとに 1 回の galloping で届きます。以前は束ねた posting を
1 件ずつたどっていました。
セグメントごとではなく索引全体で流れる検索
（エンジンの filter や、`min_score` 付きの count など）がこれを使います。

スキップテーブルは Lucene 9 / Tantivy と同様に posting list の
ファイル内に同居させ、別ファイル化はしません。古いセグメントもそのまま
読めます ── スキップテーブルを持たない v1 形式は表なしで読み、v2 形式は
無条件のウェイトセクションをそのまま読み、v3 形式は表を照合して読みます。どのデコーダを使うかは、マジックとバージョン番号を持つ
唯一のセグメント単位ファイルである `.dict` のバージョンで決まるため、
posting のペイロード自体を推測的に読む必要はありません。

v2・v3 の posting list から読んだスキップテーブルは、デコードした
`doc_ids` から writer が作るものと完全に一致しなければなりません。
デコーダはその場で両者を照合し、一致しない表は破損したセグメントとして
拒否します。`skip_to` はもう表を読まないので、誤った表のせいで一致する
文書を飛ばすことはありません。それでも照合を続けるのは、doc id と
食い違う表は posting list が壊れている印だからです。v4 の posting list
には照合する表がありません。その doc id は、昇順であることと、128 件の
ブロックごとに辞書が持つブロックの末尾の doc id で終わることを検査され、
`.post` ファイル全体のチェックサムは merge が読むときに検証されます。
`skip_to` が頼るのは doc id が厳密に昇順であることです。

### Term Dictionary の 2 層構造

ディクショナリは `.dict` のバイト列と小さな block index だけを持ち、
タームと `TermInfo` はメモリに持ちません（Issue #550）。

バイト列の置き場所はストレージによります。`FileStorage` が `.dict` を
マップするとき（既定）は、loose でも compound コンテナの一部でも、
ディクショナリはバイト列をその場で読み、ヒープに持つのは block index
だけです。mmap なしで読むファイルと、`MemoryStorage` のメモリ上の
ファイルは、1 度だけヒープへコピーします。その場で読むディクショナリは
セグメントの lease を持つので、マージが置き換えたセグメントのファイルは、
そのディクショナリが手放されるまで残ります
（[commit 後の読み込み](#commit-後の読み込み)を参照）。

ディクショナリは次の 2 層からなります。

- **ディスク層** — `.dict` ファイルは Lucene `BlockTreeTermsWriter`
  風のブロックツリーレイアウト（マジック `LTDD`。バージョンは隣の `.post` の
  posting の形式を表し、新しいセグメントでは 4）。
  100k ユニーク 5-10 バイトタームのコーパスで `.dict` は ~12.5
  バイト/ターム と、旧 parallel-array 形式比 **約 70% 削減**
- **block index** — build / load 時に構築。128 ターム単位のブロック
  ごとに、最後のタームの先頭 16 バイト、ブロックの開始位置、
  最初のタームの ordinal を持つ（1 ブロック 24 バイト）。`get` は
  それを二分探索してタームを含みうるブロックを特定し、そのブロックの
  front-coded タームを走査して、タームの `TermInfo` をブロックから
  復号する

`iter` / `find_prefix` / `find_range`、多語の展開（prefix・
wildcard・fuzzy・regexp）、merge、`_id` のフィルター、ターム列挙は、
カーソルでタームを順にたどります。カーソルは
`get` と同じ block index で目的のブロックを見つけ、BlockSection の
front-coded タームをその場で 1 つのバッファーに復元し、`TermInfo` は
求められたタームの分だけ復号します。ブロックは BlockSection から
コピーせずに読みます。fuzzy の走査は、オートマトンが拒む接頭辞の
タームを、組み直さずに前置き圧縮の長さだけで越えます（Issue #1946）。

load 時には、タームを持たない 1 回の走査でバイト列を検査します。
検査するのは、すべてのブロック、すべてのキー（正しい UTF-8 で、
厳密に昇順）、引き当てと同じ復号でのすべての entry、ターム数、
FST が各ブロックの最後のタームをそのブロックの開始位置に対応
づけていることです。そのため、引き当てとカーソルは壊れたバイト列に
出会いません。

BlockSection bytes は引き当てとカーソルのために保持しています。
load 時にブロックと照合する FST とあわせて、
[`BlockTermDictionary::write_to_storage`] が再エンコードせずに書き
直す対象でもあります。

```text
[Header                ]  マジック "LTDD" + バージョン
[FstSection            ]  各ブロック末尾タームを key、ブロックの開始
                          バイトオフセットを value とする fst::Map<u64>
[BlockSection          ]  128 ターム単位のブロックを連結。各ブロックは
                          front-coded タームバイト列、bit-packed の
                          固定長 TermInfo ブロック、可変長の per-term
                          Block-Max-WAND メタデータ配列を含む
[Footer                ]  全タームカウント + ブロックカウント
[Checksum footer       ]  上記すべての CRC-32 + マジック "LCRC"
```

- 検索: FST を 1 回辿って (`O(|term|)`) target を含むブロックを特定
  し、そのブロック内（≤ 128 件）を front-coded で線形スキャン
- イテレーション: FST を経由せず BlockSection を順次走査。各ブロック
  の front-coding バッファを再利用するため、per-step コストは
  front-coding decode（≈ 5–10 ns）のみ
- プレフィックススキャン: FST で先頭ブロックを特定し、prefix が一致
  しなくなるまで順次ブロックを走査

flat per-term FST と比較して block-head FST は 1〜2 桁小さく、
front-coded タームバイト列と bit-packed `TermInfo` の組み合わせで
production 規模ではディスクサイズが 50〜80 % 削減されます。

## 数値フィールドと日付フィールド

整数、浮動小数点数、日時フィールドは、**[BKD ツリー](../bkd_tree.md)** を使用してインデキシングされます。BKD ツリーは範囲クエリに最適化された空間分割データ構造です。

```mermaid
graph TB
    Root["BKD Root"]
    Root --> L["values < 50"]
    Root --> R["values >= 50"]
    L --> LL["values < 25"]
    L --> LR["25 <= values < 50"]
    R --> RL["50 <= values < 75"]
    R --> RR["values >= 75"]
```

BKD ツリーにより、`price:[10 TO 100]` や `date:[2024-01-01 TO 2024-12-31]` のような範囲クエリを効率的に評価できます。

## 地理フィールド（Geo Fields）

地理フィールドには 2 種類あり、いずれも同じ多次元
[BKD-Tree](../bkd_tree.md) プリミティブにバックアップされています：

| フィールド型 | 次元数 | 座標 | サポートされるクエリ |
| :--- | :---: | :--- | :--- |
| `Geo` | 2 | WGS84 緯度・経度（度） | 半径検索、バウンディングボックス |
| `Geo3d` | 3 | ECEF 直交座標 `(x, y, z)`（メートル） | 3D 距離検索（球）、3D バウンディングボックス、k-NN |

`Geo3d` は高度が一級の次元になる用途（ドローン・衛星・屋内 3D 測位など、
2D の `Geo` フィールドでは情報が失われたり極で歪んだりするケース）で
適しています。座標系・WGS84 変換ヘルパー・DSL 構文については
[3D 地理検索 (ECEF)](../geo3d.md) を参照してください。

## セグメント（Segments）

Lexical インデックスは**セグメント**に分割されて構成されます。各セグメントはイミュータブルで自己完結型のミニインデックスです。

```mermaid
graph TB
    LI["Lexical Index"]
    LI --> S1["Segment 0"]
    LI --> S2["Segment 1"]
    LI --> S3["Segment 2"]

    S1 --- F1[".dict (terms)"]
    S1 --- F2[".post (postings)"]
    S1 --- F3[".bkd (numerics)"]
    S1 --- F4[".docs (doc store)"]
    S1 --- F5[".dv (doc values)"]
    S1 --- F6[".meta (metadata)"]
    S1 --- F7[".norms (field-length norms)"]
    S1 --- F8[".ids (doc ids)"]
    S1 --- F9[".hlo (highlight tokens)"]
    S1 --- F10[".rdg (reading counts)"]
```

| ファイル拡張子 | 内容 |
| :--- | :--- |
| `.dict` | Term Dictionary。`LTDD` ブロックツリーレイアウト（FST + 128 ターム単位の front-coded ブロック + bit-packed `TermInfo`）。セグメントを初めて読むときにメモリに読み込んで検査し、block index を作り、セグメントがある間は保持する（「commit 後の読み込み」を参照） |
| `.post` | Posting Lists（ドキュメント ID、ターム頻度、位置情報）。このファイルを失ったセグメントは、索引の analyzer で stored document をスキャンして term クエリに答え（ヒットのスコアは 0）、警告ログを出す |
| `.bkd` | 数値・日付・`Geo`（2D）・`Geo3d`（3D ECEF）フィールドの [BKD ツリー](../bkd_tree.md) データ |
| `.docs` | 格納されたフィールド値（元のドキュメント内容）。チャンク単位（未圧縮で約16KiBまたは128ドキュメントのいずれか早い方）でLZ4圧縮され、圧縮による効果がないチャンクは無圧縮のままフォールバックする（`SDOC` v1、Issue #548） |
| `.dv` | ソートおよびフィルタリング用の Doc Values（フィールドごとに 1 列）。ファイルの末尾に CRC-32 の footer を持ち、マージとフィールドの再構築は、セグメントを読むときにそれを確かめる（Issue #1978）。マージとフィールドの再構築は DocValues を格納されたフィールド値から作り直すので、この確認が無ければ壊れた `.dv` に気づかない。確認があるので、壊れた `.dv` はそれらを失敗させる。検索は列を確かめずに読む。footer より前の形式（版 1）で `.dv` が書かれたセグメントに対して、マージや DocValues を読む検索（フィールドでの並べ替えなど）を行うと、インデックスの再構築を求めるエラーになる |
| `.meta` | セグメントメタデータ（ドキュメント数、ターム数など） |
| `.norms` | 1バイトに量子化されたフィールド長の正規化値（BM25 スコアリング用、ドキュメント×フィールドごとに1バイト）。長さはトークン数ではなく position の数 —— 別のトークンにスタックされた同義語はその position を共有し、重ねて数えられない。各フィールドの、セグメントの中の異なる語の数と語の出現の総数（スタックされたトークンも数える。後で削除した文書はマージまで数えに残る）も持ち、フレーズの提案の言語モデルが読む（Issue #2004）。それより前に書いた `.norms`（版 1）は、そのセグメントに対して、フィールド長で採点する検索、マージ、フィールドの再構築を行うと、インデックスの再構築を求めるエラーになる。インデックスを開く、ID で文書を取る、フィールド長を読まない検索はそのまま動く。v0.13.2 以前が書いたセグメントは、フィールド長を代わりに `.lens`/`.fstats` に持つ。そうしたセグメントに対して、フィールド長で採点するクエリ（term や phrase のクエリなど）やマージを行うと、インデックスの再構築を求めるエラーになる |
| `.ids` | セグメントが実際に持つドキュメント ID の集合（Roaring bitmap）。削除はグローバルなドキュメント ID で行われるが、セグメントの ID 範囲には、そのセグメントが持たない ID が含まれうる（隣り合わないセグメントのマージのあとなど）。そのため削除は、セグメントに印を付ける前にこの集合を確かめる。reader も同じくこの集合を使い、セグメントの生きているドキュメント数（BM25 のドキュメント数）を「持っているドキュメント − その削除数」で求め、削除はそのドキュメントを持つセグメントでだけドキュメントを隠す。この形式より前に書かれたセグメントは `.norms` から答える。存在するのにストレージが今は開けない・読めない集合は、次にそれを要る呼び出しが読み直す。失敗に当たった呼び出しは、セグメントが持つ ID を不明として扱い、そのときに数えた削除数は、次に数えるまで数えないままにする（Issue #1909） |
| `.hlo` | [`highlight_offsets`](../schema_and_fields.md#ハイライトのためのトークンの保存) を有効にしたテキストフィールドを持つセグメントにだけある（Issue #596）。ドキュメント・フィールドごとに、アナライザが出したトークン（語、位置の増分と長さ、保存された本文の中の byte の offset）を固定幅の offset 表の後ろに持ち、ハイライトは本文を解析し直さずに 1 ドキュメント分のトークンを読む。マージは元のセグメントの記録をそのまま写し、スキーマでオプションを無効にしたフィールドの記録は捨てる。古い版はこの part を読まずに無視し、自分のマージで捨てる。そのときハイライトは本文を解析し直す |
| `.rdg` | [`readings`](../schema_and_fields.md#読みの回数) を有効にしたテキストフィールドを持つセグメントにだけある（Issue #2019）。フィールドごとに、語のトークンをアナライザが読みごとに何回読んだかを、読みの順に並べて持ち、CRC-32 の footer で終わる。マージは元のセグメントの回数を、削除したドキュメントの分も含めて足し合わせ、スキーマでオプションを無効にしたフィールドの回数は捨てる |

セグメントの格納されたフィールド値・Term Dictionary・フィールド長・DocValues（`.docs`・`.dict`・`.norms`・`.dv`）が存在するのに開けないとき（プロセスがファイルハンドルを使い切ったときなど）、セグメントの reader は、それらを持たないセグメントとしては読まず、エラーを返す（Issue #1905）。そのため、マージ、フィールドの再構築、フィールドの変更の dry run、ドキュメントの格納されたフィールド値の取得は失敗し、次の読み取りはその part を開き直す。セグメントが持たない part は、これまでどおりに読む。たとえば `.docs` が無ければ、`.docs` より前に書かれたセグメントが持つ JSON の写しから格納されたフィールド値を読み、どちらも無ければ、格納されたドキュメントを持たないものとして読む。検索も、このエラーをドキュメントや値が無いものとしては読まず、エラーを返す（Issue #1906）。検索が読み込むドキュメント、フィールドでの並べ替えや数値の範囲が読む格納されたフィールド値、フィールドの DocValues、フィールド長がこれにあたる。読めない DocValues を、DocValues の無いフィールドとして読んで、値を格納されたフィールド値から取ることもしない。

### セグメントのライフサイクル

1. **作成（Create）**: writer のバッファが `max_buffered_docs`（デフォルト 10,000 件）か `max_buffer_memory`（デフォルト 64 MiB）に達するたびに新しいセグメントがフラッシュされ、`commit()` が残りをもう 1 つフラッシュする。`commit()` はそれらを一度に公開するので、1 回のコミットで複数のセグメントが増えることがある。両方の閾値はインデックス設定で指定する（`LexicalIndexConfig::builder().max_buffered_docs(..)` / `.max_buffer_memory(..)`）
2. **検索（Search）**: すべてのセグメントが並列に検索され、結果がマージされる
3. **マージ（Merge）**: 各 `commit()` 後に自動マージが走り、セグメント数が `max_segments` を超えると、サイズの近い（8 倍以内の）セグメントを最大 `merge_factor` 本ずつ 1 つにまとめて、数を有界に保つ。`merge_factor` 本そろう組のうち最も小さい組を先にまとめ、そろう組がなければ、2 本以上の組のうち最も小さい組をまとめる。手動 `optimize()` は全セグメントを 1 つに強制マージする。サイズの近いセグメント同士だけをマージするので、大きなセグメントが小さなセグメントを吸収するたびに書き直されることはなく、インデックスが大きくなっても各バイトを書き直す回数は対数的にしか増えない。1 回のコミットの自動マージは、いったんマージすると、セグメント数が `max_segments` 以下に戻った後も、`merge_factor - 1` 本を減らすか、サイズの近い組がなくなるまでマージを続ける。そのため、1 本ずつセグメントを出すコミットが続くとき、マージはコミットごとではなく、およそ `merge_factor - 1` 回のコミットに 1 回になる（Issue #1836）。そのため、小さなセグメントがサイズの近い相手を待つあいだ、セグメント数は `max_segments` を超えたまま残ることがある。1 回のコミットが出すセグメントが `merge_factor` 本未満であれば、セグメント数は `max(max_segments, 1 + log_8(インデックスのサイズ / 最小のセグメント))` 以下に収まる。削除済みの文書を多く含む大きなセグメントは、サイズの近いセグメントとマージされるか `optimize()` を呼ぶまで書き直されず、削除分の領域も回収されない。`max_merged_segment_bytes`（デフォルトは上限なし）は、1 回のマージが対象とするセグメント群の推定合計サイズに上限を設ける。上限以上のセグメントはマージされずに残り、残ったセグメント同士が上限内に収まらなくなると、セグメント数は `max_segments` を超えたまま安定しうる。自動マージが失敗しても、コミットは失敗しない。マージが始まる前にコミットのセグメントは永続化されているため、`commit()` は失敗を警告としてログに出して成功を返し、コミットするものがある次のコミットがマージを再試行する（コミットするものが無いコミットは何もしない。Issue #1509）
4. **削除（Delete）**: ドキュメントが削除された場合、物理的に削除されるのではなく、削除ビットマップに ID が追加される（[Deletions & Compaction](../../laurus/deletions.md) を参照）

### ドキュメント ID の照合

`put_document` は、置き換える古い版を探すため、まず同じ `_id` を照合する。commit 済みのセグメントは、commit 済みのすべての `_id` のキーを入れた Bloom フィルタで照合する。このフィルタはインデックスがメモリ上に持ち、reader 間で共有する。

- フィルタにない `_id` はどのセグメントにもないので、新しい ID の put のコストはセグメント数によらない
- フィルタが「あるかもしれない」と答えた場合（既存の `_id` か、新しい ID のうち最大で約 1%）は、その `_id` を持ちうるセグメントの term dictionary を引いて正確な版を探す。各セグメントも自分の `_id` のキーを入れた Bloom フィルタを持つ。これはそのセグメントに最初の照合が届いたときに作られ、フィルタにない `_id` のセグメントは term dictionary を引かずに飛ばす（Issue #550）
- インデックスのフィルタはインデックスを開いた後の最初の照合で作られ、commit 後の照合では新しいセグメントのキーだけを足す。埋まってきたら現在のセグメントから作り直し、そのときマージで消えた ID も落とす
- インデックスのフィルタのメモリは、作り直した直後で commit 済みの文書あたり 2 バイト、次に作り直す直前で約 1.3 バイト。セグメントのフィルタは文書あたりさらに 2 バイトで、`_id` を持つセグメントごとに最低 2 KiB

### commit 後の読み込み

commit した文書は、次の検索か put が作る新しい reader から見えるようになる。この reader を作るときに、commit が触れていないセグメントを読み直すことはない。インデックスは最後に作った reader のセグメントごとの reader を持っておき、次の reader がそれを引き継ぐ。

- メタデータも削除も変わっていないセグメントは、同じ reader を使い続ける。term dictionary、norms、doc values、stored documents、BKD ツリー、[posting キャッシュ](../search/lexical_search.md#posting-キャッシュposting-cache)など、その reader が読み込んだものもそのまま使う
- 削除だけが増えたセグメントには、新しい reader を作る。新しい reader はセグメントの `.delmap` だけを読み、ほかは古い reader と共有する
- commit が flush したセグメントやマージが書いたセグメントなど、新しいセグメントは開き直す。各部分は初めて使うときに読み込む

そのため commit 後の最初の検索や `_id` の照合は、ほかのセグメントが文書をいくつ持っていても、commit が変えた分だけを読む。commit の前に作った reader は、作ったときのセグメントの reader を持ち続けるので、自分のスナップショットを見続ける。マージとフィールドの再構築は、置き換えたセグメントの reader を publish の直後に手放す。インデックスを閉じると、すべて手放す。セグメントの reader は、各部分を初めて使うときにセグメントのファイルから読み込む。そのため、マージやフィールドの再構築が置き換えたセグメントのファイルは、そのセグメントを読める最後の reader（マージの前に検索が作った searcher など）と、そうした reader から取り出し、セグメントの `.dict` をその場で読む最後の Term Dictionary が手放されるまで残る（[#550](https://github.com/mosuka/laurus/issues/550)）。その reader を手放しても何も削除しないので、検索は削除のコストを払わない。ファイルは、インデックスの writer のロックを持つ次の呼び出し（commit、`optimize()`、フィールドの変更など）が削除する（[#1848](https://github.com/mosuka/laurus/issues/1848)）。commit するものが無い commit は何もしない（[#1509](https://github.com/mosuka/laurus/issues/1509)）ので、書き込みが止まると、ファイルは次の書き込みまで残る。その前にプロセスが止まった場合や、削除が失敗した場合は、ファイルは次にインデックスを開くまで残る。インデックスを開くと、インデックスが一覧に載せていないセグメントのファイルは、ストレージの sync が成功した後に消される（[#1812](https://github.com/mosuka/laurus/issues/1812)）。

セグメントが読み込んだものは、commit をまたいでメモリに残る。以前は commit のたびに解放し、次の検索や更新で読み直していた。検索はどのみち全セグメントの term dictionary を読み込むので、ピークは変わらない。commit から次の読み込みまでの間に解放されなくなるだけである。

## BM25 スコアリング

Laurus は Lexical 検索結果のスコアリングに BM25 アルゴリズムを使用します。BM25 は以下の要素を考慮します。

- **ターム頻度（Term Frequency, TF）**: ドキュメント内でタームが出現する頻度（多いほど良いが、収穫逓減あり）
- **逆文書頻度（Inverse Document Frequency, IDF）**: 全ドキュメントにおけるタームの希少性（希少なほど重要）
- **フィールド長の正規化（Field Length Normalization）**: 短いフィールドは長いフィールドに対してブーストされる

計算式:

```text
score(q, d) = IDF(q) * (TF(q, d) * (k1 + 1)) / (TF(q, d) + k1 * (1 - b + b * |d| / avgdl))
```

`k1 = 1.2` と `b = 0.75` がデフォルトのチューニングパラメータです。

## SIMD 最適化

ベクトル距離計算では、利用可能な場合に SIMD（Single Instruction, Multiple Data）命令が活用され、ベクトル検索における類似度計算が大幅に高速化されます。

## コード例

```rust
use std::sync::Arc;
use laurus::{Document, Engine, Schema};
use laurus::lexical::TextOption;
use laurus::lexical::core::field::IntegerOption;
use laurus::storage::memory::MemoryStorage;

#[tokio::main]
async fn main() -> laurus::Result<()> {
    let storage = Arc::new(MemoryStorage::new(Default::default()));
    let schema = Schema::builder()
        .add_text_field("title", TextOption::default())
        .add_text_field("body", TextOption::default())
        .add_integer_field("year", IntegerOption::default())
        .build();

    let engine = Engine::builder(storage, schema).build().await?;

    // Index documents
    engine.add_document("doc-1", Document::builder()
        .add_text("title", "Rust Programming")
        .add_text("body", "Rust is a systems programming language.")
        .add_integer("year", 2024)
        .build()
    ).await?;

    // Commit to flush segments to storage
    engine.commit().await?;

    Ok(())
}
```

## 次のステップ

- ベクトルインデックスの仕組みを学ぶ: [Vector インデキシング](vector_indexing.md)
- Lexical インデックスに対してクエリを実行する: [Lexical 検索](../search/lexical_search.md)

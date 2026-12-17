# Lexical Indexing

Lexical indexing powers keyword-based search. When a document's text field is indexed, Laurus builds an **inverted index** — a data structure that maps terms to the documents containing them.

## How Lexical Indexing Works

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

### Step by Step

1. **Analyze**: The text passes through the configured analyzer (tokenizer + filters), producing a stream of normalized terms
2. **Buffer**: Each term goes straight into in-memory posting lists, organized by field; the write buffer keeps only what the flush still needs from the document — its stored values, field lengths, and numeric points
3. **Flush and commit**: When the buffer reaches `max_buffered_docs` (default 10,000) or `max_buffer_memory` (default 64 MiB) of estimated memory (the buffered documents plus the posting lists), it is flushed to a new, not yet visible segment; `commit()` flushes what remains and publishes those segments together

## The Inverted Index

An inverted index is essentially a map from terms to document lists:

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

| Component | Description |
| :--- | :--- |
| **Term Dictionary** | Sorted dictionary of unique terms in the index. Disk format is a Lucene `BlockTreeTermsWriter`-style block-tree (FST over per-block representative terms + front-coded term bytes inside each 128-term block + bit-packed `TermInfo`). The dictionary reads these bytes in place from a mapped `.dict`, or from a heap copy otherwise, and keeps in memory only a block index (the first 16 bytes of each block's last term, 24 bytes per block), and no term: `get` finds a term's block through the index, scans it and decodes the term's `TermInfo`, and a cursor walks the terms in order. Supports exact lookup, ordered iteration, and prefix scans. |
| **Posting Lists** | For each term, a list of document IDs and metadata (term frequency, positions) |
| **Doc Values** | Column-oriented storage for sort/filter operations on numeric and date fields |

### Posting List Contents

Each entry in a posting list contains:

| Field | Description |
| :--- | :--- |
| Document ID | Internal `u64` identifier (per-segment value must fit in `u32`) |
| Term Frequency | How many times the term appears in this document |
| Positions (optional) | Where in the document the term appears (needed for phrase queries). The elements of a multi-valued text field share one ascending sequence, separated by the field's `position_increment_gap` |
| Weight | Score weight for this posting. Defaults to `1.0`, which is what every posting written by Laurus carries; a list in which every weight is `1.0` omits the weights section from disk entirely (v3 and v4) |

### On-Disk Posting Layout

Posting lists are stored in a **structure-of-arrays** layout with each field
written as its own contiguous section. Document IDs and term frequencies are
encoded in fixed-size **128-int blocks** using bit-packing (Frame-of-Reference
plus sorted-delta for doc IDs), with any partial trailing block falling back
to varint. This matches the on-disk format used by Tantivy and Lucene 9 and
yields fast SIMD-accelerated decoding through the
[`bitpacking`](https://crates.io/crates/bitpacking) crate.

```text
[term, total_frequency, doc_frequency, posting_count N, any_positions, any_weights]
[Skip levels              — v2 and v3 only: num_levels + per-level (len + u32 doc_ids)]
[Section 1: doc_ids       — N/128 bit-packed blocks + varint tail]
[Section 2: frequencies   — N/128 bit-packed blocks + varint tail]
[Section 3: weights       — N raw f32 values (only when any_weights == 1)]
[Section 4: positions     — per-posting flag + varint deltas (only if any)]
```

Two header flags gate the two optional sections. `any_positions` has always
gated Section 4; `any_weights` was added in **v3** and gates Section 3 the
same way. Because every posting Laurus writes carries the default weight of
`1.0`, Section 3 is absent from every segment the writer produces, and a
posting list is `4N - 1` bytes smaller than its v2 equivalent — four bytes
recovered per posting, less the one flag byte per list. At a billion
postings that is roughly 4 GB that no longer has to be written, read, or
cached.

The saving does not make the format lossy: a single weight other than `1.0`
sets the flag, restores Section 3, and every value round-trips exactly.

Per-segment doc IDs must fit in `u32`. Encoding a value beyond `u32::MAX`
fails fast with a clear error to prevent silent corruption of the
bit-packed segment.

The decoder exposes a SoA-native fast path (`PostingList::decode_soa`) that
produces parallel `Vec<u32>` slices for `doc_id` and `frequency` directly
from disk without the intermediate `Vec<Posting>` reassembly. The query
iterator stores those slices, so `next()` advances a single `u32` cursor
over a dense slice instead of striding across a 40-byte `Posting` struct.

### Multi-Level Skip Table

A posting list of `N ≥ 8` postings in the v2 and v3 formats carries a
Lucene-90-style multi-level skip table immediately after the header
(introduced in the v2 format for `skip_to` performance on seek-heavy
workloads). Since Issue #1854, `skip_to` no longer reads it (see
below), and since Issue #1929 the writer no longer writes it: v4, the
format new segments are written in, is v3 without the table. On
1,000,000 MS MARCO passages the table was 6.3% of the postings' bytes
in 10,000-document segments and 9.3% in one segment, and 4.9% of
the instructions to encode them and 2.7% to decode them. The decoder
reads the table of a v2 or v3 list only to check it against the doc ids
(see below), then drops it: a decoded posting list keeps no table in
memory, and the posting cache holds none (Issue #1858).
Each level stores the "last doc id" of a fixed-stride window over
`doc_ids`; level 0 has one entry per `SKIP_INTERVAL = 8` postings,
level 1 covers `8²` postings, and so on until the top level
collapses to a single entry.

`PostingIterator::skip_to(target)` searches the decoded `doc_ids` from
the iterator's current position (Issue #1854). It stays put when the
current doc id already reaches the target. Otherwise it gallops: it
probes the postings 1, 2, 4, … ahead until one reaches the target, then
binary-searches the last interval. A target `d` postings ahead costs
about `2 · log2(d)` comparisons, and a far one never more than
`O(log N)`. A conjunction's targets are mostly a few postings ahead, so
it no longer pays for a descent of the table from its top level on every
call, the way the walk of #503 did. Lucene's postings `advance` also
searches the current block from its position, and reaches for skip data
only past it.

A reader over several segments reads a term's postings through one
iterator over each segment's iterator, in doc id order. Its `skip_to`
first moves one posting, as `next()` does. If the target is still ahead,
it moves only the segments' iterators behind the target, each with the
`skip_to` above, and leaves the others where they are (Issue #1859). A
target one posting ahead so costs one step, and a far one a gallop for
each segment behind it; it used to walk the merged postings one at a time.
The searches that run
over the whole index rather than segment by segment reach it, such as
the engine's filter and a count with `min_score`.

The table is co-located with the posting list rather than stored in a
separate file, matching Lucene 9 / Tantivy. Older segments remain
readable: v1 segments, which carry no skip table, are read without one,
v2 segments are read with their unconditional weights section intact,
and v3 segments with their table checked. Which decoder applies is
determined by the sibling `.dict` file's version — the only
segment-level file carrying a magic and a version number — so the
posting payload itself never has to be probed.

A table read from a v2 or v3 list must be exactly the one the writer
built from the decoded `doc_ids`. The decoder compares the two in place
and rejects any other table as a corrupt segment. `skip_to` no longer
reads the table, so a wrong one could not make it skip a matching
document; the check stays because a table that disagrees with its doc
ids shows the posting list is damaged. A v4 list has no table to check:
its doc ids are checked to ascend and to end each 128-posting block at
the block's last doc id in the dictionary, and the whole `.post` file's
checksum is verified when a merge reads it. What `skip_to` relies on is
that the doc ids strictly ascend.

### Term Dictionary Storage Layers

The dictionary keeps the bytes of its `.dict` and a small block
index, and no term or `TermInfo` in memory (Issue #550).

Where the bytes live depends on the storage. When `FileStorage` maps
the `.dict` (the default), loose or as a part of a compound container,
the dictionary reads the bytes in place, and the heap it holds is the
block index alone. A file read without mmap, and an in-memory file of
`MemoryStorage`, are copied into the heap once. A dictionary that reads
its file in place holds the segment's lease, so the files of a segment
that a merge replaced stay until the dictionary is dropped (see
[Reading After a Commit](#reading-after-a-commit)).

The dictionary is made of two layers:

- **Disk layer** — the `.dict` file uses a Lucene
  `BlockTreeTermsWriter`-style block-tree layout (magic `LTDD`, and a
  version that names the posting format of the sibling `.post`: 4 for
  new segments). This produces a compact file: at 100k unique 5-10 byte
  terms a `.dict` is ~12.5 bytes / term, roughly **70 % smaller** than
  the prior parallel-array on-disk format.
- **Block index** — built when the dictionary is built or loaded.
  For each 128-term block it keeps the first 16 bytes of the block's
  last term, where the block starts and its first term's ordinal: 24
  bytes per block. `get` binary-searches it for the block that may
  hold the term, scans that block's front-coded terms, and decodes
  the term's `TermInfo` from the block.

`iter` / `find_prefix` / `find_range`, multi-term expansion (prefix,
wildcard, fuzzy and regexp), merge, the `_id` filters and the term
enumerator walk the terms with a cursor. It
finds its block through the same block index as `get`, rebuilds the
BlockSection's front-coded terms in place into one buffer, and decodes
a `TermInfo` only for the terms it is asked about. Blocks are read from
the BlockSection without being copied. A fuzzy walk passes over the
terms under a prefix its automaton rejects by their front-coded lengths,
without rebuilding them (Issue #1946).

Loading checks the bytes once, in a pass that keeps no term: every
block, every key (valid UTF-8, strictly ascending), every entry as a
lookup decodes it, the term count, and that the FST maps each block's
last term to the block's start. Lookups and walks then never meet
malformed bytes.

The BlockSection bytes are kept for the lookups and the cursors.
With the FST, which is checked against the blocks when the dictionary
is loaded, they are also what [`BlockTermDictionary::write_to_storage`]
writes again without re-encoding from scratch.

```text
[Header                ]  magic "LTDD" + version
[FstSection            ]  fst::Map<u64> keyed by each block's last term,
                          valued by that block's start byte offset
[BlockSection          ]  concatenated 128-term blocks, each containing
                          front-coded term bytes, a bit-packed
                          fixed-size TermInfo block, and a
                          variable-length per-term Block-Max-WAND
                          metadata array
[Footer                ]  total term count + block count
[Checksum footer       ]  CRC-32 of all of the above + magic "LCRC"
```

Lookup walks the FST once (`O(|term|)`) to identify the block whose
last term is `≥ target`, then performs a linear front-coded scan
inside the block (≤ 128 entries). Iteration walks the BlockSection
sequentially without consulting the FST, decoding each block's
front-coded prefix once and reusing the buffer across terms. Prefix
scans combine the two: FST seek to the first matching block, then
sequential block walk until the prefix no longer matches.

Compared to a flat per-term FST the block-head FST is one to two
orders of magnitude smaller, and the front-coded block bytes plus
bit-packed `TermInfo` typically cut the on-disk size by 50-80 % at
production scale.

## Numeric and Date Fields

Integer, float, and datetime fields are indexed using a **[BKD tree](../bkd_tree.md)** — a space-partitioning data structure optimized for range queries:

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

BKD trees allow efficient evaluation of range queries like `price:[10 TO 100]` or `date:[2024-01-01 TO 2024-12-31]`.

## Geo Fields

Geographic fields come in two flavours, both backed by the same multi-dimensional
[BKD-Tree](../bkd_tree.md) primitive:

| Field type | Dimensions | Coordinates | Supported queries |
| :--- | :---: | :--- | :--- |
| `Geo` | 2 | WGS84 latitude / longitude (degrees) | radius, bounding box |
| `Geo3d` | 3 | ECEF Cartesian `(x, y, z)` in metres | 3D distance (sphere), 3D bounding box, k-nearest neighbours |

`Geo3d` is the right choice when altitude is a first-class dimension —
drones, satellites, indoor 3D positioning, or anything else that a 2D
`Geo` field would lose or distort near the poles. See
[3D Geographic Search (ECEF)](../geo3d.md) for the coordinate system,
WGS84 conversion helpers, and DSL syntax.

## Segments

The lexical index is organized into **segments**. Each segment is an immutable, self-contained mini-index:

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

| File Extension | Contents |
| :--- | :--- |
| `.dict` | Term dictionary in the `LTDD` block-tree layout (FST over per-block representative terms + 128-term blocks of front-coded term bytes + bit-packed `TermInfo`). Read into memory, checked and given a block index the first time the segment is read, and kept for the segment's life (see [Reading After a Commit](#reading-after-a-commit)). |
| `.post` | Posting lists (document IDs, term frequencies, positions). A segment missing this file answers term queries by scanning its stored documents with the index analyzer (such hits score 0) and logs a warning |
| `.bkd` | [BKD tree](../bkd_tree.md) data for numeric, date, `Geo` (2D), and `Geo3d` (3D ECEF) fields |
| `.docs` | Stored field values (the original document content), chunked (~16 KiB uncompressed, or 128 documents, whichever comes first) and LZ4-compressed per chunk, with a per-chunk raw fallback when compression doesn't help (`SDOC` v1, Issue #548) |
| `.dv` | Doc values for sorting and filtering, one column per field. The file ends in a CRC-32 footer, which a merge or a field rebuild verifies when it reads the segment (Issue #1978). They build DocValues again from the stored fields and would not notice a corrupted `.dv` otherwise; with the check, it fails them. A search reads a column without checking it. A merge, or a search that reads DocValues (a sort by a field, for example), over a segment whose `.dv` was written before the footer (format version 1) fails with an error asking you to rebuild the index |
| `.meta` | Segment metadata (doc count, term count, etc.) |
| `.norms` | 1-byte-quantised field-length norms (for BM25 scoring), one byte per (document, field). The length is a count of positions, not tokens — a synonym stacked on another token shares its position and is not counted again. It also records each field's distinct terms and total term occurrences in the segment (stacked tokens counted; a document deleted later counts until a merge), for the phrase suggester's language model (Issue #2004). A `.norms` written before that (version 1) is refused with an error asking you to rebuild the index, by a search that scores by field length, a merge or a field rebuild over such a segment; opening the index, getting a document by its ID, and a search that reads no field length still work. Segments written by v0.13.2 or earlier keep their field lengths in `.lens`/`.fstats` instead; a query that scores by field length (a term or phrase query, for example) or a merge over such a segment fails with an error asking you to rebuild the index |
| `.ids` | The exact set of document IDs the segment holds (a Roaring bitmap). Deletions address global document IDs, and a segment's ID range can contain IDs it does not hold (after a merge of non-adjacent segments, for example), so a deletion checks this set before marking the segment. Readers use it the same way: a segment's live-document count (BM25's document count) is the documents it holds minus their deletions, and a deletion only hides a document in the segment that holds it. Segments written before it existed answer from `.norms`. A set that exists but the storage cannot open or read now is read again by the next call that needs it. The call that meets the failure takes the ids the segment holds as unknown, and a deletion count taken then is left uncounted until the next count (Issue #1909) |
| `.hlo` | Only in a segment with a text field that sets [`highlight_offsets`](../schema_and_fields.md#stored-tokens-for-highlighting) (Issue #596): per document and field, the tokens the analyzer produced (term, position increment and length, byte offsets in the stored text), behind a fixed-width offset table, so highlighting reads one document's tokens instead of analyzing its text again. A merge copies the records of its source segments as they are, and drops those of a field whose schema turned the option off. An older version ignores the part and drops it in its own merges, and highlighting then analyzes the text again |
| `.rdg` | Only in a segment with a text field that sets [`readings`](../schema_and_fields.md#reading-counts) (Issue #2019): per field, how many of each term's tokens the analyzer read each way, ordered by reading, with a CRC-32 footer. A merge adds up the counts of its source segments, those of deleted documents included, and drops those of a field whose schema turned the option off |

When a segment's stored fields, term dictionary, field lengths or DocValues (`.docs`, `.dict`, `.norms`, `.dv`) exist but cannot be opened, as when the process runs out of file handles, the segment reader returns the error instead of reading the segment as one without them (Issue #1905). A merge, a field rebuild, the dry run of a field change and a lookup of a document's stored fields then fail, and the next read opens the part again. A part that the segment does not have reads as before: without `.docs`, for example, the stored fields are read from the JSON copy kept by segments written before `.docs` existed, and a segment with neither holds no stored document. A search returns such an error too, rather than reading it as no document or no value: the stored documents it loads, those a field sort or a numeric range reads, a field's DocValues and a field's lengths (Issue #1906). DocValues that cannot be read are not read as a field without DocValues either, which would take the value from the stored document instead.

### Segment Lifecycle

1. **Create**: A new segment is flushed each time the writer's buffer reaches `max_buffered_docs` (default 10,000) or `max_buffer_memory` (default 64 MiB), and once more by `commit()` for what remains; `commit()` publishes them all at once, so one commit can add several segments. Both thresholds are set on the index config (`LexicalIndexConfig::builder().max_buffered_docs(..)` / `.max_buffer_memory(..)`)
2. **Search**: All segments are searched in parallel and results are merged
3. **Merge**: After each `commit()`, once the count exceeds `max_segments`, an auto-merge merges runs of up to `merge_factor` segments of similar size (at most 8 times apart), the smallest run of `merge_factor` segments first, else the smallest run of two or more, keeping the segment count bounded; a manual `optimize()` force-merges everything into one segment. Merging only similar sizes keeps a large segment from being rewritten every time it absorbs a small one, so each byte is rewritten a logarithmic number of times as the index grows. Once a commit's auto-merge has merged, it keeps merging until it has removed `merge_factor - 1` segments or no run of similar size is left, even after the count is back at `max_segments`, so commits that publish one segment each merge about once every `merge_factor - 1` commits rather than on every commit (Issue #1836). The count can therefore stay above `max_segments` while small segments wait for partners of similar size: as long as each commit publishes fewer than `merge_factor` segments, it stays within `max(max_segments, 1 + log_8(index size / smallest segment))`. A large segment with many deleted documents is rewritten, and its deleted documents reclaimed, only when it merges with segments of similar size or on `optimize()`. `max_merged_segment_bytes` (default: unbounded) caps the combined estimated size of the segments a single merge will take, so a segment at or over the cap is left unmerged and the count can stabilize above `max_segments` once the survivors no longer fit together. A failed auto-merge does not fail the commit: the commit's segment is durable before the merge starts, so `commit()` logs the failure as a warning and returns successfully, and the next commit that has something to commit retries the merge (a commit with nothing to commit does nothing, Issue #1509)
4. **Delete**: When a document is deleted, its ID is added to a deletion bitmap rather than physically removed (see [Deletions & Compaction](../../laurus/deletions.md))

### Resolving Document IDs

Every `put_document` first looks up the earlier versions of its `_id` so it can replace them. The committed segments are checked through a Bloom filter over every committed `_id` key, which the index keeps in memory and shares among its readers:

- An `_id` the filter has never seen is in no segment, so a put of a new ID costs the same however many segments the index holds.
- A "maybe" (an `_id` that exists, or about 1% of new IDs at most) is looked up in the term dictionaries of the segments that may hold it. Each segment also keeps a Bloom filter over its own `_id` keys, built on the first lookup that reaches it, and a segment whose filter has never seen the `_id` is skipped without looking the `_id` up in its dictionary (Issue #550).
- The index's filter is built on the first lookup after the index is opened, and each lookup after a commit adds only the new segments' keys. When it fills up, it is rebuilt from the current segments, which also drops the IDs that merges removed.
- The index's filter takes 2 bytes per committed document right after a rebuild, down to about 1.3 bytes just before the next one. The segments' filters take 2 more bytes per document, and at least 2 KiB for each segment that holds an `_id`.

### Reading After a Commit

A commit's documents become visible through a new reader, built by the next search or put. Building it does not read again the segments the commit left alone. The index keeps the per-segment readers of the last reader it built, and the next reader takes them over:

- A segment whose metadata and deletions did not change keeps its reader. It keeps everything that reader has loaded: the term dictionary, norms, doc values, stored documents, BKD trees and the [posting cache](../search/lexical_search.md#posting-cache).
- A segment that only gained deletions gets a new reader. The new reader reads the segment's `.delmap` and shares everything else with the old one.
- A new segment, such as one the commit flushed or a merge wrote, is opened. Its parts load the first time they are used.

The first search or `_id` lookup after a commit therefore reads only what the commit changed, however many documents the other segments hold. A reader built before the commit keeps the segment readers it was built with, so it still sees its own snapshot. A merge or a field rebuild releases the readers of the segments it replaced as soon as it publishes, and closing the index releases them all. Since a segment reader loads its parts from the segment's files when it first uses them, the files of a segment that a merge or a field rebuild replaced stay until the last reader that can read the segment is dropped, such as a searcher a search built before the merge, and the last term dictionary taken from such a reader that reads the segment's `.dict` in place ([#550](https://github.com/mosuka/laurus/issues/550)). Dropping that reader deletes nothing, so the search does not pay for the deletion: the next call that holds the index's writer lock deletes the files, such as a commit, `optimize()` or a field change ([#1848](https://github.com/mosuka/laurus/issues/1848)). A commit with nothing to commit does nothing ([#1509](https://github.com/mosuka/laurus/issues/1509)), so once the writes stop, the files wait for the next write. If the process stops first, or the deletion fails, the files stay until the index is next opened, which removes the files of segments the index no longer lists once a sync of the storage succeeds ([#1812](https://github.com/mosuka/laurus/issues/1812)).

What the segments have loaded stays in memory from one commit to the next. Before, it was freed at each commit and loaded again by the next search or update. A search loads every segment's term dictionary anyway, so the peak does not change. The memory is no longer released between a commit and the next read.

## BM25 Scoring

Laurus uses the BM25 algorithm to score lexical search results. BM25 considers:

- **Term Frequency (TF)**: how often the term appears in the document (more = better, with diminishing returns)
- **Inverse Document Frequency (IDF)**: how rare the term is across all documents (rarer = more important)
- **Field Length Normalization**: shorter fields are boosted relative to longer ones

The formula:

```text
score(q, d) = IDF(q) * (TF(q, d) * (k1 + 1)) / (TF(q, d) + k1 * (1 - b + b * |d| / avgdl))
```

Where `k1 = 1.2` and `b = 0.75` are the default tuning parameters.

## SIMD Optimization

Vector distance calculations leverage SIMD (Single Instruction, Multiple Data) instructions when available, providing significant speedups for similarity computations in vector search.

## Code Example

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

## Next Steps

- Learn how vector indexes work: [Vector Indexing](vector_indexing.md)
- Run queries against the lexical index: [Lexical Search](../search/lexical_search.md)

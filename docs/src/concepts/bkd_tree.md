# BKD-Tree

Laurus stores numeric, datetime, and geographic point data in a **BKD-Tree**
(Block KD-Tree) — a disk-resident, multi-dimensional index that supports
range, bounding-box, distance, and k-nearest-neighbour queries on the same
underlying file format.

The BKD primitive is shared by every "spatial-shaped" field type:

| Field type | Dimensions | Coordinate space |
| :--- | :---: | :--- |
| `Integer` / `Float` (single- or multi-valued) | 1 | scalar |
| `DateTime` (single- or multi-valued) | 1 | Unix microseconds (UTC) |
| `Geo` (single- or multi-valued) | 2 | latitude / longitude (degrees) |
| `Geo3d` (single- or multi-valued) | 3 | ECEF Cartesian (metres) |

Adding a new spatial field type therefore boils down to picking a
dimensionality and writing a query-side
[`IntersectVisitor`](#query-the-intersectvisitor-protocol) — the writer,
reader, and on-disk layout are reused unchanged.

## File Format (Version 4)

A `.bkd` segment file is a self-contained binary blob made of three regions,
followed by a checksum footer:

```text
+----------------------------------------+
| File Header                            |   fixed-size, version-tagged
+----------------------------------------+
| Leaf Blocks                            |   bit-packed points + doc_ids
|   leaf 0                               |
|   leaf 1                               |
|   ...                                  |
+----------------------------------------+
| Index Nodes                            |   internal navigation nodes
|   node N-1                             |
|   ...                                  |
|   node 0  (root, written last)         |
+----------------------------------------+
| Footer                                 |   CRC-32 of all of the above
|                                        |   + magic "LCRC" (8 bytes)
+----------------------------------------+
```

The header records where the leaves and the index ended up, so the writer
reserves it, writes everything after it, and fills it in last. The footer's
CRC still covers the bytes in file order (Issue #1214). A file written
before the footer existed ends in a 4-byte trailer instead.

The header (`BKDFileHeader`) records `magic`, `version` (currently `4`),
`num_dims`, `bytes_per_dim`, the total point count, the number of leaf
blocks, `block_size` (the writer's configured max points per leaf, used to
bound a leaf's `count` on read — Issue #1142), the **per-axis global
min/max** for the whole tree, and offsets to the index region and the root
node.

`block_size` must be 1 to 512 (`MAX_BLOCK_SIZE`) and `num_dims` 1 to 16
(`MAX_DIMS`, as in Lucene). The writer refuses other values, and the reader
refuses a header that claims them as a corrupted segment (Issue #1937). A
leaf whose dimensions are all constant and whose doc ids are all equal takes
no packed bytes, so the file's size cannot bound its `count`: `block_size`
does, and the cap keeps a corrupt header from claiming more.

### Leaf Block Layout

Each leaf block stores the points that fall inside its subtree, bit-packed
(Issue #549) instead of raw, and — since Issue #1142 — in **doc_id-ascending
order** rather than the spatial split order the recursive build otherwise
leaves them in:

```text
count               u32               — number of points in the leaf
leaf_min            [f64; num_dims]   — leaf-level AABB minimum
leaf_max            [f64; num_dims]   — leaf-level AABB maximum
doc_id_base         u64               — the leaf's minimum doc_id
doc_id_bits         u8                — bit width of the largest consecutive doc_id gap
packed_dim[0]       byte-aligned      — bit-packed `sortable(point) - sortable(leaf_min[d])`
packed_dim[1..]     ...               — one section per dimension
packed_doc_ids      byte-aligned      — bit-packed consecutive deltas (see below)
```

Each dimension's bit width is *derived* from `leaf_min[d]`/`leaf_max[d]`
(mapped into an IEEE-754 total-order-preserving `u64`, the same order
`f64::total_cmp` computes) rather than stored — the writer and reader compute
it with the same formula, so it cannot drift between the two sides. A
dimension that is constant across the whole leaf derives a 0-bit width and
contributes no bytes at all.

`packed_doc_ids` stores **consecutive deltas**, not independent deltas from
`doc_id_base`: value `i` is `doc_id[i-1] + delta`, with `doc_id[-1] :=
doc_id_base`, so the very first packed delta is always `0` (the reader
treats a nonzero leading delta as corruption). `doc_id_bits` is therefore
`bits_needed(max consecutive gap)` rather than `bits_needed(max - min)` —
never larger (consecutive gaps always telescope-sum to exactly `max - min`),
and often much smaller when a leaf's doc_ids are locally clustered rather
than spread evenly across the leaf's full range. `doc_id_bits` is the one
width actually stored on disk, since there is no equivalent "doc_id_max"
header field to derive it from; the reader rejects a value greater than `64`
as corruption. Sorting by doc_id before packing is a **stable** sort, so
multiple points sharing a doc_id (a multi-valued numeric, datetime or geo field) keep their original
relative order — this is depended on by `GeoBoxPointsVisitor`'s "first
point seen wins" deduplication.

Measured space savings depend on how correlated the data is. Relative to the
raw (pre-#549) leaf format: roughly 2.16x/1.67x/1.50x smaller for uniformly
random 1D/2D/3D points, and around 2.66x for a monotonically increasing
field (timestamps, auto-incrementing counters) — improved from the v3
(pre-#1142) figures of 1.96x/1.59x/1.45x/2.28x for the same data, because
consecutive-delta doc_id packing captures locally-clustered doc_id
distributions that independent-delta-from-a-single-anchor packing could not.
This is a lossless, delta-based packing scheme, not quantization — every
point round-trips bit-for-bit, including `±0.0` and `±Infinity`.

The per-leaf AABB lets the reader prune the leaf without decoding any of its
points when the query region is fully outside (`Outside`) or fully inside
(`Inside`) the leaf; on `Inside`, the packed point sections are skipped with
a single seek and only `doc_ids` are decoded.

A packed section is unpacked in one pass rather than one value at a time
(Issue #1932): eight values of width `w` fill exactly `w` bytes, so each
width has a loop of its own in which every group of eight values sits at
fixed offsets and shifts, and the values land in a buffer the query reuses
for every leaf it reads.

### Internal Index Node Layout

Internal nodes carry both the split decision and the per-child AABB:

```text
split_dim           u32                       — axis to split on
split_value         f64                       — split threshold on that axis
left_min            [f64; num_dims]           — left subtree AABB min
left_max            [f64; num_dims]           — left subtree AABB max
right_min           [f64; num_dims]           — right subtree AABB min
right_max           [f64; num_dims]           — right subtree AABB max
left_offset         u64                       — file offset of left child
right_offset        u64                       — file offset of right child
```

> Per-node AABBs (added in v2) replace the v1 layout that only carried the
> split value. They make `Inside` / `Outside` pruning a constant-time
> rectangle test instead of a recursive descent.

The writer reserves a node's slot before it builds the node's children, and
writes the nodes in that order, so an internal node's internal children
always lie after it. It splits by position, so fewer than 2^32 points make
at most 32 levels of internal nodes. A walk relies on both (Issue #1937): it
refuses a child that is an internal node but does not lie after its parent,
a walk deeper than 64 levels, and a walk that visits more internal nodes
than the file can hold. A correct tree never trips them; a corrupt one cannot make the
walk go round a cycle, overflow the stack, or reach a shared node along
2^depth paths.

## Build Algorithm

`BKDWriter::write` builds the tree from a flat row-major point buffer plus a
parallel `doc_ids` buffer. Construction is driven by the **widest-axis split**
heuristic:

1. Compute the AABB of the input subset.
2. Pick the axis whose `(max - min)` range is the widest (ties broken by
   lower dimension index for determinism).
3. Sort the index permutation by that axis and split at the median.
4. Recurse on the two halves until a subtree fits in `block_size` points
   (default and maximum `512`); emit it as a leaf.
5. Back-patch each parent's `left_offset` / `right_offset` once the children
   have been flushed.

The builder sorts an `index permutation` rather than the point/doc-id buffers
themselves, so it does **not** allocate per-point storage no matter how many
points are written.

### Numeric Robustness

Coordinates must be totally orderable. `BKDWriter::write` rejects `NaN`
explicitly because `NaN` has no defined ordering and would corrupt the
split decisions and per-node AABB invariants. Both `±INFINITY` are accepted
and act as natural sentinels for "unbounded" semantics in queries.

## Query: The IntersectVisitor Protocol

Queries against a BKD index are expressed as an
[`IntersectVisitor`](https://github.com/mosuka/laurus/blob/main/laurus/src/lexical/index/structures/visitor.rs)
implementation. The reader walks the tree and asks the visitor three things:

```rust
pub enum CellRelation {
    Inside,   // entire subtree is a hit — collect without per-point checks
    Outside,  // entire subtree can be skipped
    Crosses,  // recurse, or filter the leaf per-point
}

pub trait IntersectVisitor {
    fn compare(&self, cell: &AABB) -> CellRelation;
    fn visit_inside(&mut self, doc_id: u64);
    fn visit(&mut self, doc_id: u64, point: &[f64]);
}
```

The reader's traversal is:

```mermaid
graph TD
    A["compare(node.aabb)"]
    A -->|Inside| B["visit_inside(doc_id) for every doc<br/>under the subtree — no point read"]
    A -->|Outside| C["skip subtree"]
    A -->|Crosses, internal| D["recurse into children"]
    A -->|Crosses, leaf| E["visit(doc_id, point) per point<br/>visitor decides what is a hit"]
```

This three-valued classification is what unlocks pruning. A visitor that
always returns `Crosses` would still produce correct results — it would just
degrade to a full leaf scan.

### Range Queries

The legacy `BKDTree::range_search` API is now a thin wrapper around
`intersect`: it constructs a `RangeQueryVisitor` from the half-open / closed
range parameters and converts unbounded `None` slots into `±INFINITY`. The
visitor handles inclusive-vs-exclusive boundary checks itself.

### 2D Geographic Queries

The visitors of [`laurus::lexical::query::geo`](search/lexical_search.md)
target `Geo` fields, a 2D BKD of `[lat, lon]` in degrees:

| Query | Region tested by `compare` | Per-point check in `visit` |
| :--- | :--- | :--- |
| `GeoDistanceQuery` | the circle's lat/lon bounds vs. cell AABB: `Outside` or `Crosses` | point inside the bounds; the query then keeps those within the haversine radius |
| `GeoBoundingBoxQuery` | the box vs. cell AABB: `Outside` or `Crosses` | point inside the box |
| `GeoPolygonQuery` | the polygon vs. cell AABB: `Inside`, `Outside` or `Crosses` | point inside the polygon |
| `GeoPolylineQuery` | each edge's lat/lon bounds widened by the distance vs. cell AABB: `Outside` or `Crosses` | point inside an edge's bounds and within the distance of the great-circle arcs |

The distance, box and polyline queries score by distance, so they never
return `Inside`, which reports doc ids without coordinates. `GeoPolygonQuery`
scores every hit the same and needs no coordinates of a cell inside the
polygon: `compare` returns `Inside` when no edge of a ring comes near the
cell and its corner is inside, and the reader collects the cell's documents
through `visit_inside`. A cell an edge passes through is `Crosses`, and its
points are tested one by one. The edges of each ring are indexed by
latitude when the polygon is built, as Lucene's `EdgeTree`, so both tests
reach only the edges whose latitudes reach the cell or the point, and the
cost of a test grows with the edges across its latitudes rather than with
all of them; a ring of fewer than 8 edges is scanned edge by edge, which
costs less there (Issue #1762).

`GeoPolylineQuery` keeps the polyline's edges in a tree of caps of the
sphere, as PostGIS keeps a geography's, built from the polyline's order
when the polyline is built: an edge's cap is centered on the middle of its
arc, consecutive edges are in leaves of 8, and a parent's cap holds its
children's. A cap is as wide every way, so each node also holds a band
about a great circle, around the mean of its edges' great circles: a leaf
of long, nearly parallel edges, such as 8 legs of 1,000 km about 80 m
apart, gets a cap of about 500 km in radius but a band reaching about
340 m on either side of its great circle (Issue #1793). `compare` checks the bounds of only the
edges of the nodes near the cell, and `visit` measures a point by branch
and bound, the nearer nodes first, so a polyline of many vertices measures
few of them; a polyline of up to 32 edges is scanned edge by edge, which
costs less there (Issue #1783). The matches and distances are those of
checking every edge.

### 3D Geographic Queries

Four additional visitors live in [`laurus::lexical::query::geo3d`](geo3d.md)
and target `Geo3d` (3D ECEF) fields:

| Query | Region tested by `compare` | Per-point check in `visit` |
| :--- | :--- | :--- |
| `Geo3dDistanceQuery` | sphere `(centre, radius)` vs. cell AABB | Euclidean distance ≤ radius |
| `Geo3dBoundingBoxQuery` | query AABB vs. cell AABB | point inside query AABB |
| `Geo3dPolylineQuery` | each segment vs. cell AABB widened by the distance | Euclidean distance to the segments ≤ distance |
| `Geo3dPolygonQuery` | the cone from the centre that holds the polygon, then the cell's corners projected from the centre vs. the projected polygon: `Inside`, `Outside` or `Crosses` | the point's direction from the centre inside the polygon |

`Geo3dPolylineQuery` keeps the polyline's segments in a tree of boxes,
built from the polyline's order when the polyline is built: consecutive
segments in leaves of 8, neighbouring nodes in parents. `compare` clips
only the segments of the boxes near the widened cell, and `visit` measures
a point by branch and bound, the nearer boxes first, skipping a box farther
than the closest segment found so far, so a polyline of many vertices
measures few of them (Issue #1783). The matches and distances are those of
measuring every segment.

`Geo3dPolygonQuery` reads a polygon by a point's direction from the centre
(Issue #1761), and projects its rings from the centre onto the plane tangent
at the direction of the sum of the exterior's vertices, where every edge is
a straight segment. The projected polygon is the `GeoPolygonQuery`'s planar
code, its edges indexed the same way, with a tolerance of about 0.1 mm on
the surface instead of `1e-9` degrees. `compare` returns `Outside` for a
cell outside the cone from the centre that holds the polygon, and `Crosses`
for a cell that reaches the plane through the centre at right angles to that
direction, or holds the centre. Otherwise it projects the cell's eight
corners, whose images hold the image of the whole cell, and relates their
bounding rectangle, widened by the rounding of a projection, as
`GeoPolygonQuery` relates a cell: a cell inside the polygon is taken whole
through `visit_inside`.

The same primitive could host any future spatial query by writing a new
visitor.

### Nearest Documents

`GeoNearestQuery` and `Geo3dNearestQuery` look for documents in the order of
their distance, which a depth-first walk does not give. They read the tree
through `BKDTree::nearest_leaves` instead of `intersect` (Issue #2142): given
a function that tells how near to the query point a cell's points can be, it
keeps the cells seen so far in a priority queue, opens the nearest one, and
gives the leaves in the order of that bound. The query stops once the next
leaf's bound is above the distance of the `k`-th nearest point found, as no
point left can be nearer. So it reads the leaves around the query point and
the nodes above them, however many points the index holds there.

For a `Geo` field, the bound is the great-circle distance to the nearest
point of the latitude / longitude cell, across the antimeridian and over the
poles included; for a `Geo3d` field, the straight-line distance to the box.
Over several segments, the cells of every segment's tree are in one queue.

## Reader Internals

`BKDReader::intersect` uses per-query scratch buffers (`IntersectScratch`):
one for a leaf's unpacked values (Issue #1932) and one for the decoded points
of a `Crosses` leaf. Each grows to the size of the largest leaf encountered
and is then reused for every subsequent leaf, so a query touches the
allocator at most a handful of times regardless of how many leaves it visits.
The scratch also counts down the internal nodes the walk may still visit,
from the most the file can hold: the bytes past the index start divided by
the node size (Issue #1937).

Single-leaf trees (very small fields) are handled as a special case: the
"root offset" points directly at the only leaf and the reader skips the
internal-node descent entirely.

## See Also

- [3D Geographic Search](geo3d.md) — concrete BKD-backed queries for ECEF
  distance, bounding-box, and k-NN search.
- [Lexical Indexing](indexing/lexical_indexing.md) — where the `.bkd` segment
  file fits within the broader segment layout.
- [Lexical Search](search/lexical_search.md) — `NumericRangeQuery`,
  `GeoDistanceQuery` / `GeoBoundingBoxQuery`, and `Geo3dDistanceQuery` programmatic entry points.

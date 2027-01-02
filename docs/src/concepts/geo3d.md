# 3D Geographic Search (ECEF)

Laurus offers two geographic field types that target different problems:

| Field type | Backing structure | Coordinate system | Use it when … |
| :--- | :--- | :--- | :--- |
| `Geo` | 2D BKD-Tree | WGS84 latitude / longitude (degrees) | All your data lives at the surface and altitude does not matter. |
| `Geo3d` | 3D BKD-Tree | ECEF Cartesian `(x, y, z)` (metres) | Altitude is a first-class dimension — drones, satellites, indoor positioning, multi-floor buildings. |

Both share the same [BKD-Tree](bkd_tree.md) primitive; `Geo3d` simply adds a
third dimension and a different query vocabulary.

## Why ECEF?

`(latitude, longitude, altitude)` triples are convenient for humans but make
Euclidean distance unusable: a degree of longitude is ~111 km at the equator
and 0 km at the poles, and "altitude" is curved with the Earth's surface.

ECEF (Earth-Centered Earth-Fixed) flattens this into a Cartesian frame:

- The **origin** is the Earth's centre of mass.
- The **+X axis** points through the equator at 0° longitude.
- The **+Y axis** points through the equator at 90° E longitude.
- The **+Z axis** points through the geographic North Pole.
- All three axes are in **metres**.

In this frame the **straight-line distance between two points is just the
Euclidean norm** — no spherical trigonometry, no pole singularity, no
longitude-wrap. That property is what makes `Geo3d` queries usable from a
3D BKD-Tree without bespoke spatial code.

## Defining a Geo3d Field

```rust
use laurus::Schema;
use laurus::lexical::core::field::Geo3dOption;

let schema = Schema::builder()
    .add_geo3d_field("position", Geo3dOption::default())
    .build();
```

`Geo3dOption` exposes the same `indexed` / `stored` switches as the other
lexical field options. Indexed values populate the field's 3D BKD-Tree;
stored values are returned by `get_documents`.

The TOML form (used by `laurus-cli`):

```toml
[fields.position.Geo3d]
indexed = true
stored = true
```

## Indexing 3D Points

Use `DocumentBuilder::add_geo_ecef` to add a point in raw Cartesian
metres:

```rust
use laurus::Document;

// A point at lat=35.6586°, lon=139.7454°, height=250 m
// (already converted to ECEF — see "Coordinate Conversion" below).
let doc = Document::builder()
    .add_geo_ecef("position", -3_955_182.0, 3_350_553.0, 3_700_276.0)
    .build();

engine.put_document("tokyo-tower", doc).await?;
engine.commit().await?;
```

If the value already exists as a `GeoEcefPoint`, build it through the
unified `DataValue` API instead:

```rust
use laurus::{DataValue, GeoEcefPoint};

let p = GeoEcefPoint::new(-3_955_182.0, 3_350_553.0, 3_700_276.0);
let doc = Document::builder()
    .add_field("position", DataValue::GeoEcef(p))
    .build();
```

## Coordinate Conversion (WGS84 ↔ ECEF)

Most input arrives as `(latitude°, longitude°, height_m)`. Laurus exposes
the canonical pair of conversions in [`laurus::util::ecef`](https://github.com/mosuka/laurus/blob/main/laurus/src/util/ecef.rs):

```rust
use laurus::util::ecef::{wgs84_to_ecef, ecef_to_wgs84};

// Forward: lat/lon/height → ECEF
let p = wgs84_to_ecef(35.6586, 139.7454, 250.0);

// Reverse: ECEF → lat/lon/height
let (lat, lon, height) = ecef_to_wgs84(&p);
```

| Function | Direction | Algorithm |
| :--- | :--- | :--- |
| `wgs84_to_ecef(lat°, lon°, h_m)` | geographic → Cartesian | Closed-form prime-vertical formula. |
| `ecef_to_wgs84(&GeoEcefPoint)` | Cartesian → geographic | Bowring 1985 closed-form seed + 3 Newton-Raphson iterations. |

The reverse conversion round-trips with **sub-µm** precision on every axis
from sub-surface up to far beyond LEO altitudes. Near the poles the
implementation switches from the standard `h = p / cos(lat) - N` formula
(which diverges at `cos(lat) → 0`) to the meridian form
`h = z / sin(lat) - N(1 - e²)`.

The WGS84 ellipsoid constants used internally are also exposed as `pub
const`s (`WGS84_A`, `WGS84_F`, `WGS84_B`, `WGS84_E2`, `WGS84_E_PRIME_SQ`)
so external code can reference the exact values laurus uses.

## Query Types

Five query types target `Geo3d` fields. All five read the shared 3D
BKD-Tree, `Geo3dNearestQuery` its leaves
[in the order of their distance](bkd_tree.md#nearest-documents) and the
others through an
[`IntersectVisitor`](bkd_tree.md#query-the-intersectvisitor-protocol), and
need the field's BKD-Tree: a `Geo3d` field that is stored but not indexed
matches none of them.

In a Boolean query whose lead, a more selective required clause, has few
documents against the points a walk would match, the sphere, box, polyline
and polygon queries check the lead's documents from the field's DocValues
instead of walking the tree, in the segments with a tree, with the same
matches and scores (Issue #1951); see
[Lexical Search](search/lexical_search.md#geodistancequery--geoboundingboxquery).
`Geo3dNearestQuery` reads the tree from the nearest cells outwards, or the
DocValues of the documents that match the clauses beside it when they are
few.

### Sphere (radius) — `Geo3dDistanceQuery`

Find every document whose stored point lies within `distance_m` metres of a
centre point. Score is `1 - distance / radius`, clamped to `[0, 1]`.

```rust
use laurus::lexical::query::geo3d::Geo3dDistanceQuery;
use laurus::GeoEcefPoint;

let centre = GeoEcefPoint::new(-3_955_182.0, 3_350_553.0, 3_700_276.0);
let query = Geo3dDistanceQuery::new("position", centre, 5_000.0); // 5 km radius
```

The visitor prunes cells with [`AABB::min_distance_sq_to_point`] (the
`Outside` test, in squared-distance space so it avoids `sqrt`) and never
returns `CellRelation::Inside` from `compare`: the `Inside` path reports doc
ids without their coordinates, and the query needs every point's real
distance for its score and its distance-ascending order. A cell that lies
wholly within the sphere is therefore visited as `Crosses` and its points
decoded. (Before #1594 such cells were
reported `Inside`, and every point under them got distance `0` and score
`1.0` regardless of where it actually was.)

### Bounding Box — `Geo3dBoundingBoxQuery`

Find every document whose stored point lies inside an axis-aligned 3D box
defined by `(min_x, min_y, min_z)` and `(max_x, max_y, max_z)`.

```rust
use laurus::lexical::query::geo3d::Geo3dBoundingBoxQuery;
use laurus::GeoEcefPoint;

let min = GeoEcefPoint::new(-4_000_000.0, 3_300_000.0, 3_650_000.0);
let max = GeoEcefPoint::new(-3_900_000.0, 3_400_000.0, 3_750_000.0);
let query = Geo3dBoundingBoxQuery::new("position", min, max)?;
```

The constructor returns `Result` because every `min[i]` must be `≤ max[i]`;
mismatched bounds are rejected at construction time rather than producing
silently-empty results.

> **Caveat.** The query box is axis-aligned in ECEF Cartesian space. A box
> built from two `(lat, lon, height)` corners by converting each corner
> separately is **not** the same shape as the spherical-shell region a user
> might intuitively expect. For region queries on the Earth's surface,
> `Geo3dDistanceQuery` (a true 3D sphere) usually matches user intuition
> better.

### k-Nearest Neighbours — `Geo3dNearestQuery`

Find the `k` nearest documents to a query point. Beside other clauses of a
Boolean query, they are the `k` nearest of the documents that match them
(Issue #2142): `+kind:drone +position:geo3d_nearest(..., 10)` finds 10
drones when there are 10, not the drones among the 10 nearest objects.
[GeoNearestQuery](search/lexical_search.md#geonearestquery), the same query
for `Geo` fields, lists which clauses count and how the documents are found.

```rust
use laurus::lexical::query::geo3d::Geo3dNearestQuery;
use laurus::GeoEcefPoint;

let centre = GeoEcefPoint::new(-3_955_182.0, 3_350_553.0, 3_700_276.0);
let query = Geo3dNearestQuery::new("position", centre, 10) // 10 nearest
    .with_max_radius(1_000_000.0);      // none farther than 1 000 km
```

Fewer than `k` hits mean that fewer documents match the other clauses and
have a point within `max_radius_m` (default `1.0e10` m, i.e. 10⁷ km). A
document `d` metres away scores `1 / (1 + d / 1000)`: `1.0` at the centre,
`0.5` at 1 km, `0.1` at 9 km, whatever `k` and the other documents are.

The `k` nearest are those of the whole index, however many segments it
has: a search holding this query, alone or as a clause, picks them among
the points of every segment. Such a search therefore runs over the whole
index, not segment by segment in parallel.

### Polyline — `Geo3dPolylineQuery`

Find every document whose stored point lies within `distance_m` metres of
the straight segments through a polyline's vertices, in order: a flight
path, a tunnel or a cable (Issue #1596). Score is `1 - distance / radius`,
clamped to `[0, 1]`, by the closest point, as for the sphere; a single vertex
is the sphere query.

```rust
use laurus::lexical::query::geo3d::{Geo3dPolyline, Geo3dPolylineQuery};
use laurus::util::ecef::wgs84_to_ecef;

// Within 500 m of a flight path at 1,000 m
let path = Geo3dPolyline::new(vec![
    wgs84_to_ecef(35.0, 139.0, 1_000.0),
    wgs84_to_ecef(35.4, 139.6, 1_000.0),
])?;
let query = Geo3dPolylineQuery::new("position", path, 500.0);
```

A segment is a chord: between two points on the surface it runs below it,
by about `L² / 8R` midway for a segment of length `L`, 196 m for 100 km and
about 20 km for 1,000 km. A path that should follow the surface over long
distances needs more vertices, or a 2D `Geo` field and `GeoPolylineQuery`,
whose edges are great-circle arcs on the surface. `Geo3dPolyline::new` takes
one vertex or more, repeated vertices included, and rejects a NaN or
infinite coordinate.

`compare` returns `Outside` when no segment meets the cell widened by the
distance on every side (a box that holds every point within the distance of
the cell), and `Crosses` otherwise, never `Inside`: as for the sphere, the
score needs each point's distance.

### Polygon — `Geo3dPolygonQuery`

Find every document whose stored point's direction from the Earth's centre
is inside a polygon on the surface, whatever its height: the drones or
aircraft over an area (Issue #1761). Every hit scores the boost (`1.0`
unless set), as for the `Geo` polygon, since a polygon has no centre to
score by.

```rust
use laurus::lexical::query::geo3d::{Geo3dPolygon, Geo3dPolygonQuery};
use laurus::util::ecef::wgs84_to_ecef;

let ring = |points: &[(f64, f64)]| {
    points
        .iter()
        .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
        .collect::<Vec<_>>()
};
// A square over Tokyo Bay with a square hole; a ring may be closed or not
let polygon = Geo3dPolygon::new(
    ring(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]),
    vec![ring(&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)])],
)?;
let query = Geo3dPolygonQuery::new("position", polygon);
```

The polygon is read as Lucene's spatial3d reads one: an edge is the shorter
arc on the plane through the Earth's centre and its two vertices, and a
point is inside when the ray from the centre through it passes inside the
polygon. Only a vertex's direction counts: a vertex on the surface and the
points above and below it are the same vertex. A `Geo3dPolyline`'s segment
between two vertices lies on the same plane as this edge between them.

The boundary is not where latitudes and longitudes alone would put it:

| Compared with | How far the boundary is |
| :--- | :--- |
| A `GeoPolygon` with the same latitudes and longitudes, whose edges are straight in latitude and longitude | 137 m north of an edge of 100 km along the 35th parallel, midway, and 13.7 km for 1,000 km |
| The vertical above the boundary | A point's direction from the centre and its normal part: at latitude 45°, 0.4 m at a height of 120 m, 34 m at 10 km and 1.26 km at 400 km |

A point on an edge or vertex of the exterior is inside, and one on an edge
or vertex of a hole is not, within about 0.1 mm on the surface. The polygon
has to lie within a hemisphere: every vertex, of the holes too, less than
about 89.994° from the direction of the sum of the exterior's vertices. A
polygon whose vertices are all within 44.99° of some direction always does.
A polygon around a pole needs nothing special, unlike a `GeoPolygon`, which
rejects one, and neither does one across the antimeridian: there are no
longitudes. The rings' orientation does not matter, and self-intersection is
not checked. `Geo3dPolygon::new` rejects a NaN or infinite coordinate, a
vertex at the centre, a polygon not within a hemisphere, and a ring of fewer
than 3 distinct directions.

`compare` projects the cell's corners from the centre onto the plane tangent
at the direction of the sum of the exterior's vertices, where every edge is
a straight segment, and relates their bounding rectangle to the projected
polygon as the `Geo` polygon relates a cell in latitude and longitude. A cell
inside the polygon is taken whole, without its points' coordinates. A cell
outside the cone from the centre that holds the polygon is `Outside` at
once, and one that reaches the plane through the centre at right angles to
that direction, or holds the centre, is `Crosses`.

## Query DSL

`Geo3d` queries are also exposed in the unified Query DSL (see
[Query DSL → Geo3d Functions](query_dsl.md#3d-geographic-queries-geo3d_)):

```text
position:geo3d_distance(-3955182, 3350553, 3700276, 5000)
position:geo3d_bbox(-4000000, 3300000, 3650000, -3900000, 3400000, 3750000)
position:geo3d_nearest(-3955182, 3350553, 3700276, 10)
position:geo3d_polyline((-3955182, 3350553, 3700276, -3940000, 3360000, 3710000), 500)
position:geo3d_polygon((-3947453, 3431469, 3637867, -4006739, 3362054, 3637867, -3957385, 3320640, 3728192, -3898829, 3389200, 3728192))
```

| Form | Arguments |
| :--- | :--- |
| `geo3d_distance(x, y, z, distance_m)` | centre `(x, y, z)` and maximum distance in metres |
| `geo3d_bbox(min_x, min_y, min_z, max_x, max_y, max_z)` | two opposite corners of the AABB |
| `geo3d_nearest(x, y, z, k)` | centre `(x, y, z)` and the integer `k`, how many of the documents that match the other clauses to find |
| `geo3d_polyline((x, y, z, ...), distance_m)` | the vertices `(x, y, z)` in parentheses, one or more, and the maximum distance in metres |
| `geo3d_polygon((x, y, z, ...), (x, y, z, ...), ...)` | the rings, each of 3 vertices `(x, y, z)` or more in parentheses: the exterior first, then the holes |

All numeric arguments are signed floats; the `k` of `geo3d_nearest` is an
unsigned integer.

## Wire Formats

### gRPC

Protocol Buffers expose 3D geo as a dedicated `Value` variant alongside a
`Geo3dPoint` message and a `Geo3dOption` schema option:

```proto
message Geo3dPoint {
  double x = 1;
  double y = 2;
  double z = 3;
}

message Value {
  oneof kind {
    // ...
    Geo3dPoint geo3d_value = 12;
  }
}

message Geo3dOption {
  bool indexed = 1;
  bool stored = 2;
}
```

See [`common.proto`](https://github.com/mosuka/laurus/blob/main/laurus-server/proto/laurus/v1/common.proto) and
[`index.proto`](https://github.com/mosuka/laurus/blob/main/laurus-server/proto/laurus/v1/index.proto) for the full definitions.

### HTTP gateway / MCP

JSON documents accept `Geo3d` values as a `{ "x": …, "y": …, "z": … }`
object:

```json
{
  "position": { "x": -3955182.0, "y": 3350553.0, "z": 3700276.0 }
}
```

The HTTP gateway converts this to `DataValue::GeoEcef` before forwarding
to the engine; the MCP server uses the same convention.

## When *not* to Use Geo3d

- **Pure 2D map queries** (radius from a coordinate on the surface, simple
  bounding boxes on a tile map) — keep using `Geo`. The 2D BKD is one
  dimension lighter and the WGS84 input matches user intuition.
- **Approximate semantic similarity** of a learned location embedding —
  that is a vector field (`Hnsw`, `Flat`, `Ivf`), not a `Geo3d` field.

## See Also

- [BKD-Tree](bkd_tree.md) — the underlying multi-dimensional index that
  also backs `Integer`, `Float`, `DateTime`, and 2D `Geo` fields.
- [Schema & Fields](schema_and_fields.md) — `Geo3d` alongside the rest of
  the field type table.
- [Query DSL](query_dsl.md) — full geo3d DSL grammar.
- [Lexical Search](search/lexical_search.md) — programmatic entry points
  for every lexical query type.
- [`laurus-wasm/examples/geo3d/`](https://github.com/mosuka/laurus/tree/main/laurus-wasm/examples/geo3d) —
  browser-side demo: live satellite positions on a CesiumJS 3D globe with
  `geo3d_bbox` and `geo3d_nearest` queries.

[`AABB::min_distance_sq_to_point`]: https://github.com/mosuka/laurus/blob/main/laurus/src/lexical/index/structures/aabb.rs

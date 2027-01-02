//! PHP wrappers for all Laurus query types.
//!
//! Each PHP query class stores the data needed to construct the Rust query.
//! Vector query classes produce [`VectorSearchQuery`] instead.
//!
//! Multi-word parameters are camelCase (`$maxEdits`, `$distanceM`), as
//! everywhere in this binding; see "Parameter names" in the crate docs.
#![allow(non_snake_case)]

use std::cell::RefCell;

use ext_php_rs::convert::FromZval;
use ext_php_rs::exception::PhpException;
use ext_php_rs::prelude::*;
use ext_php_rs::types::{ZendClassObject, ZendHashTable, Zval};
use ext_php_rs::zend::ce;
use laurus::GeoEcefPoint;
use laurus::lexical::span::{SpanQueryBuilder, SpanQueryWrapper};
use laurus::lexical::{
    BooleanQuery, DateTimeRangeQuery, FuzzyQuery, Geo3dBoundingBoxQuery, Geo3dDistanceQuery,
    Geo3dNearestQuery, Geo3dPolygon, Geo3dPolygonQuery, Geo3dPolyline, Geo3dPolylineQuery,
    GeoBoundingBoxQuery, GeoDistanceQuery, GeoNearestQuery, GeoPoint, GeoPolygonQuery,
    GeoPolylineQuery, NumericRangeQuery, NumericType, PhraseQuery, TermQuery, WildcardQuery,
};
use laurus::vector::Vector;
use laurus::vector::store::request::QueryVector;
use laurus::{DataValue, LexicalSearchQuery, QueryPayload, VectorSearchQuery};

use crate::convert::{type_error, value_error};
use crate::errors::laurus_err;

// ---------------------------------------------------------------------------
// Helper: extract a lexical query from any PHP query object
// ---------------------------------------------------------------------------

/// Extract a Laurus lexical query from an arbitrary PHP Zval.
///
/// Supports: `TermQuery`, `PhraseQuery`, `FuzzyQuery`, `WildcardQuery`,
/// `NumericRangeQuery`, `GeoDistanceQuery`, `GeoBoundingBoxQuery`, `GeoNearestQuery`,
/// `Geo3dDistanceQuery`, `Geo3dBoundingBoxQuery`, `Geo3dNearestQuery`, `BooleanQuery`,
/// `SpanQuery`.
///
/// # Arguments
///
/// * `zv` - PHP Zval that should be one of the query types.
///
/// # Returns
///
/// A boxed `dyn Query` implementing the lexical query.
pub fn extract_lexical_query(zv: &Zval) -> PhpResult<Box<dyn laurus::lexical::Query>> {
    if let Some(obj) = <&ZendClassObject<PhpTermQuery>>::from_zval(zv) {
        let q: &PhpTermQuery = obj;
        return Ok(Box::new(TermQuery::new(&q.field, &q.term)));
    }
    if let Some(obj) = <&ZendClassObject<PhpPhraseQuery>>::from_zval(zv) {
        let q: &PhpPhraseQuery = obj;
        return Ok(Box::new(PhraseQuery::new(&q.field, q.terms.clone())));
    }
    if let Some(obj) = <&ZendClassObject<PhpFuzzyQuery>>::from_zval(zv) {
        let q: &PhpFuzzyQuery = obj;
        return Ok(Box::new(
            FuzzyQuery::new(&q.field, &q.term).max_edits(q.max_edits),
        ));
    }
    if let Some(obj) = <&ZendClassObject<PhpWildcardQuery>>::from_zval(zv) {
        let q: &PhpWildcardQuery = obj;
        return Ok(Box::new(WildcardQuery::new(&q.field, &q.pattern).map_err(
            |e| ext_php_rs::exception::PhpException::from_message(e.to_string()),
        )?));
    }
    if let Some(obj) = <&ZendClassObject<PhpNumericRangeQuery>>::from_zval(zv) {
        let q: &PhpNumericRangeQuery = obj;
        return Ok(q.build());
    }
    if let Some(obj) = <&ZendClassObject<PhpDateTimeRangeQuery>>::from_zval(zv) {
        let q: &PhpDateTimeRangeQuery = obj;
        return q
            .build()
            .map_err(|e| ext_php_rs::exception::PhpException::from_message(e.to_string()));
    }
    if let Some(obj) = <&ZendClassObject<PhpGeoDistanceQuery>>::from_zval(zv) {
        let q: &PhpGeoDistanceQuery = obj;
        return q
            .build()
            .map_err(|e| ext_php_rs::exception::PhpException::from_message(e.to_string()));
    }
    if let Some(obj) = <&ZendClassObject<PhpGeoBoundingBoxQuery>>::from_zval(zv) {
        let q: &PhpGeoBoundingBoxQuery = obj;
        return q
            .build()
            .map_err(|e| ext_php_rs::exception::PhpException::from_message(e.to_string()));
    }
    if let Some(obj) = <&ZendClassObject<PhpGeoNearestQuery>>::from_zval(zv) {
        let q: &PhpGeoNearestQuery = obj;
        return Ok(Box::new(q.query.clone()));
    }
    if let Some(obj) = <&ZendClassObject<PhpGeo3dDistanceQuery>>::from_zval(zv) {
        let q: &PhpGeo3dDistanceQuery = obj;
        return Ok(q.build());
    }
    if let Some(obj) = <&ZendClassObject<PhpGeo3dBoundingBoxQuery>>::from_zval(zv) {
        let q: &PhpGeo3dBoundingBoxQuery = obj;
        return q
            .build()
            .map_err(|e| ext_php_rs::exception::PhpException::from_message(e.to_string()));
    }
    if let Some(obj) = <&ZendClassObject<PhpGeo3dNearestQuery>>::from_zval(zv) {
        let q: &PhpGeo3dNearestQuery = obj;
        return Ok(q.build());
    }
    if let Some(obj) = <&ZendClassObject<PhpGeoPolygonQuery>>::from_zval(zv) {
        let q: &PhpGeoPolygonQuery = obj;
        return Ok(Box::new(q.query.clone()));
    }
    if let Some(obj) = <&ZendClassObject<PhpGeoPolylineQuery>>::from_zval(zv) {
        let q: &PhpGeoPolylineQuery = obj;
        return Ok(Box::new(q.query.clone()));
    }
    if let Some(obj) = <&ZendClassObject<PhpGeo3dPolylineQuery>>::from_zval(zv) {
        let q: &PhpGeo3dPolylineQuery = obj;
        return Ok(Box::new(q.query.clone()));
    }
    if let Some(obj) = <&ZendClassObject<PhpGeo3dPolygonQuery>>::from_zval(zv) {
        let q: &PhpGeo3dPolygonQuery = obj;
        return Ok(Box::new(q.query.clone()));
    }
    if let Some(obj) = <&ZendClassObject<PhpBooleanQuery>>::from_zval(zv) {
        let q: &PhpBooleanQuery = obj;
        return q.build_query();
    }
    if let Some(obj) = <&ZendClassObject<PhpSpanQuery>>::from_zval(zv) {
        let q: &PhpSpanQuery = obj;
        return Ok(Box::new(SpanQueryWrapper::new(q.kind.build(&q.field))));
    }
    Err("Expected a lexical query type (TermQuery, BooleanQuery, …)".into())
}

/// Wrap an arbitrary PHP query Zval as a `LexicalSearchQuery::Obj`.
///
/// # Arguments
///
/// * `zv` - PHP Zval query object.
///
/// # Returns
///
/// A `LexicalSearchQuery` wrapping the extracted query.
pub fn zval_to_lexical_search_query(zv: &Zval) -> PhpResult<LexicalSearchQuery> {
    Ok(LexicalSearchQuery::Obj(extract_lexical_query(zv)?))
}

/// Check whether the PHP Zval is a vector query type.
///
/// # Arguments
///
/// * `zv` - PHP Zval to check.
///
/// # Returns
///
/// `true` if the value is a `VectorQuery` or `VectorTextQuery`.
pub fn is_vector_query(zv: &Zval) -> bool {
    <&ZendClassObject<PhpVectorQuery>>::from_zval(zv).is_some()
        || <&ZendClassObject<PhpVectorTextQuery>>::from_zval(zv).is_some()
}

/// Convert a vector query PHP Zval into a [`VectorSearchQuery`].
///
/// # Arguments
///
/// * `zv` - PHP Zval that should be `VectorQuery` or `VectorTextQuery`.
///
/// # Returns
///
/// The corresponding `VectorSearchQuery`.
pub fn zval_to_vector_search_query(zv: &Zval) -> PhpResult<VectorSearchQuery> {
    if let Some(obj) = <&ZendClassObject<PhpVectorQuery>>::from_zval(zv) {
        let q: &PhpVectorQuery = obj;
        return Ok(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(q.vector.clone()),
            weight: 1.0,
            fields: Some(vec![q.field.clone()]),
        }]));
    }
    if let Some(obj) = <&ZendClassObject<PhpVectorTextQuery>>::from_zval(zv) {
        let q: &PhpVectorTextQuery = obj;
        return Ok(VectorSearchQuery::Payloads(vec![QueryPayload::new(
            &q.field,
            DataValue::Text(q.text.clone()),
        )]));
    }
    Err("Expected VectorQuery or VectorTextQuery".into())
}

// ---------------------------------------------------------------------------
// Internal span-query recipe enum (Clone so it can be nested)
// ---------------------------------------------------------------------------

/// Internal representation of span query structure for deferred building.
#[derive(Clone)]
pub enum SpanKind {
    /// Single term span.
    Term(String),
    /// Near proximity span with slop and ordering.
    Near(Vec<SpanKind>, u32, bool),
    /// Containing span: big span that contains little span.
    Containing(Box<SpanKind>, Box<SpanKind>),
    /// Within span: include span within exclude span at a maximum distance.
    Within(Box<SpanKind>, Box<SpanKind>, u32),
}

impl SpanKind {
    /// Build a concrete `SpanQuery` from this recipe.
    ///
    /// # Arguments
    ///
    /// * `field` - Field name to search within.
    pub fn build(&self, field: &str) -> Box<dyn laurus::lexical::span::SpanQuery> {
        let sb = SpanQueryBuilder::new(field);
        match self {
            SpanKind::Term(t) => Box::new(sb.term(t)),
            SpanKind::Near(clauses, slop, ordered) => {
                let built: Vec<Box<dyn laurus::lexical::span::SpanQuery>> =
                    clauses.iter().map(|c| c.build(field)).collect();
                Box::new(sb.near(built, *slop, *ordered))
            }
            SpanKind::Containing(big, little) => {
                Box::new(sb.containing(big.build(field), little.build(field)))
            }
            SpanKind::Within(include, exclude, dist) => {
                Box::new(sb.within(include.build(field), exclude.build(field), *dist))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// TermQuery
// ---------------------------------------------------------------------------

/// Exact single-term lexical query (`Laurus\TermQuery`).
#[php_class]
#[php(name = "Laurus\\TermQuery")]
pub struct PhpTermQuery {
    pub field: String,
    pub term: String,
}

#[php_impl]
impl PhpTermQuery {
    /// Create a new term query.
    ///
    /// # Arguments
    ///
    /// * `field` - Field name to search.
    /// * `term` - Exact term to match.
    pub fn __construct(field: String, term: String) -> Self {
        Self { field, term }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!("TermQuery(field='{}', term='{}')", self.field, self.term)
    }
}

// ---------------------------------------------------------------------------
// PhraseQuery
// ---------------------------------------------------------------------------

/// Exact phrase (word-sequence) lexical query (`Laurus\PhraseQuery`).
#[php_class]
#[php(name = "Laurus\\PhraseQuery")]
pub struct PhpPhraseQuery {
    pub field: String,
    pub terms: Vec<String>,
}

#[php_impl]
impl PhpPhraseQuery {
    /// Create a new phrase query.
    ///
    /// # Arguments
    ///
    /// * `field` - Field name to search.
    /// * `terms` - Array of terms forming the phrase.
    pub fn __construct(field: String, terms: Vec<String>) -> Self {
        Self { field, terms }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "PhraseQuery(field='{}', terms={:?})",
            self.field, self.terms
        )
    }
}

// ---------------------------------------------------------------------------
// Helper: read an unsigned 32-bit query parameter
// ---------------------------------------------------------------------------

/// Convert a PHP integer parameter (`name` of `query`) to the `u32` the
/// core query takes.
///
/// Throws `\ValueError` naming the query and the parameter for a value
/// outside `0..=4294967295`. An `as u32` cast kept only the low 32 bits, so
/// `-1` became 4294967295 and 4294967296 became 0 (Issue #1590).
fn u32_param(query: &str, name: &str, value: i64) -> PhpResult<u32> {
    u32::try_from(value).map_err(|_| {
        PhpException::new(
            format!(
                "{query}: {name} must be between 0 and {}, got {value}",
                u32::MAX
            ),
            0,
            ce::value_error(),
        )
    })
}

// ---------------------------------------------------------------------------
// FuzzyQuery
// ---------------------------------------------------------------------------

/// Approximate (typo-tolerant) lexical query (`Laurus\FuzzyQuery`).
#[php_class]
#[php(name = "Laurus\\FuzzyQuery")]
pub struct PhpFuzzyQuery {
    pub field: String,
    pub term: String,
    pub max_edits: u32,
}

#[php_impl]
impl PhpFuzzyQuery {
    /// Create a new fuzzy query.
    ///
    /// # Arguments
    ///
    /// * `field` - Field name.
    /// * `term` - Term to match approximately.
    /// * `maxEdits` - Maximum edit distance (default: 2).
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `maxEdits` is outside `0..=4294967295`.
    #[php(defaults(maxEdits = 2))]
    pub fn __construct(field: String, term: String, maxEdits: i64) -> PhpResult<Self> {
        Ok(Self {
            field,
            term,
            max_edits: u32_param("FuzzyQuery", "maxEdits", maxEdits)?,
        })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "FuzzyQuery(field='{}', term='{}', max_edits={})",
            self.field, self.term, self.max_edits
        )
    }
}

// ---------------------------------------------------------------------------
// WildcardQuery
// ---------------------------------------------------------------------------

/// Wildcard pattern lexical query (`Laurus\WildcardQuery`).
///
/// `*` matches any sequence, `?` matches any single character. A backslash
/// takes the next character literally (`\*` matches `*`).
#[php_class]
#[php(name = "Laurus\\WildcardQuery")]
pub struct PhpWildcardQuery {
    pub field: String,
    pub pattern: String,
}

#[php_impl]
impl PhpWildcardQuery {
    /// Create a new wildcard query.
    ///
    /// # Arguments
    ///
    /// * `field` - Field name to search.
    /// * `pattern` - Wildcard pattern.
    pub fn __construct(field: String, pattern: String) -> Self {
        Self { field, pattern }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "WildcardQuery(field='{}', pattern='{}')",
            self.field, self.pattern
        )
    }
}

// ---------------------------------------------------------------------------
// NumericRangeQuery
// ---------------------------------------------------------------------------

/// Internal representation of numeric range kind.
///
/// Both kinds hold their bounds as `f64`, as read by `numeric_bound`;
/// an integer range is truncated to `i64` when it is built, as
/// `NumericRangeQuery::i64_range` would (it, too, goes through `f64`).
#[derive(Clone)]
pub enum NumericKind {
    /// Integer range with optional min and max.
    Integer(Option<f64>, Option<f64>),
    /// Float range with optional min and max.
    Float(Option<f64>, Option<f64>),
}

/// Read a range bound: `null` is no bound, and an `int` or a `float` is read
/// as an `f64` whichever numeric type the range has (Issue #1601).
///
/// `i64::from_zval` returns `None` for a `float` and `f64::from_zval` for an
/// `int`, so `NAN` or `2.5` in an integer range, or `5` in a float range,
/// used to become an open side without an error. Read this way, `NAN`
/// reaches the search, which rejects it, and a fraction in an integer range
/// is truncated as the core truncates it.
///
/// # Errors
///
/// Throws `\TypeError` naming the bound (`name`) for a value of any other
/// type, such as a string, an array or a `bool`, which used to become no
/// bound without an error (Issue #1605).
fn numeric_bound(name: &str, zval: &Zval) -> PhpResult<Option<f64>> {
    if zval.is_null() {
        return Ok(None);
    }
    zval.long()
        .map(|v| v as f64)
        .or_else(|| zval.double())
        .map(Some)
        .ok_or_else(|| {
            PhpException::new(
                format!(
                    "NumericRangeQuery: {name} must be an int, a float or null, got {}",
                    zval.get_type()
                ),
                0,
                ce::type_error(),
            )
        })
}

/// How `__toString` shows an integer range's bound: the `i64` the range
/// searches with, or `NaN`, which the search rejects.
fn integer_bound_repr(bound: Option<f64>) -> String {
    match bound {
        None => "None".to_string(),
        Some(v) if v.is_nan() => "Some(NaN)".to_string(),
        Some(v) => format!("Some({})", v as i64),
    }
}

/// Numeric range filter query (`Laurus\NumericRangeQuery`).
///
/// Use `numericType` parameter to specify "integer" or "float".
#[php_class]
#[php(name = "Laurus\\NumericRangeQuery")]
pub struct PhpNumericRangeQuery {
    pub field: String,
    pub kind: NumericKind,
}

#[php_impl]
impl PhpNumericRangeQuery {
    /// Create a new numeric range query.
    ///
    /// # Arguments
    ///
    /// * `field` - Field name.
    /// * `min` - Lower bound, an `int` or a `float` for either numeric type
    ///   (pass null for unbounded). An integer range truncates a `float`.
    /// * `max` - Upper bound, as `min`.
    /// * `numericType` - "integer" or "float" (default: "integer").
    ///
    /// A `NAN` bound is rejected with `ValueError` when the query is
    /// searched (Issue #1601).
    ///
    /// # Errors
    ///
    /// Throws `\TypeError` if `min` or `max` is neither `null`, an `int`
    /// nor a `float` (Issue #1605).
    pub fn __construct(
        field: String,
        min: &Zval,
        max: &Zval,
        numericType: Option<String>,
    ) -> PhpResult<Self> {
        let nt = numericType.unwrap_or_else(|| "integer".to_string());
        let (min, max) = (numeric_bound("min", min)?, numeric_bound("max", max)?);
        let kind = if nt == "float" {
            NumericKind::Float(min, max)
        } else {
            NumericKind::Integer(min, max)
        };
        Ok(Self { field, kind })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        match &self.kind {
            NumericKind::Integer(min, max) => {
                format!(
                    "NumericRangeQuery(field='{}', min={}, max={}, type='integer')",
                    self.field,
                    integer_bound_repr(*min),
                    integer_bound_repr(*max)
                )
            }
            NumericKind::Float(min, max) => {
                format!(
                    "NumericRangeQuery(field='{}', min={:?}, max={:?}, type='float')",
                    self.field, min, max
                )
            }
        }
    }
}

impl PhpNumericRangeQuery {
    /// Build the underlying Rust `NumericRangeQuery`.
    pub fn build(&self) -> Box<dyn laurus::lexical::Query> {
        match &self.kind {
            NumericKind::Float(min, max) => {
                Box::new(NumericRangeQuery::f64_range(&self.field, *min, *max))
            }
            // `new` truncates each bound to an `i64` and keeps a `NaN`
            // bound so that the search rejects it (Issue #1601).
            NumericKind::Integer(min, max) => Box::new(NumericRangeQuery::new(
                &self.field,
                NumericType::Integer,
                *min,
                *max,
                true,
                true,
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// DateTimeRangeQuery
// ---------------------------------------------------------------------------

/// DateTime range filter query (`Laurus\DateTimeRangeQuery`, Issue #1179).
///
/// Both bounds are inclusive; pass `null` to leave a side open. Bounds are
/// strings in any form the query DSL accepts: RFC 3339
/// (`"2024-01-01T09:00:00+09:00"`, normalized to UTC), a naive
/// `"YYYY-MM-DDTHH:MM:SS[.fff]"` (UTC), or a date `"YYYY-MM-DD"` (midnight
/// UTC). A `DateTimeInterface` can be passed as `$dt->format(DATE_RFC3339)`.
///
/// Constructors cannot fail in ext-php-rs, so a malformed bound is reported
/// when the query is used (`Index::search`, `BooleanQuery` clauses).
#[php_class]
#[php(name = "Laurus\\DateTimeRangeQuery")]
pub struct PhpDateTimeRangeQuery {
    pub field: String,
    pub min: Option<String>,
    pub max: Option<String>,
}

#[php_impl]
impl PhpDateTimeRangeQuery {
    /// Create a new datetime range query.
    ///
    /// # Arguments
    ///
    /// * `field` - Field name.
    /// * `min` - Lower bound literal (default: `null`, unbounded).
    /// * `max` - Upper bound literal (default: `null`, unbounded).
    ///
    /// Both bounds can be left out, as `null` (Issue #1613); they used to
    /// be required.
    pub fn __construct(field: String, min: Option<&Zval>, max: Option<&Zval>) -> Self {
        let literal = |zv: Option<&Zval>| match zv {
            Some(zv) if !zv.is_null() => String::from_zval(zv),
            _ => None,
        };
        Self {
            field,
            min: literal(min),
            max: literal(max),
        }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "DateTimeRangeQuery(field='{}', min={:?}, max={:?})",
            self.field, self.min, self.max
        )
    }
}

impl PhpDateTimeRangeQuery {
    /// Build the underlying Rust `DateTimeRangeQuery`.
    pub fn build(&self) -> laurus::Result<Box<dyn laurus::lexical::Query>> {
        Ok(Box::new(DateTimeRangeQuery::from_literals(
            &self.field,
            self.min.as_deref(),
            self.max.as_deref(),
            true,
            true,
        )?))
    }
}

// ---------------------------------------------------------------------------
// GeoDistanceQuery
// ---------------------------------------------------------------------------

/// Geographic distance (radius) search query (`Laurus\GeoDistanceQuery`).
#[php_class]
#[php(name = "Laurus\\GeoDistanceQuery")]
pub struct PhpGeoDistanceQuery {
    pub field: String,
    pub lat: f64,
    pub lon: f64,
    pub distance_m: f64,
}

#[php_impl]
impl PhpGeoDistanceQuery {
    /// Create a radius-based geo distance query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo field name.
    /// * `lat` - Center latitude.
    /// * `lon` - Center longitude.
    /// * `distanceM` - Maximum distance from the centre in meters.
    pub fn within_radius(field: String, lat: f64, lon: f64, distanceM: f64) -> Self {
        Self {
            field,
            lat,
            lon,
            distance_m: distanceM,
        }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "GeoDistanceQuery.withinRadius(field='{}', lat={}, lon={}, distanceM={})",
            self.field, self.lat, self.lon, self.distance_m
        )
    }
}

impl PhpGeoDistanceQuery {
    /// Build the underlying Rust `GeoDistanceQuery`.
    pub fn build(&self) -> laurus::Result<Box<dyn laurus::lexical::Query>> {
        Ok(Box::new(GeoDistanceQuery::within_radius(
            &self.field,
            self.lat,
            self.lon,
            self.distance_m,
        )?))
    }
}

// ---------------------------------------------------------------------------
// GeoBoundingBoxQuery
// ---------------------------------------------------------------------------

/// Geographic bounding-box search query (`Laurus\GeoBoundingBoxQuery`).
#[php_class]
#[php(name = "Laurus\\GeoBoundingBoxQuery")]
pub struct PhpGeoBoundingBoxQuery {
    pub field: String,
    pub min_lat: f64,
    pub min_lon: f64,
    pub max_lat: f64,
    pub max_lon: f64,
}

#[php_impl]
impl PhpGeoBoundingBoxQuery {
    /// Create a bounding-box geo query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo field name.
    /// * `minLat` - Southern boundary.
    /// * `minLon` - Western boundary.
    /// * `maxLat` - Northern boundary.
    /// * `maxLon` - Eastern boundary.
    pub fn within_bounding_box(
        field: String,
        minLat: f64,
        minLon: f64,
        maxLat: f64,
        maxLon: f64,
    ) -> Self {
        Self {
            field,
            min_lat: minLat,
            min_lon: minLon,
            max_lat: maxLat,
            max_lon: maxLon,
        }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "GeoBoundingBoxQuery.withinBoundingBox(field='{}', minLat={}, minLon={}, maxLat={}, maxLon={})",
            self.field, self.min_lat, self.min_lon, self.max_lat, self.max_lon
        )
    }
}

impl PhpGeoBoundingBoxQuery {
    /// Build the underlying Rust `GeoBoundingBoxQuery`.
    pub fn build(&self) -> laurus::Result<Box<dyn laurus::lexical::Query>> {
        Ok(Box::new(GeoBoundingBoxQuery::within_bounding_box(
            &self.field,
            self.min_lat,
            self.min_lon,
            self.max_lat,
            self.max_lon,
        )?))
    }
}

// ---------------------------------------------------------------------------
// GeoNearestQuery
// ---------------------------------------------------------------------------

/// K-nearest-neighbours query over a `Geo` field
/// (`Laurus\GeoNearestQuery`), as `geo_nearest` in the DSL.
///
/// In a `BooleanQuery`, matches the `k` nearest of the documents that match
/// its other `must` clauses and none of its `mustNot` clauses; a `should`
/// clause beside a `must` one does not narrow them. The distance is along
/// the surface, and a hit `d` meters away scores `1 / (1 + d / 1000)`.
/// Construct via the `kNearest` static factory.
#[php_class]
#[php(name = "Laurus\\GeoNearestQuery")]
pub struct PhpGeoNearestQuery {
    pub query: GeoNearestQuery,
}

#[php_impl]
impl PhpGeoNearestQuery {
    /// Create a k-nearest-neighbours query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo field name.
    /// * `lat` - Center latitude.
    /// * `lon` - Center longitude.
    /// * `k` - Number of nearest neighbours to return: the nearest of the
    ///   documents that match the clauses beside the query.
    /// * `maxRadiusM` - The largest distance of a match in meters (optional,
    ///   default: any distance).
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `k` is outside `0..=4294967295`, or the
    /// latitude or longitude is out of range.
    pub fn k_nearest(
        field: String,
        lat: f64,
        lon: f64,
        k: i64,
        maxRadiusM: Option<f64>,
    ) -> PhpResult<Self> {
        let k = u32_param("GeoNearestQuery::kNearest", "k", k)?;
        let center = GeoPoint::try_new(lat, lon).map_err(|e| value_error(e.to_string()))?;
        let mut query = GeoNearestQuery::new(field, center, k as usize);
        if let Some(radius) = maxRadiusM {
            query = query.with_max_radius(radius);
        }
        Ok(Self { query })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        let center = self.query.center();
        format!(
            "GeoNearestQuery.kNearest(field='{}', lat={}, lon={}, k={})",
            self.query.field(),
            center.lat,
            center.lon,
            self.query.k()
        )
    }
}

// ---------------------------------------------------------------------------
// Geo3dDistanceQuery
// ---------------------------------------------------------------------------

/// 3D ECEF sphere query (`Laurus\Geo3dDistanceQuery`).
///
/// Returns documents whose 3D ECEF point lies within `distanceM` meters of the
/// query centre. Construct via the `withinSphere` static factory.
#[php_class]
#[php(name = "Laurus\\Geo3dDistanceQuery")]
pub struct PhpGeo3dDistanceQuery {
    pub field: String,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub distance_m: f64,
}

#[php_impl]
impl PhpGeo3dDistanceQuery {
    /// Create a sphere-based 3D geo query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo3d field name.
    /// * `x` - Centre ECEF X coordinate (meters).
    /// * `y` - Centre ECEF Y coordinate (meters).
    /// * `z` - Centre ECEF Z coordinate (meters).
    /// * `distanceM` - Maximum distance from the centre in meters
    ///   (i.e. the search sphere's radius).
    pub fn within_sphere(field: String, x: f64, y: f64, z: f64, distanceM: f64) -> Self {
        Self {
            field,
            x,
            y,
            z,
            distance_m: distanceM,
        }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "Geo3dDistanceQuery(field='{}', x={}, y={}, z={}, distanceM={})",
            self.field, self.x, self.y, self.z, self.distance_m
        )
    }
}

impl PhpGeo3dDistanceQuery {
    /// Build the underlying Rust [`Geo3dDistanceQuery`].
    pub fn build(&self) -> Box<dyn laurus::lexical::Query> {
        Box::new(Geo3dDistanceQuery::new(
            &self.field,
            GeoEcefPoint::new(self.x, self.y, self.z),
            self.distance_m,
        ))
    }
}

// ---------------------------------------------------------------------------
// Geo3dBoundingBoxQuery
// ---------------------------------------------------------------------------

/// 3D ECEF axis-aligned bounding box query (`Laurus\Geo3dBoundingBoxQuery`).
///
/// Returns documents whose 3D ECEF point lies inside the AABB defined by
/// `[minX, maxX] x [minY, maxY] x [minZ, maxZ]`. Construct via the
/// `withinBox` static factory.
#[php_class]
#[php(name = "Laurus\\Geo3dBoundingBoxQuery")]
pub struct PhpGeo3dBoundingBoxQuery {
    pub field: String,
    pub min_x: f64,
    pub min_y: f64,
    pub min_z: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub max_z: f64,
}

#[php_impl]
impl PhpGeo3dBoundingBoxQuery {
    /// Create a 3D AABB geo query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo3d field name.
    /// * `minX` - Minimum ECEF X (meters).
    /// * `minY` - Minimum ECEF Y (meters).
    /// * `minZ` - Minimum ECEF Z (meters).
    /// * `maxX` - Maximum ECEF X (meters).
    /// * `maxY` - Maximum ECEF Y (meters).
    /// * `maxZ` - Maximum ECEF Z (meters).
    #[allow(clippy::too_many_arguments)]
    pub fn within_box(
        field: String,
        minX: f64,
        minY: f64,
        minZ: f64,
        maxX: f64,
        maxY: f64,
        maxZ: f64,
    ) -> Self {
        Self {
            field,
            min_x: minX,
            min_y: minY,
            min_z: minZ,
            max_x: maxX,
            max_y: maxY,
            max_z: maxZ,
        }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "Geo3dBoundingBoxQuery(field='{}', min=({}, {}, {}), max=({}, {}, {}))",
            self.field, self.min_x, self.min_y, self.min_z, self.max_x, self.max_y, self.max_z
        )
    }
}

impl PhpGeo3dBoundingBoxQuery {
    /// Build the underlying Rust [`Geo3dBoundingBoxQuery`].
    pub fn build(&self) -> laurus::Result<Box<dyn laurus::lexical::Query>> {
        Ok(Box::new(Geo3dBoundingBoxQuery::new(
            &self.field,
            GeoEcefPoint::new(self.min_x, self.min_y, self.min_z),
            GeoEcefPoint::new(self.max_x, self.max_y, self.max_z),
        )?))
    }
}

// ---------------------------------------------------------------------------
// Geo3dNearestQuery
// ---------------------------------------------------------------------------

/// 3D ECEF k-nearest-neighbours query (`Laurus\Geo3dNearestQuery`).
///
/// Returns the `k` documents whose 3D ECEF points are closest to the query
/// centre. Construct via the `kNearest` static factory.
#[php_class]
#[php(name = "Laurus\\Geo3dNearestQuery")]
pub struct PhpGeo3dNearestQuery {
    pub field: String,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub k: u32,
    pub max_radius_m: Option<f64>,
}

#[php_impl]
impl PhpGeo3dNearestQuery {
    /// Create a k-NN 3D geo query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo3d field name.
    /// * `x` - Centre ECEF X coordinate (meters).
    /// * `y` - Centre ECEF Y coordinate (meters).
    /// * `z` - Centre ECEF Z coordinate (meters).
    /// * `k` - Number of nearest neighbours to return: the nearest of the
    ///   documents that match the clauses beside the query.
    /// * `maxRadiusM` - The largest distance of a match in meters (optional,
    ///   default 1e10).
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `k` is outside `0..=4294967295`.
    #[allow(clippy::too_many_arguments)]
    pub fn k_nearest(
        field: String,
        x: f64,
        y: f64,
        z: f64,
        k: i64,
        maxRadiusM: Option<f64>,
    ) -> PhpResult<Self> {
        Ok(Self {
            field,
            x,
            y,
            z,
            k: u32_param("Geo3dNearestQuery::kNearest", "k", k)?,
            max_radius_m: maxRadiusM,
        })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "Geo3dNearestQuery.kNearest(field='{}', x={}, y={}, z={}, k={})",
            self.field, self.x, self.y, self.z, self.k
        )
    }
}

impl PhpGeo3dNearestQuery {
    /// Build the underlying Rust [`Geo3dNearestQuery`].
    pub fn build(&self) -> Box<dyn laurus::lexical::Query> {
        let mut q = Geo3dNearestQuery::new(
            &self.field,
            GeoEcefPoint::new(self.x, self.y, self.z),
            self.k as usize,
        );
        if let Some(r) = self.max_radius_m {
            q = q.with_max_radius(r);
        }
        Box::new(q)
    }
}

// ---------------------------------------------------------------------------
// Vertices of a polygon or a polyline (Issue #1596)
// ---------------------------------------------------------------------------

/// The coordinates `keys` of each vertex of `vertices`, an array with those
/// keys as a point in a document is written. Other keys are not read.
///
/// `what` names the list in the errors ("the exterior", "hole 0", "the
/// polyline"). A vertex that is not an array, or a coordinate that is not a
/// float, throws `\TypeError`; a missing key throws `\ValueError`, as for a
/// point in a document.
fn vertex_coordinates<const N: usize>(
    vertices: &ZendHashTable,
    what: &str,
    keys: [&str; N],
) -> PhpResult<Vec<[f64; N]>> {
    let quoted = || {
        keys.iter()
            .map(|k| format!("'{k}'"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    vertices
        .values()
        .enumerate()
        .map(|(i, vertex)| {
            let point = vertex.array().ok_or_else(|| {
                type_error(format!(
                    "vertex {i} of {what} must be an array with the keys {}",
                    quoted()
                ))
            })?;
            let mut coordinates = [0.0; N];
            for (coordinate, key) in coordinates.iter_mut().zip(keys) {
                let value = point.get(key).ok_or_else(|| {
                    value_error(format!(
                        "vertex {i} of {what} has no '{key}': a vertex is an array with the keys {}",
                        quoted()
                    ))
                })?;
                *coordinate = f64::from_zval(value).ok_or_else(|| {
                    type_error(format!("vertex {i} of {what}: '{key}' must be a float"))
                })?;
            }
            Ok(coordinates)
        })
        .collect()
}

/// The `(lat, lon)` pairs of `vertices`.
fn lat_lon_vertices(vertices: &ZendHashTable, what: &str) -> PhpResult<Vec<(f64, f64)>> {
    Ok(vertex_coordinates(vertices, what, ["lat", "lon"])?
        .into_iter()
        .map(|[lat, lon]| (lat, lon))
        .collect())
}

/// The ECEF points of `vertices`, arrays with the keys `'x'`, `'y'` and
/// `'z'`.
fn ecef_vertices(vertices: &ZendHashTable, what: &str) -> PhpResult<Vec<GeoEcefPoint>> {
    Ok(vertex_coordinates(vertices, what, ["x", "y", "z"])?
        .into_iter()
        .map(|[x, y, z]| GeoEcefPoint::new(x, y, z))
        .collect())
}

// ---------------------------------------------------------------------------
// GeoPolygonQuery
// ---------------------------------------------------------------------------

/// Polygon query over a `Geo` field (`Laurus\GeoPolygonQuery`).
///
/// Matches the documents with a point inside a polygon, with holes, as
/// `geo_polygon` in the DSL does. Every hit scores 1.0. Construct via the
/// `withinPolygon` static factory.
#[php_class]
#[php(name = "Laurus\\GeoPolygonQuery")]
pub struct PhpGeoPolygonQuery {
    pub query: GeoPolygonQuery,
}

#[php_impl]
impl PhpGeoPolygonQuery {
    /// Create a polygon query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo field name.
    /// * `exterior` - The exterior ring: arrays with the keys `'lat'` and
    ///   `'lon'`.
    /// * `holes` - Rings like `exterior` (optional).
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if a ring has fewer than 3 distinct vertices, a
    /// latitude or longitude is out of range, an edge spans exactly 180
    /// degrees of longitude, a ring goes around a pole, or a vertex has no
    /// `'lat'` or `'lon'`; `\TypeError` if a vertex is not an array or a
    /// coordinate is not a float.
    pub fn within_polygon(
        field: String,
        exterior: &ZendHashTable,
        holes: Option<&ZendHashTable>,
    ) -> PhpResult<Self> {
        let exterior = lat_lon_vertices(exterior, "the exterior")?;
        let holes: Vec<Vec<(f64, f64)>> = match holes {
            None => Vec::new(),
            Some(holes) => holes
                .values()
                .enumerate()
                .map(|(i, hole)| {
                    let what = format!("hole {i}");
                    let ring = hole.array().ok_or_else(|| {
                        type_error(format!("{what} must be an array of vertices"))
                    })?;
                    lat_lon_vertices(ring, &what)
                })
                .collect::<PhpResult<_>>()?,
        };
        let holes: Vec<&[(f64, f64)]> = holes.iter().map(Vec::as_slice).collect();
        let query =
            GeoPolygonQuery::within_polygon(field, &exterior, &holes).map_err(laurus_err)?;
        Ok(Self { query })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        let polygon = self.query.polygon();
        format!(
            "GeoPolygonQuery.withinPolygon(field='{}', exterior={} vertices, holes={})",
            self.query.field(),
            // The ring is kept closed: its last vertex repeats its first.
            polygon.exterior().len() - 1,
            polygon.holes().len()
        )
    }
}

// ---------------------------------------------------------------------------
// GeoPolylineQuery
// ---------------------------------------------------------------------------

/// Distance-to-polyline query over a `Geo` field
/// (`Laurus\GeoPolylineQuery`).
///
/// Matches the documents with a point within a distance of a polyline of
/// great-circle arcs, as `geo_polyline` in the DSL does. A hit scores
/// `1 - d / distanceM` by its closest point. Construct via the
/// `withinDistance` static factory.
#[php_class]
#[php(name = "Laurus\\GeoPolylineQuery")]
pub struct PhpGeoPolylineQuery {
    pub query: GeoPolylineQuery,
}

#[php_impl]
impl PhpGeoPolylineQuery {
    /// Create a distance-to-polyline query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo field name.
    /// * `vertices` - The polyline: arrays with the keys `'lat'` and
    ///   `'lon'`. One vertex is a point.
    /// * `distanceM` - Maximum distance from the polyline in meters.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if there is no vertex, a latitude or longitude
    /// is out of range, an edge joins two antipodal points, or a vertex has
    /// no `'lat'` or `'lon'`; `\TypeError` if a vertex is not an array or a
    /// coordinate is not a float.
    pub fn within_distance(
        field: String,
        vertices: &ZendHashTable,
        distanceM: f64,
    ) -> PhpResult<Self> {
        let vertices = lat_lon_vertices(vertices, "the polyline")?;
        let query =
            GeoPolylineQuery::within_distance(field, &vertices, distanceM).map_err(laurus_err)?;
        Ok(Self { query })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "GeoPolylineQuery.withinDistance(field='{}', vertices={}, distanceM={})",
            self.query.field(),
            self.query.polyline().vertices().len(),
            self.query.distance_m()
        )
    }
}

// ---------------------------------------------------------------------------
// Geo3dPolylineQuery
// ---------------------------------------------------------------------------

/// 3D ECEF distance-to-polyline query (`Laurus\Geo3dPolylineQuery`).
///
/// Matches the documents whose point lies within `distanceM` meters of a
/// polyline of straight segments, as `geo3d_polyline` in the DSL does. A
/// hit scores `1 - d / distanceM` by its closest point. Construct via the
/// `withinDistance` static factory.
#[php_class]
#[php(name = "Laurus\\Geo3dPolylineQuery")]
pub struct PhpGeo3dPolylineQuery {
    pub query: Geo3dPolylineQuery,
}

#[php_impl]
impl PhpGeo3dPolylineQuery {
    /// Create a 3D distance-to-polyline query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo3d field name.
    /// * `vertices` - The polyline: arrays with the keys `'x'`, `'y'` and
    ///   `'z'` in ECEF meters. One vertex is a point.
    /// * `distanceM` - Maximum distance from the polyline in meters.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if there is no vertex, a coordinate is not
    /// finite, or a vertex has no `'x'`, `'y'` or `'z'`; `\TypeError` if a
    /// vertex is not an array or a coordinate is not a float.
    pub fn within_distance(
        field: String,
        vertices: &ZendHashTable,
        distanceM: f64,
    ) -> PhpResult<Self> {
        let vertices = ecef_vertices(vertices, "the polyline")?;
        let polyline = Geo3dPolyline::new(vertices).map_err(laurus_err)?;
        Ok(Self {
            query: Geo3dPolylineQuery::new(field, polyline, distanceM),
        })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "Geo3dPolylineQuery.withinDistance(field='{}', vertices={}, distanceM={})",
            self.query.field(),
            self.query.polyline().vertices().len(),
            self.query.distance_m()
        )
    }
}

// ---------------------------------------------------------------------------
// Geo3dPolygonQuery
// ---------------------------------------------------------------------------

/// 3D ECEF polygon query (`Laurus\Geo3dPolygonQuery`).
///
/// Matches the documents whose point's direction from the Earth's center
/// is inside a polygon, with holes, whatever its height, as
/// `geo3d_polygon` in the DSL does. Each edge is the plane through the
/// center and its two vertices, and the polygon has to lie within a
/// hemisphere. Every hit scores 1.0. Construct via the `withinPolygon`
/// static factory.
#[php_class]
#[php(name = "Laurus\\Geo3dPolygonQuery")]
pub struct PhpGeo3dPolygonQuery {
    pub query: Geo3dPolygonQuery,
}

#[php_impl]
impl PhpGeo3dPolygonQuery {
    /// Create a 3D polygon query.
    ///
    /// # Arguments
    ///
    /// * `field` - Geo3d field name.
    /// * `exterior` - The exterior ring: arrays with the keys `'x'`, `'y'`
    ///   and `'z'` in ECEF meters.
    /// * `holes` - Rings like `exterior` (optional).
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if a coordinate is not finite, a vertex is the
    /// center, a ring has fewer than 3 distinct directions, the polygon is
    /// not within a hemisphere, or a vertex has no `'x'`, `'y'` or `'z'`;
    /// `\TypeError` if a vertex is not an array or a coordinate is not a
    /// float.
    pub fn within_polygon(
        field: String,
        exterior: &ZendHashTable,
        holes: Option<&ZendHashTable>,
    ) -> PhpResult<Self> {
        let exterior = ecef_vertices(exterior, "the exterior")?;
        let holes: Vec<Vec<GeoEcefPoint>> = match holes {
            None => Vec::new(),
            Some(holes) => holes
                .values()
                .enumerate()
                .map(|(i, hole)| {
                    let what = format!("hole {i}");
                    let ring = hole.array().ok_or_else(|| {
                        type_error(format!("{what} must be an array of vertices"))
                    })?;
                    ecef_vertices(ring, &what)
                })
                .collect::<PhpResult<_>>()?,
        };
        let polygon = Geo3dPolygon::new(exterior, holes).map_err(laurus_err)?;
        Ok(Self {
            query: Geo3dPolygonQuery::new(field, polygon),
        })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        let polygon = self.query.polygon();
        format!(
            "Geo3dPolygonQuery.withinPolygon(field='{}', exterior={} vertices, holes={})",
            self.query.field(),
            // The ring is kept closed: its last vertex repeats its first.
            polygon.exterior().len() - 1,
            polygon.holes().len()
        )
    }
}

// ---------------------------------------------------------------------------
// BooleanQuery
// ---------------------------------------------------------------------------

/// Boolean combination query (`Laurus\BooleanQuery`).
///
/// Supports AND (must), OR (should), and NOT (must_not) clauses.
#[php_class]
#[php(name = "Laurus\\BooleanQuery")]
pub struct PhpBooleanQuery {
    pub musts: RefCell<Vec<Box<dyn laurus::lexical::Query>>>,
    pub shoulds: RefCell<Vec<Box<dyn laurus::lexical::Query>>>,
    pub must_nots: RefCell<Vec<Box<dyn laurus::lexical::Query>>>,
}

#[php_impl]
impl PhpBooleanQuery {
    /// Create a new empty boolean query.
    pub fn __construct() -> Self {
        Self {
            musts: RefCell::new(Vec::new()),
            shoulds: RefCell::new(Vec::new()),
            must_nots: RefCell::new(Vec::new()),
        }
    }

    /// Add a MUST (required) clause.
    ///
    /// # Arguments
    ///
    /// * `query` - A lexical query object.
    pub fn must(&self, query: &Zval) -> PhpResult<()> {
        let q = extract_lexical_query(query)?;
        self.musts.borrow_mut().push(q);
        Ok(())
    }

    /// Add a SHOULD (optional, boosts score) clause.
    ///
    /// # Arguments
    ///
    /// * `query` - A lexical query object.
    pub fn should(&self, query: &Zval) -> PhpResult<()> {
        let q = extract_lexical_query(query)?;
        self.shoulds.borrow_mut().push(q);
        Ok(())
    }

    /// Add a MUST_NOT (exclusion) clause.
    ///
    /// # Arguments
    ///
    /// * `query` - A lexical query object.
    pub fn must_not(&self, query: &Zval) -> PhpResult<()> {
        let q = extract_lexical_query(query)?;
        self.must_nots.borrow_mut().push(q);
        Ok(())
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "BooleanQuery(musts={}, shoulds={}, must_nots={})",
            self.musts.borrow().len(),
            self.shoulds.borrow().len(),
            self.must_nots.borrow().len()
        )
    }
}

impl PhpBooleanQuery {
    /// Build the underlying Rust [`BooleanQuery`].
    pub fn build_query(&self) -> PhpResult<Box<dyn laurus::lexical::Query>> {
        let mut bq = BooleanQuery::new();
        for q in self.musts.borrow_mut().drain(..) {
            bq.add_must(q);
        }
        for q in self.shoulds.borrow_mut().drain(..) {
            bq.add_should(q);
        }
        for q in self.must_nots.borrow_mut().drain(..) {
            bq.add_must_not(q);
        }
        Ok(Box::new(bq))
    }
}

// ---------------------------------------------------------------------------
// SpanQuery
// ---------------------------------------------------------------------------

/// Positional / proximity span query (`Laurus\SpanQuery`).
///
/// Use the static methods to construct span queries, which can be nested to
/// build complex positional expressions.
#[php_class]
#[php(name = "Laurus\\SpanQuery")]
pub struct PhpSpanQuery {
    pub field: String,
    pub kind: SpanKind,
}

#[php_impl]
impl PhpSpanQuery {
    /// Single-term span query.
    ///
    /// # Arguments
    ///
    /// * `field` - Field to search.
    /// * `term` - Term to match.
    pub fn term(field: String, term: String) -> Self {
        Self {
            field,
            kind: SpanKind::Term(term),
        }
    }

    /// SpanNear: terms appearing within `slop` positions of each other.
    ///
    /// # Arguments
    ///
    /// * `field` - Field to search.
    /// * `terms` - Array of term strings.
    /// * `slop` - Maximum token distance between terms (default: 0).
    /// * `ordered` - Whether terms must appear in order (default: true).
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `slop` is outside `0..=4294967295`.
    #[php(defaults(slop = 0, ordered = true))]
    pub fn near(field: String, terms: Vec<String>, slop: i64, ordered: bool) -> PhpResult<Self> {
        let slop = u32_param("SpanQuery::near", "slop", slop)?;
        let kinds = terms.into_iter().map(SpanKind::Term).collect();
        Ok(Self {
            field,
            kind: SpanKind::Near(kinds, slop, ordered),
        })
    }

    /// SpanNear with nested `SpanQuery` clauses instead of plain terms.
    ///
    /// Use this when you need a `SpanNear` that contains other span queries
    /// (e.g. another `SpanNear`, a `SpanContaining`, or a `SpanWithin`)
    /// rather than just term clauses.
    ///
    /// # Arguments
    ///
    /// * `field` - Field to search.
    /// * `clauses` - Array of `Laurus\\SpanQuery` instances. Each clause's
    ///   `field` is replaced by `field` at build time, so nested clauses are
    ///   re-rooted onto the outer field.
    /// * `slop` - Maximum token distance between clauses (default: 0).
    /// * `ordered` - Whether clauses must appear in order (default: true).
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `slop` is outside `0..=4294967295`.
    #[php(defaults(slop = 0, ordered = true))]
    pub fn near_spans(
        field: String,
        clauses: Vec<&PhpSpanQuery>,
        slop: i64,
        ordered: bool,
    ) -> PhpResult<Self> {
        let slop = u32_param("SpanQuery::nearSpans", "slop", slop)?;
        let kinds: Vec<SpanKind> = clauses.iter().map(|c| c.kind.clone()).collect();
        Ok(Self {
            field,
            kind: SpanKind::Near(kinds, slop, ordered),
        })
    }

    /// SpanContaining: a span that contains another span.
    ///
    /// # Arguments
    ///
    /// * `field` - Field to search.
    /// * `big` - Outer span query.
    /// * `little` - Inner span query.
    pub fn containing(field: String, big: &PhpSpanQuery, little: &PhpSpanQuery) -> Self {
        Self {
            field,
            kind: SpanKind::Containing(Box::new(big.kind.clone()), Box::new(little.kind.clone())),
        }
    }

    /// SpanWithin: a span included within another span at a maximum distance.
    ///
    /// # Arguments
    ///
    /// * `field` - Field to search.
    /// * `include` - Span to include.
    /// * `exclude` - Span to exclude.
    /// * `distance` - Maximum distance.
    ///
    /// # Errors
    ///
    /// Throws `\ValueError` if `distance` is outside `0..=4294967295`.
    pub fn within(
        field: String,
        include: &PhpSpanQuery,
        exclude: &PhpSpanQuery,
        distance: i64,
    ) -> PhpResult<Self> {
        let distance = u32_param("SpanQuery::within", "distance", distance)?;
        Ok(Self {
            field,
            kind: SpanKind::Within(
                Box::new(include.kind.clone()),
                Box::new(exclude.kind.clone()),
                distance,
            ),
        })
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!("SpanQuery(field='{}')", self.field)
    }
}

// ---------------------------------------------------------------------------
// VectorQuery (pre-computed vector)
// ---------------------------------------------------------------------------

/// Vector search query using a pre-computed embedding vector (`Laurus\VectorQuery`).
#[php_class]
#[php(name = "Laurus\\VectorQuery")]
pub struct PhpVectorQuery {
    pub field: String,
    pub vector: Vec<f32>,
}

#[php_impl]
impl PhpVectorQuery {
    /// Create a new vector query.
    ///
    /// # Arguments
    ///
    /// * `field` - Vector field name.
    /// * `vector` - Pre-computed embedding vector as array of floats.
    pub fn __construct(field: String, vector: Vec<f64>) -> Self {
        Self {
            field,
            vector: vector.into_iter().map(|f| f as f32).collect(),
        }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "VectorQuery(field='{}', dims={})",
            self.field,
            self.vector.len()
        )
    }
}

// ---------------------------------------------------------------------------
// VectorTextQuery (text → Rust Embedder → vector)
// ---------------------------------------------------------------------------

/// Vector search query where text is embedded by the Rust-side Embedder
/// (`Laurus\VectorTextQuery`).
#[php_class]
#[php(name = "Laurus\\VectorTextQuery")]
pub struct PhpVectorTextQuery {
    pub field: String,
    pub text: String,
}

#[php_impl]
impl PhpVectorTextQuery {
    /// Create a new vector text query.
    ///
    /// # Arguments
    ///
    /// * `field` - Vector field name.
    /// * `text` - Text to be embedded by the Rust-side embedder.
    pub fn __construct(field: String, text: String) -> Self {
        Self { field, text }
    }

    /// Return a string representation.
    pub fn __to_string(&self) -> String {
        format!(
            "VectorTextQuery(field='{}', text='{}')",
            self.field, self.text
        )
    }
}

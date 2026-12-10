//! Readers decode their rkyv payloads from aligned buffers (Issue #1977).
//!
//! rkyv refuses to read an archive that is not aligned for its values. A
//! `Vec<u8>` is only guaranteed an alignment of 1, so a reader that read a
//! payload into one and decoded it worked only because the allocator gave
//! the `Vec` a larger alignment than it asked for. This test binary installs
//! an allocator that gives every allocation of alignment 1 an odd address,
//! as an allocator may, so that a reader decoding from such a buffer fails
//! here.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;

use laurus::lexical::core::field::{FieldOption, GeoOption, TextOption};
use laurus::lexical::index::LexicalIndex;
use laurus::lexical::index::inverted::InvertedIndex;
use laurus::lexical::query::geo::GeoDistanceQuery;
use laurus::lexical::query::term::TermQuery;
use laurus::lexical::query::{BooleanQuery, GeoPoint};
use laurus::lexical::{LexicalIndexConfig, LexicalSearchRequest, LexicalStore};
use laurus::storage::Storage;
use laurus::storage::memory::{MemoryStorage, MemoryStorageConfig};
use laurus::store::log::{DocumentLog, LogEntry};
use laurus::{DataValue, Document};

/// An allocator that places every allocation of alignment 1 one byte past
/// a 16-aligned block, so that its address is odd, and leaves the others to
/// the system allocator.
struct OddAddresses;

/// The layout of the block an allocation of `layout` (of alignment 1) is
/// placed in.
fn block(layout: Layout) -> Layout {
    Layout::from_size_align(layout.size() + 16, 16).expect("a valid layout")
}

unsafe impl GlobalAlloc for OddAddresses {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.align() != 1 {
            return unsafe { System.alloc(layout) };
        }
        let base = unsafe { System.alloc(block(layout)) };
        if base.is_null() {
            return base;
        }
        unsafe { base.add(1) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.align() != 1 {
            return unsafe { System.dealloc(ptr, layout) };
        }
        unsafe { System.dealloc(ptr.sub(1), block(layout)) }
    }
}

#[global_allocator]
static ALLOCATOR: OddAddresses = OddAddresses;

fn memory_storage() -> Arc<dyn Storage> {
    Arc::new(MemoryStorage::new(MemoryStorageConfig::default()))
}

/// The premise: a `Vec<u8>` has an odd address in this binary, so it is not
/// aligned for any archived value wider than a byte.
#[test]
fn a_byte_vec_has_an_odd_address_here() {
    for len in [1, 64, 4096] {
        let bytes = vec![0u8; len];
        assert_eq!(bytes.as_ptr() as usize % 2, 1, "{len} bytes");
    }
}

/// DocValues: the first read of a column decodes its payload.
#[test]
fn doc_values_are_read_whatever_the_allocator_aligns() {
    let storage = memory_storage();
    let index = InvertedIndex::create(storage, Default::default()).unwrap();
    let mut writer = index.writer().unwrap();
    for (popularity, price) in [(42, 1.5), (7, 2.25), (19, 3.0)] {
        let doc = Document::builder()
            .add_field("popularity", DataValue::Int64(popularity))
            .add_field("price", DataValue::Float64(price))
            .add_field("body", DataValue::Text("alpha".into()))
            .build();
        writer.add_document(doc).unwrap();
    }
    writer.commit().unwrap();

    let reader = index.reader().unwrap();
    let mut popularity = Vec::new();
    let mut price = Vec::new();
    for doc_id in 0..3 {
        popularity.push(reader.get_doc_value("popularity", doc_id).unwrap());
        price.push(reader.get_doc_value("price", doc_id).unwrap());
    }
    assert_eq!(
        popularity,
        [42, 7, 19].map(|v| Some(DataValue::Int64(v))),
        "popularity"
    );
    assert_eq!(
        price,
        [1.5, 2.25, 3.0].map(|v| Some(DataValue::Float64(v))),
        "price"
    );
}

/// The geo column (Issue #1954): a geo clause led by a more selective
/// clause checks the lead's documents against the column of the field's
/// points, read from the DocValues payload, instead of walking its tree.
#[test]
fn a_geo_clause_reads_its_column_whatever_the_allocator_aligns() {
    let storage = memory_storage();
    let config = LexicalIndexConfig::builder()
        .add_field(
            "location",
            FieldOption::Geo(GeoOption {
                indexed: true,
                stored: true,
                multi_valued: false,
                doc_values: true,
            }),
        )
        .add_field("body", FieldOption::Text(TextOption::default()))
        .build();
    let store = LexicalStore::new(storage, config).unwrap();
    // 100 points around (35.68, 139.76), within 2 km of it; "rare" on two.
    for id in 0..100_u64 {
        let lat = 35.68 + (id % 10) as f64 * 0.001;
        let lon = 139.76 + (id / 10) as f64 * 0.001;
        let body = if id % 50 == 7 { "rare" } else { "common" };
        let doc = Document::builder()
            .add_field(
                "location",
                DataValue::Geo(GeoPoint::try_new(lat, lon).unwrap()),
            )
            .add_field("body", DataValue::Text(body.into()))
            .build();
        store.upsert_document(id, doc).unwrap();
    }
    store.commit().unwrap();

    let mut query = BooleanQuery::new();
    query.add_must(Box::new(TermQuery::new("body", "rare")));
    query.add_must(Box::new(
        GeoDistanceQuery::within_radius("location", 35.68, 139.76, 5_000.0).unwrap(),
    ));
    let mut ids: Vec<u64> = store
        .search(LexicalSearchRequest::new(Box::new(query)))
        .unwrap()
        .hits
        .iter()
        .map(|hit| hit.doc_id)
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, [7, 57]);
}

/// WAL replay: every record a log wrote is read back by another log on the
/// same file, none taken for a torn trailing record.
#[test]
fn wal_records_are_replayed_whatever_the_allocator_aligns() {
    let storage = memory_storage();
    let ids = ["a", "b", "c"];
    {
        let log = DocumentLog::new(storage.clone(), "wal", storage.clone()).unwrap();
        for id in ids {
            let doc = Document::builder()
                .add_field("body", DataValue::Text(format!("text of {id}")))
                .build();
            log.append(id, &doc).unwrap();
        }
    }

    let log = DocumentLog::new(storage.clone(), "wal", storage.clone()).unwrap();
    let records = log.read_all().unwrap();
    let replayed: Vec<String> = records
        .iter()
        .map(|record| match &record.entry {
            LogEntry::Upsert { external_id, .. } => external_id.clone(),
            other => panic!("unexpected entry {other:?}"),
        })
        .collect();
    assert_eq!(replayed, ids);
}

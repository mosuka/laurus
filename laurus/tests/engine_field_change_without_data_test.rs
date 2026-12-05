//! Issue #1902: a change of a vector field that `classify_change` calls
//! `Destructive`, and a change between a lexical and a vector option, are
//! classified by whether a live document holds the field's data. One that
//! discards nothing is a `Reindex`, and is not recorded in
//! `pending_reindex`; the field is still recreated under the new option.
//! A lexical field that kept nothing of its values (neither indexed nor
//! stored) stays `Destructive` when it becomes a vector field, as turning
//! `indexed` on for it does (Issue #1889).

use std::sync::{Arc, Mutex};

use laurus::storage::memory::MemoryStorage;
use laurus::vector::Vector;
use laurus::{
    BytesOption, DistanceMetric, Document, Engine, FieldChangeKind, FieldOption, FlatOption,
    HnswOption, IntegerOption, MultiVectorOption, QueryVector, Schema, SchemaPersistHook,
    SearchRequestBuilder, TextOption, UpdateFieldOptions, VectorSearchQuery,
};

use FieldChangeKind::{Destructive, Reindex};

const REINDEX: UpdateFieldOptions = UpdateFieldOptions {
    reindex: true,
    dry_run: false,
};

const DRY_RUN: UpdateFieldOptions = UpdateFieldOptions {
    reindex: false,
    dry_run: true,
};

async fn new_engine(option: FieldOption) -> Engine {
    let schema = Schema::builder()
        .add_field("v", option)
        .add_text_field("body", TextOption::default())
        .build();
    Engine::new(Arc::new(MemoryStorage::new(Default::default())), schema)
        .await
        .unwrap()
}

/// An engine with 4 committed documents of `body` only, and `v` as `option`.
async fn body_only(option: FieldOption) -> Engine {
    let engine = new_engine(option).await;
    for i in 1..=4 {
        let doc = Document::builder().add_text("body", "common").build();
        engine.put_document(&format!("d{i}"), doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    engine
}

/// The classification of a dry run of the change to `new`.
async fn dry_run(engine: &Engine, new: &FieldOption) -> FieldChangeKind {
    engine
        .update_field("v", new.clone(), DRY_RUN)
        .await
        .unwrap()
        .classification
}

/// The dry run's and the applied call's classification, and whether `v`
/// stays in `pending_reindex` after a commit.
async fn change(engine: &Engine, new: FieldOption) -> (FieldChangeKind, FieldChangeKind, bool) {
    let dry = dry_run(engine, &new).await;
    let applied = engine
        .update_field("v", new, REINDEX)
        .await
        .unwrap()
        .classification;
    engine.commit().await.unwrap();
    (dry, applied, engine.schema().pending_reindex.contains("v"))
}

/// Record in `failures` when `got` is not `expected`.
fn expect(
    failures: &mut Vec<String>,
    case: &str,
    got: (FieldChangeKind, FieldChangeKind, bool),
    expected: (FieldChangeKind, FieldChangeKind, bool),
) {
    if got != expected {
        failures.push(format!(
            "{case}: (dry run, applied, recorded) = {got:?}, expected {expected:?}"
        ));
    }
}

fn hnsw(dimension: usize) -> FieldOption {
    FieldOption::Hnsw(HnswOption {
        dimension,
        ..HnswOption::default()
    })
}

fn flat(dimension: usize) -> FieldOption {
    FieldOption::Flat(FlatOption {
        dimension,
        ..FlatOption::default()
    })
}

fn multi_vector(dimension: usize) -> FieldOption {
    FieldOption::MultiVector(MultiVectorOption {
        dimension,
        ..MultiVectorOption::default()
    })
}

/// A document holding a vector of `option`'s kind and `dimension`.
fn vector_doc(option: &FieldOption, dimension: usize, seed: usize) -> Document {
    let vector: Vec<f32> = (0..dimension).map(|d| (seed + d + 1) as f32).collect();
    let builder = Document::builder().add_text("body", "common");
    match option {
        FieldOption::MultiVector(_) => builder.add_vector_array("v", vec![vector]),
        _ => builder.add_vector("v", vector),
    }
    .build()
}

/// The ids a vector search on `v` finds for `query`.
async fn vector_hits(engine: &Engine, query: Vec<f32>) -> Vec<String> {
    let request = SearchRequestBuilder::new()
        .vector_query(VectorSearchQuery::Vectors(vec![QueryVector {
            vector: Vector::new(query),
            weight: 1.0,
            fields: Some(vec!["v".to_string()]),
        }]))
        .limit(10)
        .build();
    let response = engine.search(request).await.unwrap();
    response.results.into_iter().map(|hit| hit.id).collect()
}

/// T1: a `Destructive` change of a vector field holding no vector is a
/// `Reindex` both ways and records nothing, and the field is recreated
/// under the new option: a vector of the new dimension is taken, and found.
#[tokio::test]
async fn a_vector_field_holding_no_vector_is_a_reindex() {
    let euclidean = FieldOption::Hnsw(HnswOption {
        dimension: 2,
        distance: DistanceMetric::Euclidean,
        ..HnswOption::default()
    });
    let cases = [
        ("HNSW dimension", hnsw(2), hnsw(3), 3),
        ("Flat dimension", flat(2), flat(3), 3),
        ("HNSW distance", hnsw(2), euclidean, 2),
        ("HNSW to MultiVector", hnsw(2), multi_vector(2), 2),
        ("MultiVector to HNSW", multi_vector(2), hnsw(2), 2),
        ("MultiVector dimension", multi_vector(2), multi_vector(3), 3),
    ];
    let mut failures = Vec::new();
    for (case, old, new, dimension) in cases {
        let engine = body_only(old).await;
        let got = change(&engine, new.clone()).await;
        expect(&mut failures, case, got, (Reindex, Reindex, false));

        let put = engine
            .put_document("n", vector_doc(&new, dimension, 0))
            .await;
        if let Err(e) = put {
            failures.push(format!(
                "{case}: a vector of the new option is refused: {e}"
            ));
            continue;
        }
        engine.commit().await.unwrap();
        if !matches!(new, FieldOption::MultiVector(_)) {
            let query: Vec<f32> = (0..dimension).map(|d| (d + 1) as f32).collect();
            let hits = vector_hits(&engine, query).await;
            if hits != ["n"] {
                failures.push(format!("{case}: the new vector is not found: {hits:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// T2: the same once every document holding a vector was deleted and
/// committed (R4d); a field holding vectors stays `Destructive`. The
/// deleted vectors stay in the field's segments, written under the old
/// dimension, so the change must recreate the field rather than rebuild it
/// from them.
#[tokio::test]
async fn a_vector_field_whose_vectors_were_all_deleted_is_a_reindex() {
    let mut failures = Vec::new();
    for old in [hnsw(2), multi_vector(2)] {
        let case = format!("{old:?}");
        let engine = body_only(old.clone()).await;
        for i in 1..=2 {
            engine
                .put_document(&format!("x{i}"), vector_doc(&old, 2, i))
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();
        let held = dry_run(&engine, &hnsw(3)).await;
        if held != Destructive {
            failures.push(format!("{case}: holding vectors, a dry run says {held:?}"));
        }
        for i in 1..=2 {
            engine.delete_documents(&format!("x{i}")).await.unwrap();
        }
        engine.commit().await.unwrap();
        let got = change(&engine, hnsw(3)).await;
        expect(&mut failures, &case, got, (Reindex, Reindex, false));
    }

    // Control: a field holding vectors.
    let engine = new_engine(hnsw(2)).await;
    for i in 1..=4 {
        engine
            .put_document(&format!("d{i}"), vector_doc(&hnsw(2), 2, i))
            .await
            .unwrap();
    }
    engine.commit().await.unwrap();
    let got = change(&engine, hnsw(3)).await;
    expect(
        &mut failures,
        "holding vectors",
        got,
        (Destructive, Destructive, true),
    );
    assert!(failures.is_empty(), "{failures:#?}");
}

/// T3: a dry run reads the vectors written since the last commit. A
/// document put and not committed makes the change `Destructive`; deleted
/// before the commit, whose soft delete leaves the buffered copy, it does
/// not.
#[tokio::test]
async fn a_dry_run_reads_the_vectors_written_since_the_last_commit() {
    let mut failures = Vec::new();
    for old in [hnsw(2), multi_vector(2)] {
        let case = format!("{old:?}");
        let engine = body_only(old.clone()).await;
        engine
            .put_document("x", vector_doc(&old, 2, 0))
            .await
            .unwrap();
        let buffered = dry_run(&engine, &hnsw(3)).await;
        if buffered != Destructive {
            failures.push(format!(
                "{case}: a buffered vector, a dry run says {buffered:?}"
            ));
        }
        engine.delete_documents("x").await.unwrap();
        let got = change(&engine, hnsw(3)).await;
        expect(&mut failures, &case, got, (Reindex, Reindex, false));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// T4: a change between a lexical and a vector option, by whether a live
/// document holds the field's data in the store it leaves.
#[tokio::test]
async fn a_change_of_kind_is_classified_by_the_data_of_the_store_it_leaves() {
    let mut failures = Vec::new();
    let text = |indexed: bool, stored: bool| {
        FieldOption::Text(TextOption::default().indexed(indexed).stored(stored))
    };

    // Holding nothing: a Reindex.
    let engine = body_only(text(true, false)).await;
    let got = change(&engine, hnsw(2)).await;
    expect(
        &mut failures,
        "Text holding no document to HNSW",
        got,
        (Reindex, Reindex, false),
    );

    let engine = body_only(hnsw(2)).await;
    let got = change(&engine, text(true, true)).await;
    expect(
        &mut failures,
        "HNSW holding no vector to Text",
        got,
        (Reindex, Reindex, false),
    );

    let engine = body_only(FieldOption::Integer(IntegerOption::default())).await;
    for i in 1..=2i64 {
        let doc = Document::builder()
            .add_integer("v", i)
            .add_text("body", "common")
            .build();
        engine.put_document(&format!("x{i}"), doc).await.unwrap();
    }
    engine.commit().await.unwrap();
    for i in 1..=2 {
        engine.delete_documents(&format!("x{i}")).await.unwrap();
    }
    engine.commit().await.unwrap();
    let got = change(&engine, hnsw(2)).await;
    expect(
        &mut failures,
        "Integer deleted to HNSW",
        got,
        (Reindex, Reindex, false),
    );

    // Holding data: Destructive, whether it is terms, a stored value only,
    // or vectors.
    for (case, old) in [
        ("Text indexed and stored", text(true, true)),
        ("Text indexed only", text(true, false)),
        ("Text stored only", text(false, true)),
    ] {
        let engine = new_engine(old).await;
        for i in 1..=2 {
            let doc = Document::builder()
                .add_text("v", "value")
                .add_text("body", "common")
                .build();
            engine.put_document(&format!("d{i}"), doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        let got = change(&engine, hnsw(2)).await;
        expect(&mut failures, case, got, (Destructive, Destructive, true));
    }

    // Points and a length of a numeric field indexed and not stored.
    let engine = new_engine(FieldOption::Integer(
        IntegerOption::default().indexed(true).stored(false),
    ))
    .await;
    let doc = Document::builder()
        .add_integer("v", 7)
        .add_text("body", "common")
        .build();
    engine.put_document("d", doc).await.unwrap();
    engine.commit().await.unwrap();
    let got = change(&engine, hnsw(2)).await;
    expect(
        &mut failures,
        "Integer indexed only",
        got,
        (Destructive, Destructive, true),
    );

    let engine = new_engine(hnsw(2)).await;
    engine
        .put_document("d", vector_doc(&hnsw(2), 2, 0))
        .await
        .unwrap();
    engine.commit().await.unwrap();
    let got = change(&engine, text(true, true)).await;
    expect(
        &mut failures,
        "HNSW holding a vector to Text",
        got,
        (Destructive, Destructive, true),
    );

    // A dry run reads the lexical documents written since the last commit.
    let engine = body_only(text(true, false)).await;
    let doc = Document::builder()
        .add_text("v", "value")
        .add_text("body", "common")
        .build();
    engine.put_document("x", doc).await.unwrap();
    let buffered = dry_run(&engine, &hnsw(2)).await;
    if buffered != Destructive {
        failures.push(format!(
            "an uncommitted Text value, a dry run says {buffered:?}"
        ));
    }
    engine.delete_documents("x").await.unwrap();
    let got = change(&engine, hnsw(2)).await;
    expect(
        &mut failures,
        "an uncommitted Text value deleted",
        got,
        (Reindex, Reindex, false),
    );

    assert!(failures.is_empty(), "{failures:#?}");
}

/// T5 (R5d): a lexical field that kept nothing of its values, neither
/// indexed nor stored, stays `Destructive` when it becomes a vector field,
/// with or without documents written with a value: nothing tells those
/// documents from the others. On an empty index the record leaves at the
/// commit.
#[tokio::test]
async fn a_lexical_field_that_kept_nothing_stays_destructive_as_a_vector_field() {
    let mut failures = Vec::new();
    let unkept_text = || FieldOption::Text(TextOption::default().indexed(false).stored(false));
    let unstored_bytes = || FieldOption::Bytes(BytesOption::default().stored(false));

    for (case, old, value) in [
        ("Text with values", unkept_text(), true),
        ("Text without values", unkept_text(), false),
        ("Bytes with values", unstored_bytes(), true),
    ] {
        let engine = new_engine(old.clone()).await;
        for i in 1..=2 {
            let builder = Document::builder().add_text("body", "common");
            let builder = match (&old, value) {
                (_, false) => builder,
                (FieldOption::Bytes(_), true) => builder.add_bytes("v", vec![1, 2, 3]),
                (_, true) => builder.add_text("v", "value"),
            };
            engine
                .put_document(&format!("d{i}"), builder.build())
                .await
                .unwrap();
        }
        engine.commit().await.unwrap();
        let got = change(&engine, hnsw(2)).await;
        expect(&mut failures, case, got, (Destructive, Destructive, true));
    }

    let engine = new_engine(unkept_text()).await;
    let got = change(&engine, hnsw(2)).await;
    expect(
        &mut failures,
        "an empty index",
        got,
        (Destructive, Destructive, false),
    );
    assert!(failures.is_empty(), "{failures:#?}");
}

/// T6: a call refused for want of `reindex` names T1's change a `Reindex`.
#[tokio::test]
async fn a_refused_call_names_a_change_of_a_field_holding_no_vector_a_reindex() {
    let engine = body_only(hnsw(2)).await;
    let refused = UpdateFieldOptions {
        reindex: false,
        dry_run: false,
    };
    let err = engine
        .update_field("v", hnsw(3), refused)
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("classified as Reindex"), "{err}");
}

/// T7 (with Issue #1875): only a change that discards a live document's
/// data saves the schema with the field recorded in `pending_reindex`
/// before it discards anything, still under the field's old option. A
/// change of a field holding no data saves the schema after the change
/// only, and never with the field recorded, so a crash during it leaves no
/// record of a loss that did not happen either.
#[tokio::test]
async fn only_a_change_that_discards_data_saves_the_field_recorded_first() {
    let unstored_text = || FieldOption::Text(TextOption::default().stored(false));
    let text = || FieldOption::Text(TextOption::default());
    let mut failures = Vec::new();

    for (case, from, to, value) in [
        ("Hnsw dimension, no vector", hnsw(2), hnsw(3), None),
        (
            "Text not stored to Hnsw, no value",
            unstored_text(),
            hnsw(2),
            None,
        ),
        ("Hnsw to Text, no vector", hnsw(2), text(), None),
        (
            "Hnsw dimension, a vector",
            hnsw(2),
            hnsw(3),
            Some(vector_doc(&hnsw(2), 2, 1)),
        ),
        (
            "Text not stored to Hnsw, a value",
            unstored_text(),
            hnsw(2),
            Some(
                Document::builder()
                    .add_text("body", "common")
                    .add_text("v", "value")
                    .build(),
            ),
        ),
        (
            "Hnsw to Text, a vector",
            hnsw(2),
            text(),
            Some(vector_doc(&hnsw(2), 2, 1)),
        ),
    ] {
        let saves = Arc::new(Mutex::new(Vec::<Schema>::new()));
        let hook: SchemaPersistHook = {
            let saves = Arc::clone(&saves);
            Arc::new(move |schema: &Schema| {
                saves.lock().unwrap().push(schema.clone());
                Ok(())
            })
        };
        let schema = Schema::builder()
            .add_field("v", from.clone())
            .add_text_field("body", TextOption::default())
            .build();
        let engine = Engine::builder(Arc::new(MemoryStorage::new(Default::default())), schema)
            .persist_schema_with(hook)
            .build()
            .await
            .unwrap();
        let holds = value.is_some();
        let mut docs = vec![Document::builder().add_text("body", "common").build(); 3];
        docs.extend(value);
        for (i, doc) in docs.into_iter().enumerate() {
            engine.put_document(&format!("d{i}"), doc).await.unwrap();
        }
        engine.commit().await.unwrap();
        saves.lock().unwrap().clear();

        engine.update_field("v", to.clone(), REINDEX).await.unwrap();

        let saved = saves.lock().unwrap().clone();
        let recorded: Vec<bool> = saved
            .iter()
            .map(|schema| schema.pending_reindex.contains("v"))
            .collect();
        let first_option = saved
            .first()
            .map(|schema| format!("{:?}", schema.fields["v"]));
        let fine = if holds {
            recorded.first() == Some(&true) && first_option == Some(format!("{from:?}"))
        } else {
            !recorded.is_empty() && !recorded.contains(&true)
        };
        if !fine {
            failures.push(format!(
                "{case}: saves with `v` recorded {recorded:?}, the first with `v` as \
                 {first_option:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

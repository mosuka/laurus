//! Conversion helpers between laurus domain types and protobuf (gRPC) types.
//!
//! Each sub-module handles a specific domain area:
//!
//! * [`document`] – [`laurus::Document`] <-> `proto::Document`.
//! * [`error`]    – [`laurus::LaurusError`] / [`anyhow::Error`] -> [`tonic::Status`].
//! * `json`       – readers for the optional keys of a JSON object (crate-private).
//! * [`phrase_suggest`] – [`laurus::PhraseSuggestRequest`] /
//!   [`laurus::PhraseSuggestResponse`] <-> proto types, and their JSON form, with
//!   the smoothing and the [`laurus::CollationLanguageModel`] a spell correction
//!   shares.
//! * `proto_struct` – JSON <-> `google.protobuf.Struct`, the form of an analyzer
//!   component (crate-private).
//! * [`schema`]   – [`laurus::Schema`] <-> `proto::Schema`.
//! * [`search`]   – [`laurus::SearchRequest`] / [`laurus::SearchResult`] <-> proto types.
//! * [`sort`]     – [`laurus::SortField`] and [`laurus::DistanceFrom`] <- proto types,
//!   and their JSON form.
//! * [`spell_correction`] – [`laurus::SpellCorrection`] /
//!   [`laurus::SpellCorrectionResult`] <-> proto types, and their JSON form.
//! * [`suggest`]  – [`laurus::SuggestRequest`] / [`laurus::SuggestResponse`] <-> proto
//!   types, and their JSON form.

pub mod document;
pub mod error;
pub(crate) mod json;
pub mod phrase_suggest;
pub(crate) mod proto_struct;
pub mod schema;
pub mod search;
pub mod sort;
pub mod spell_correction;
pub mod suggest;

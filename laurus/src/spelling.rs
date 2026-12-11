//! Spelling suggestions drawn from the index's own terms (Issue #598).
//!
//! [`DirectSpellChecker`] suggests corrections for a word from the terms of
//! a field, as Apache Lucene's `DirectSpellChecker` does: there is no
//! dictionary of its own to build or keep in sync. To correct the words of
//! a query and search the corrected query, see
//! [`SearchRequest::spell_correction`](crate::SearchRequest::spell_correction).

pub mod direct_spell_checker;
pub mod string_distance;

pub use direct_spell_checker::{
    DirectSpellChecker, SuggestMode, SuggestWord, SuggestWordComparator,
};
pub use string_distance::StringDistance;

//! Budgets of the caches that searches share (Issue #2105).
//!
//! [`QueryCacheLimits`] says how much heap the engine may keep taken with what
//! earlier searches read and computed.
//! [`EngineBuilder::query_cache_limits`](crate::engine::EngineBuilder::query_cache_limits)
//! sets them. They are settings of the process that opens the index, so they
//! are not part of the [`Schema`](crate::Schema).

use crate::lexical::index::inverted::reader::{
    DEFAULT_MAX_CACHE_MEMORY, DEFAULT_MAX_FILTER_CACHE_MEMORY,
};

/// Budgets of the caches that searches share, in bytes (Issue #2105).
///
/// | Budget | Default | What it bounds |
/// | --- | --- | --- |
/// | [`max_cache_memory`](Self::max_cache_memory) | 512 MiB | The posting lists and the statistics of the terms searched |
/// | [`max_filter_cache_memory`](Self::max_filter_cache_memory) | 128 MiB | The documents that filters match |
///
/// Each is a budget for the whole index, however many segments it has. None of
/// it is reserved up front, and the least recently used entries go first. `0`
/// turns the caches off.
///
/// # Examples
///
/// ```
/// use laurus::QueryCacheLimits;
///
/// let limits = QueryCacheLimits {
///     max_cache_memory: 1024 * 1024 * 1024,
///     ..QueryCacheLimits::default()
/// };
/// assert_eq!(
///     limits.max_filter_cache_memory,
///     QueryCacheLimits::DEFAULT_MAX_FILTER_CACHE_MEMORY
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryCacheLimits {
    /// The heap that the posting lists and the statistics of the terms
    /// searched may take, all segments together. See
    /// [`InvertedIndexConfig::max_cache_memory`](crate::lexical::index::config::InvertedIndexConfig::max_cache_memory)
    /// for how it is shared among them.
    ///
    /// Raise it if searches repeat more terms than fit: a list that is not
    /// cached is looked up and checked again.
    pub max_cache_memory: usize,
    /// The heap that the sets of documents that filters match may take. See
    /// [`InvertedIndexConfig::max_filter_cache_memory`](crate::lexical::index::config::InvertedIndexConfig::max_filter_cache_memory)
    /// for what a set takes.
    pub max_filter_cache_memory: usize,
}

impl QueryCacheLimits {
    /// Default for [`Self::max_cache_memory`], 512 MiB.
    pub const DEFAULT_MAX_CACHE_MEMORY: usize = DEFAULT_MAX_CACHE_MEMORY;
    /// Default for [`Self::max_filter_cache_memory`], 128 MiB.
    pub const DEFAULT_MAX_FILTER_CACHE_MEMORY: usize = DEFAULT_MAX_FILTER_CACHE_MEMORY;
}

impl Default for QueryCacheLimits {
    fn default() -> Self {
        QueryCacheLimits {
            max_cache_memory: Self::DEFAULT_MAX_CACHE_MEMORY,
            max_filter_cache_memory: Self::DEFAULT_MAX_FILTER_CACHE_MEMORY,
        }
    }
}

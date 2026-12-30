//! Node.js wrapper for the limits of the query caches.
//!
//! Exposes [`laurus::QueryCacheLimits`] to JavaScript as the
//! `QueryCacheLimits` value object (Issue #2105).

use laurus::QueryCacheLimits;
use napi::Result;
use napi_derive::napi;

use crate::convert::byte_count_param;

// ---------------------------------------------------------------------------
// QueryCacheLimits
// ---------------------------------------------------------------------------

/// Memory that an index may keep taken with what earlier searches read and
/// computed.
///
/// Both limits are in bytes, for the whole index, and `0` turns the caches
/// off. They are settings of the process, not of the index: they are not
/// stored in it.
///
/// Pass it to
/// `Index.create(path, schema, walSyncPolicy, commitPolicy, queryCacheLimits)`.
///
/// ## Example
///
/// ```javascript
/// const { Index, QueryCacheLimits } = require("laurus-nodejs");
///
/// // Up to 1 GiB of posting lists and term statistics (default: 512 MiB).
/// const limits = new QueryCacheLimits(1024 * 1024 * 1024);
///
/// const index = await Index.create("./idx", undefined, undefined, undefined, limits);
/// ```
#[napi(js_name = "QueryCacheLimits")]
#[derive(Clone, Copy)]
pub struct JsQueryCacheLimits {
    /// The wrapped Laurus limits.
    pub(crate) inner: QueryCacheLimits,
}

#[napi]
impl JsQueryCacheLimits {
    /// Create the limits. An omitted one keeps its default.
    ///
    /// # Arguments
    ///
    /// * `max_cache_memory` - Bytes that the posting lists and the statistics
    ///   of the terms searched may take, all segments together. `0` turns
    ///   these caches off. Defaults to 512 MiB.
    /// * `max_filter_cache_memory` - Bytes that the documents matched by
    ///   filters may take. `0` turns this cache off. Defaults to 128 MiB.
    ///
    /// # Errors
    ///
    /// Throws an `InvalidArg` error if an argument is not an integer from 0
    /// to `Number.MAX_SAFE_INTEGER`.
    #[napi(constructor)]
    pub fn new(
        max_cache_memory: Option<f64>,
        max_filter_cache_memory: Option<f64>,
    ) -> Result<Self> {
        const CONTEXT: &str = "QueryCacheLimits";
        let default = QueryCacheLimits::default();
        Ok(Self {
            inner: QueryCacheLimits {
                max_cache_memory: max_cache_memory
                    .map(|v| byte_count_param(CONTEXT, "maxCacheMemory", v))
                    .transpose()?
                    .unwrap_or(default.max_cache_memory),
                max_filter_cache_memory: max_filter_cache_memory
                    .map(|v| byte_count_param(CONTEXT, "maxFilterCacheMemory", v))
                    .transpose()?
                    .unwrap_or(default.max_filter_cache_memory),
            },
        })
    }

    /// Bytes that the posting lists and the statistics of the terms searched
    /// may take.
    #[napi(getter)]
    pub fn max_cache_memory(&self) -> f64 {
        self.inner.max_cache_memory as f64
    }

    /// Bytes that the documents matched by filters may take.
    #[napi(getter)]
    pub fn max_filter_cache_memory(&self) -> f64 {
        self.inner.max_filter_cache_memory as f64
    }
}

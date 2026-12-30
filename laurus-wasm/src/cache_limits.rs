//! WASM wrapper for the Laurus [`QueryCacheLimits`] value object (Issue #2105).
//!
//! Exposes the limits of the query caches to JavaScript, to be passed when
//! constructing an [`crate::index::WasmIndex`].

use laurus::QueryCacheLimits;
use wasm_bindgen::prelude::*;

use crate::convert::optional_unsigned_param;

/// Memory that an [`crate::index::WasmIndex`] may keep taken with what earlier
/// searches read and computed.
///
/// Both limits are in bytes, for the whole index, and `0` turns the caches
/// off. They are settings of the page, not of the index: they are not stored
/// in it.
///
/// ```javascript
/// import { Index, QueryCacheLimits } from "laurus-wasm";
///
/// // Up to 64 MiB of posting lists and term statistics (default: 512 MiB),
/// // and up to 16 MiB of filter results (default: 128 MiB).
/// const limits = new QueryCacheLimits(64 * 1024 * 1024, 16 * 1024 * 1024);
///
/// const index = await Index.create(schema, undefined, undefined, limits);
/// ```
#[wasm_bindgen(js_name = "QueryCacheLimits")]
#[derive(Clone, Copy)]
pub struct WasmQueryCacheLimits {
    /// The wrapped core limits passed to `EngineBuilder`.
    pub(crate) inner: QueryCacheLimits,
}

#[wasm_bindgen(js_class = "QueryCacheLimits")]
impl WasmQueryCacheLimits {
    /// A copy for `Index.create` and `Index.open`, which leave the caller's
    /// object as it is (Issue #2115).
    #[wasm_bindgen(js_name = "__copy", skip_typescript)]
    pub fn copy(&self) -> WasmQueryCacheLimits {
        *self
    }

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
    /// Throws if an argument is not an integer from 0 to 4294967295, which is
    /// all the memory that WebAssembly can address.
    #[wasm_bindgen(constructor)]
    pub fn new(
        max_cache_memory: Option<f64>,
        max_filter_cache_memory: Option<f64>,
    ) -> Result<WasmQueryCacheLimits, JsValue> {
        const CONTEXT: &str = "QueryCacheLimits";
        let default = QueryCacheLimits::default();
        let max_cache_memory =
            optional_unsigned_param(CONTEXT, "maxCacheMemory", max_cache_memory)?;
        let max_filter_cache_memory =
            optional_unsigned_param(CONTEXT, "maxFilterCacheMemory", max_filter_cache_memory)?;
        Ok(WasmQueryCacheLimits {
            inner: QueryCacheLimits {
                max_cache_memory: max_cache_memory.map_or(default.max_cache_memory, |v| v as usize),
                max_filter_cache_memory: max_filter_cache_memory
                    .map_or(default.max_filter_cache_memory, |v| v as usize),
            },
        })
    }

    /// Bytes that the posting lists and the statistics of the terms searched
    /// may take.
    #[wasm_bindgen(getter, js_name = "maxCacheMemory")]
    pub fn max_cache_memory(&self) -> f64 {
        self.inner.max_cache_memory as f64
    }

    /// Bytes that the documents matched by filters may take.
    #[wasm_bindgen(getter, js_name = "maxFilterCacheMemory")]
    pub fn max_filter_cache_memory(&self) -> f64 {
        self.inner.max_filter_cache_memory as f64
    }
}

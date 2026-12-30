//! Ruby wrapper for the Laurus [`laurus::QueryCacheLimits`] value object
//! (Issue #2105).
//!
//! The resulting value object is passed to
//! `Laurus::Index.new(query_cache_limits: ...)`.

use laurus::QueryCacheLimits;
use magnus::prelude::*;
use magnus::scan_args::{get_kwargs, scan_args};
use magnus::{Error, Integer, RHash, RModule, Ruby, Value};

// ---------------------------------------------------------------------------
// QueryCacheLimits
// ---------------------------------------------------------------------------

/// Ruby value object wrapping a [`laurus::QueryCacheLimits`]: the memory that
/// an index may keep taken with what earlier searches read and computed.
///
/// Both limits are in bytes, for the whole index, and `0` turns the caches
/// off. They are settings of the process, not of the index: they are not
/// stored in it.
///
/// # Examples
///
/// ```ruby
/// require "laurus"
///
/// # Up to 1 GiB of posting lists and term statistics (default: 512 MiB).
/// limits = Laurus::QueryCacheLimits.new(max_cache_memory: 1024 * 1024 * 1024)
///
/// index = Laurus::Index.new(query_cache_limits: limits)
/// ```
#[magnus::wrap(class = "Laurus::QueryCacheLimits")]
pub struct RbQueryCacheLimits {
    /// The wrapped core limits, forwarded verbatim to the engine builder.
    pub inner: QueryCacheLimits,
}

impl RbQueryCacheLimits {
    /// Create the limits. An omitted or `nil` one keeps its default.
    ///
    /// # Arguments
    ///
    /// * `args` - Keyword arguments (all optional):
    ///   - `max_cache_memory:` (Integer): Bytes that the posting lists and
    ///     the statistics of the terms searched may take, all segments
    ///     together. `0` turns these caches off. Defaults to 512 MiB.
    ///   - `max_filter_cache_memory:` (Integer): Bytes that the documents
    ///     matched by filters may take. `0` turns this cache off. Defaults to
    ///     128 MiB.
    ///
    /// # Errors
    ///
    /// Raises `RangeError` for a negative number, `TypeError` for a value that
    /// is not an Integer and `ArgumentError` for an unknown keyword.
    fn new(ruby: &Ruby, args: &[Value]) -> Result<Self, Error> {
        let args = scan_args::<(), (), (), (), RHash, ()>(args)?;
        // `Option<Option<_>>`: an explicit `nil` is the same as leaving the
        // keyword out (Issue #1616).
        let kwargs = get_kwargs::<_, (), (Option<Option<Value>>, Option<Option<Value>>), ()>(
            args.keywords,
            &[],
            &["max_cache_memory", "max_filter_cache_memory"],
        )?;
        let (max_cache_memory, max_filter_cache_memory) = kwargs.optional;
        let default = QueryCacheLimits::default();
        Ok(Self {
            inner: QueryCacheLimits {
                max_cache_memory: max_cache_memory
                    .flatten()
                    .map(|v| byte_count(ruby, v, "max_cache_memory"))
                    .transpose()?
                    .unwrap_or(default.max_cache_memory),
                max_filter_cache_memory: max_filter_cache_memory
                    .flatten()
                    .map(|v| byte_count(ruby, v, "max_filter_cache_memory"))
                    .transpose()?
                    .unwrap_or(default.max_filter_cache_memory),
            },
        })
    }

    /// Bytes that the posting lists and the statistics of the terms searched
    /// may take.
    fn max_cache_memory(&self) -> usize {
        self.inner.max_cache_memory
    }

    /// Bytes that the documents matched by filters may take.
    fn max_filter_cache_memory(&self) -> usize {
        self.inner.max_filter_cache_memory
    }

    /// Human-readable representation for `inspect` / `to_s`.
    fn inspect(&self) -> String {
        format!(
            "QueryCacheLimits(max_cache_memory={}, max_filter_cache_memory={})",
            self.inner.max_cache_memory, self.inner.max_filter_cache_memory
        )
    }
}

/// Read the limit named `name`, an Integer.
///
/// Reading it as a `usize` would cut a Float down to an integer, so that
/// `0.5` would turn the caches off.
///
/// # Errors
///
/// Raises `RangeError` for an Integer that is not a number of bytes, and
/// `TypeError` for a value of another class.
fn byte_count(ruby: &Ruby, value: Value, name: &str) -> Result<usize, Error> {
    let message = || {
        format!(
            "QueryCacheLimits: {name} must be an Integer from 0 to {}, got {}",
            usize::MAX,
            value.inspect()
        )
    };
    match Integer::from_value(value) {
        Some(integer) => integer
            .to_usize()
            .map_err(|_| Error::new(ruby.exception_range_error(), message())),
        None => Err(Error::new(ruby.exception_type_error(), message())),
    }
}

// ---------------------------------------------------------------------------
// Class registration
// ---------------------------------------------------------------------------

/// Register the `Laurus::QueryCacheLimits` class and its methods.
///
/// # Arguments
///
/// * `ruby` - Ruby interpreter handle.
/// * `module` - The `Laurus` module.
pub fn define(ruby: &Ruby, module: &RModule) -> Result<(), Error> {
    let class = module.define_class("QueryCacheLimits", ruby.class_object())?;
    class.define_singleton_method("new", magnus::function!(RbQueryCacheLimits::new, -1))?;
    class.define_method(
        "max_cache_memory",
        magnus::method!(RbQueryCacheLimits::max_cache_memory, 0),
    )?;
    class.define_method(
        "max_filter_cache_memory",
        magnus::method!(RbQueryCacheLimits::max_filter_cache_memory, 0),
    )?;
    class.define_method("inspect", magnus::method!(RbQueryCacheLimits::inspect, 0))?;
    class.define_method("to_s", magnus::method!(RbQueryCacheLimits::inspect, 0))?;
    Ok(())
}

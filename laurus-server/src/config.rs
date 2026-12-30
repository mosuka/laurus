//! Server configuration types deserialized from a TOML file.
//!
//! The top-level [`Config`] struct contains sections for the gRPC/HTTP server
//! and for index storage, with its WAL and auto-commit settings, the limits
//! on one search or suggest request and those of the memory that the caches
//! of searches take. All sections have sensible defaults so that a minimal
//! (or even empty) TOML file produces a working configuration. Every section
//! accepts only the keys its type declares: an unknown key is an error, not
//! dropped (Issue #1708). The file does not set the index directory:
//! `laurus serve` sets [`IndexConfig::data_dir`] from its `--index-dir`
//! option, and a `data_dir` key in the file is an error (Issue #1718).

use anyhow::Context;
use laurus::{
    CommitPolicy, DEFAULT_GROUP_MAX_BYTES, DEFAULT_GROUP_MAX_RECORDS, EngineBuilder,
    QueryCacheLimits, QueryLimits, WalSyncPolicy,
};
use serde::Deserialize;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Default for [`ServerConfig::max_result_window`], matching Elasticsearch's
/// `index.max_result_window`.
pub const DEFAULT_MAX_RESULT_WINDOW: NonZeroUsize = NonZeroUsize::new(10_000).unwrap();

/// Default for [`ServerConfig::search_timeout_ms`]: 30 seconds (Issue
/// #1965).
pub const DEFAULT_SEARCH_TIMEOUT_MS: u64 = 30_000;

/// Top-level configuration loaded from a TOML file.
#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Network settings for the gRPC server and the optional HTTP gateway.
    #[serde(default)]
    pub server: ServerConfig,
    /// Index settings: WAL durability and auto-commit, and the data directory,
    /// which the file does not set.
    #[serde(default)]
    pub index: IndexConfig,
}

/// Server network configuration.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    /// Listen address for the gRPC server.
    #[serde(default = "default_host")]
    pub host: String,
    /// Listen port for the gRPC server.
    #[serde(default = "default_port")]
    pub port: u16,
    /// Listen port for the HTTP Gateway. The Gateway is started only when this is set.
    #[serde(default)]
    pub http_port: Option<u16>,
    /// Largest `offset + limit` a search may request (Issue #1367). Larger
    /// requests are rejected with `INVALID_ARGUMENT` (HTTP 400). Must be at
    /// least 1.
    #[serde(default = "default_max_result_window")]
    pub max_result_window: NonZeroUsize,
    /// The time limit of one `Search`, `SearchStream`, `SearchBatch` or
    /// `Suggest` call, in milliseconds, from when the server starts it
    /// (Issue #1965). A call that runs past it stops, frees the index, and
    /// fails with `DEADLINE_EXCEEDED` (HTTP 504). A client's shorter
    /// deadline (`grpc-timeout`) also stops it. `0` sets no limit.
    #[serde(default = "default_search_timeout_ms")]
    pub search_timeout_ms: u64,
}

impl ServerConfig {
    /// [`Self::search_timeout_ms`] as a [`Duration`], `None` for `0`.
    pub fn search_timeout(&self) -> Option<Duration> {
        (self.search_timeout_ms > 0).then(|| Duration::from_millis(self.search_timeout_ms))
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            http_port: None,
            max_result_window: default_max_result_window(),
            search_timeout_ms: default_search_timeout_ms(),
        }
    }
}

/// Index storage settings.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexConfig {
    /// Filesystem path where the index data (schema and store) is persisted.
    /// Defaults to `"./laurus_data"`.
    ///
    /// The config file does not set it: `laurus serve` fills it from its
    /// `--index-dir` option (`LAURUS_INDEX_DIR`, default `./laurus_index`), as
    /// every `laurus` command names its index, and a library caller sets it
    /// before [`crate::server::run`]. A `data_dir` key in the file is an
    /// error that says so (Issue #1718); `laurus serve` used to accept the key
    /// and ignore it.
    #[serde(default = "default_data_dir", deserialize_with = "reject_data_dir")]
    pub data_dir: PathBuf,
    /// Write-ahead log durability settings. Defaults to per-record fsync.
    #[serde(default)]
    pub wal: WalConfig,
    /// Auto-commit settings. Defaults to manual (caller/server-driven commits).
    #[serde(default)]
    pub commit: CommitConfig,
    /// Limits on the shape of one search or suggest request (Issue #1965).
    /// Defaults to the engine's, [`laurus::QueryLimits::default`].
    #[serde(default)]
    pub query_limits: QueryLimitsConfig,
    /// Limits of the memory that the caches of searches take (Issue #2105).
    /// Defaults to the engine's, [`laurus::QueryCacheLimits::default`].
    #[serde(default)]
    pub query_cache: QueryCacheConfig,
}

impl IndexConfig {
    /// The settings that every engine of the server is built with.
    pub fn engine_options(&self) -> EngineOptions {
        EngineOptions {
            wal_policy: self.wal.to_policy(),
            commit_policy: self.commit.to_policy(),
            query_limits: self.query_limits.to_limits(),
            query_cache_limits: self.query_cache.to_limits(),
        }
    }
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            data_dir: default_data_dir(),
            wal: WalConfig::default(),
            commit: CommitConfig::default(),
            query_limits: QueryLimitsConfig::default(),
            query_cache: QueryCacheConfig::default(),
        }
    }
}

/// The settings of the server that every [`laurus::Engine`] it builds takes,
/// for the index opened at startup as for one created later (Issue #2105).
///
/// They are settings of the process and not of the index, so `schema.toml`
/// does not hold them. [`IndexConfig::engine_options`] reads them from the
/// configuration. The default is the engine's own for each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EngineOptions {
    /// When WAL appends are synced.
    pub wal_policy: WalSyncPolicy,
    /// When the engine commits on its own.
    pub commit_policy: CommitPolicy,
    /// Limits on one search or suggest request (Issue #1965).
    pub query_limits: QueryLimits,
    /// The memory that the caches of searches may take (Issue #2105).
    pub query_cache_limits: QueryCacheLimits,
}

impl EngineOptions {
    /// Sets the options on `builder`.
    pub(crate) fn apply(self, builder: EngineBuilder) -> EngineBuilder {
        // Named one by one, so that an option added later is not forgotten.
        let EngineOptions {
            wal_policy,
            commit_policy,
            query_limits,
            query_cache_limits,
        } = self;
        builder
            .wal_sync_policy(wal_policy)
            .commit_policy(commit_policy)
            .query_limits(query_limits)
            .query_cache_limits(query_cache_limits)
    }
}

/// Limits on the shape of one search or suggest request (Issue #1965),
/// which the engine checks before any work starts: a request past one gets
/// `INVALID_ARGUMENT` (HTTP 400) naming it. An unset key keeps the
/// engine's default; every key must be at least 1.
#[derive(Debug, Clone, Copy, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct QueryLimitsConfig {
    /// The leaf clauses a query and its filter may have together. Defaults
    /// to [`laurus::QueryLimits::DEFAULT_MAX_CLAUSE_COUNT`] (1024).
    #[serde(default)]
    pub max_clause_count: Option<NonZeroUsize>,
    /// How deep a query's compound queries, and a query string's groups,
    /// may nest. Defaults to
    /// [`laurus::QueryLimits::DEFAULT_MAX_NESTED_DEPTH`] (30). A value above
    /// [`laurus::QueryLimits::MAX_NESTED_DEPTH_CEILING`] (256) is an error:
    /// the engine would not honor it for a query string, whose groups the
    /// parser recurses into.
    #[serde(default, deserialize_with = "nested_depth_within_the_ceiling")]
    pub max_nested_depth: Option<NonZeroUsize>,
    /// The tokens a suggest request's text may analyze to. Defaults to
    /// [`laurus::QueryLimits::DEFAULT_MAX_SUGGEST_TOKENS`] (1000).
    #[serde(default)]
    pub max_suggest_tokens: Option<NonZeroUsize>,
    /// The most collations a search's spell correction may ask to try
    /// (Issue #1991), each of which can be a search of its own. Defaults to
    /// [`laurus::QueryLimits::DEFAULT_MAX_COLLATION_TRIES`] (100).
    #[serde(default)]
    pub max_collation_tries: Option<NonZeroUsize>,
}

/// Reads [`QueryLimitsConfig::max_nested_depth`], which must not be above
/// [`QueryLimits::MAX_NESTED_DEPTH_CEILING`] (Issue #1965).
fn nested_depth_within_the_ceiling<'de, D>(
    deserializer: D,
) -> Result<Option<NonZeroUsize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let depth = NonZeroUsize::deserialize(deserializer)?;
    if depth > QueryLimits::MAX_NESTED_DEPTH_CEILING {
        return Err(serde::de::Error::custom(format!(
            "max_nested_depth is {depth}, more than {}, the deepest a query string's groups \
             may nest",
            QueryLimits::MAX_NESTED_DEPTH_CEILING
        )));
    }
    Ok(Some(depth))
}

impl QueryLimitsConfig {
    /// Convert this configuration into a [`laurus::QueryLimits`].
    ///
    /// # Returns
    ///
    /// The engine's default limits, with each key that is set in place of
    /// its default.
    pub fn to_limits(&self) -> QueryLimits {
        let defaults = QueryLimits::default();
        QueryLimits {
            max_clause_count: self.max_clause_count.unwrap_or(defaults.max_clause_count),
            max_nested_depth: self.max_nested_depth.unwrap_or(defaults.max_nested_depth),
            max_suggest_tokens: self
                .max_suggest_tokens
                .unwrap_or(defaults.max_suggest_tokens),
            max_collation_tries: self
                .max_collation_tries
                .unwrap_or(defaults.max_collation_tries),
        }
    }
}

/// Limits of the memory that the caches of searches take, in bytes (Issue
/// #2105). Each is a limit for the whole index, however many segments it
/// has. An unset key keeps the engine's default, and `0` turns the caches
/// off.
#[derive(Debug, Clone, Copy, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct QueryCacheConfig {
    /// The heap that the posting lists and the statistics of the terms
    /// searched may take. Defaults to
    /// [`laurus::QueryCacheLimits::DEFAULT_MAX_CACHE_MEMORY`] (512 MiB).
    #[serde(default)]
    pub max_cache_memory: Option<usize>,
    /// The heap that the sets of documents that filters match may take.
    /// Defaults to
    /// [`laurus::QueryCacheLimits::DEFAULT_MAX_FILTER_CACHE_MEMORY`]
    /// (128 MiB).
    #[serde(default)]
    pub max_filter_cache_memory: Option<usize>,
}

impl QueryCacheConfig {
    /// Convert this configuration into a [`laurus::QueryCacheLimits`].
    ///
    /// # Returns
    ///
    /// The engine's default limits, with each key that is set in place of
    /// its default.
    pub fn to_limits(&self) -> QueryCacheLimits {
        let defaults = QueryCacheLimits::default();
        QueryCacheLimits {
            max_cache_memory: self.max_cache_memory.unwrap_or(defaults.max_cache_memory),
            max_filter_cache_memory: self
                .max_filter_cache_memory
                .unwrap_or(defaults.max_filter_cache_memory),
        }
    }
}

/// The WAL sync policy selector deserialized from the config file.
///
/// Mirrors the variants of [`laurus::WalSyncPolicy`] without their parameters;
/// the [`WalConfig`] group thresholds are applied when the policy is
/// [`SyncPolicyKind::Group`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SyncPolicyKind {
    /// Fsync after every record (default); maps to [`WalSyncPolicy::PerRecord`].
    #[default]
    PerRecord,
    /// Batch fsyncs; maps to [`WalSyncPolicy::Group`] with the [`WalConfig`]
    /// thresholds.
    Group,
}

/// Write-ahead log durability configuration.
///
/// Selects the [`laurus::WalSyncPolicy`] used for the index. The default is
/// [`SyncPolicyKind::PerRecord`], preserving per-record durability. When
/// `sync_policy = "group"`, the optional `group_*` thresholds tune the batch;
/// unset thresholds fall back to [`laurus::DEFAULT_GROUP_MAX_RECORDS`] /
/// [`laurus::DEFAULT_GROUP_MAX_BYTES`].
#[derive(Debug, Clone, Copy, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct WalConfig {
    /// Which durability policy to use. Defaults to `per_record`.
    #[serde(default)]
    pub sync_policy: SyncPolicyKind,
    /// Flush once this many records accumulate (group policy only). Falls back
    /// to [`laurus::DEFAULT_GROUP_MAX_RECORDS`] when unset.
    #[serde(default)]
    pub group_max_records: Option<usize>,
    /// Flush once this many bytes accumulate (group policy only). Falls back to
    /// [`laurus::DEFAULT_GROUP_MAX_BYTES`] when unset.
    #[serde(default)]
    pub group_max_bytes: Option<usize>,
    /// Periodic flush interval in milliseconds (group policy only). When unset
    /// no background timer runs, and durability is left to the thresholds.
    /// `0` runs no timer either, but syncs every append (Issue #1504). A
    /// non-zero interval is honored on native targets only.
    #[serde(default)]
    pub group_max_interval_ms: Option<u64>,
}

impl WalConfig {
    /// Convert this configuration into a [`laurus::WalSyncPolicy`].
    ///
    /// # Returns
    ///
    /// [`WalSyncPolicy::PerRecord`] when `sync_policy` is `per_record`, or
    /// [`WalSyncPolicy::Group`] with the configured thresholds (defaults applied
    /// for unset values) when `sync_policy` is `group`.
    pub fn to_policy(&self) -> WalSyncPolicy {
        match self.sync_policy {
            SyncPolicyKind::PerRecord => WalSyncPolicy::PerRecord,
            SyncPolicyKind::Group => WalSyncPolicy::Group {
                max_records: self.group_max_records.unwrap_or(DEFAULT_GROUP_MAX_RECORDS),
                max_bytes: self.group_max_bytes.unwrap_or(DEFAULT_GROUP_MAX_BYTES),
                max_interval: self.group_max_interval_ms.map(Duration::from_millis),
            },
        }
    }
}

/// The auto-commit policy selector deserialized from the config file.
///
/// Mirrors the variants of [`laurus::CommitPolicy`] without their parameters;
/// the [`CommitConfig::every_docs`] threshold is applied when the policy is
/// [`CommitPolicyKind::EveryDocs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CommitPolicyKind {
    /// Never auto-commit (default); maps to [`CommitPolicy::Manual`].
    #[default]
    Manual,
    /// Commit every `every_docs` applied documents; maps to
    /// [`CommitPolicy::EveryDocs`].
    EveryDocs,
    /// Auto-commit at least every `interval_ms` milliseconds via a background
    /// timer; maps to [`CommitPolicy::Interval`] (Issue #892). An unset or `0`
    /// `interval_ms` disables auto-commit (Issue #1504). Native-only: on
    /// `wasm32` the engine never starts the timer, so this is a no-op there.
    Interval,
}

/// Auto-commit configuration.
///
/// Selects the [`laurus::CommitPolicy`] used for the index. The default is
/// [`CommitPolicyKind::Manual`], preserving caller-driven commits. When
/// `policy = "every_docs"`, the optional `every_docs` threshold sets the
/// document count between commits; an unset (or `0`) threshold disables
/// auto-commit, matching [`CommitPolicy::EveryDocs`]`(0)`. When
/// `policy = "interval"`, the optional `interval_ms` threshold sets the
/// background auto-commit interval in milliseconds; an unset (or `0`)
/// interval disables the timer, matching [`CommitPolicy::Interval`]`(0)`.
#[derive(Debug, Clone, Copy, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct CommitConfig {
    /// Which auto-commit policy to use. Defaults to `manual`.
    #[serde(default)]
    pub policy: CommitPolicyKind,
    /// Commit after this many applied documents (`every_docs` policy only).
    /// Unset (or `0`) disables auto-commit.
    #[serde(default)]
    pub every_docs: Option<usize>,
    /// Auto-commit interval in milliseconds (`interval` policy only). Unset
    /// (or `0`) disables the timer, matching [`CommitPolicy::Interval`]`(0)`.
    #[serde(default)]
    pub interval_ms: Option<u64>,
}

impl CommitConfig {
    /// Convert this configuration into a [`laurus::CommitPolicy`].
    ///
    /// # Returns
    ///
    /// [`CommitPolicy::Manual`] when `policy` is `manual`,
    /// [`CommitPolicy::EveryDocs`] with the configured threshold (`0` when
    /// unset, which the engine treats as disabled) when `policy` is
    /// `every_docs`, or [`CommitPolicy::Interval`] with the configured
    /// millisecond interval (`0` when unset, which the engine treats as
    /// disabled) when `policy` is `interval`.
    pub fn to_policy(&self) -> CommitPolicy {
        match self.policy {
            CommitPolicyKind::Manual => CommitPolicy::Manual,
            CommitPolicyKind::EveryDocs => CommitPolicy::EveryDocs(self.every_docs.unwrap_or(0)),
            CommitPolicyKind::Interval => {
                CommitPolicy::Interval(Duration::from_millis(self.interval_ms.unwrap_or(0)))
            }
        }
    }
}

fn default_host() -> String {
    "0.0.0.0".to_string()
}

fn default_port() -> u16 {
    50051
}

fn default_max_result_window() -> NonZeroUsize {
    DEFAULT_MAX_RESULT_WINDOW
}

fn default_search_timeout_ms() -> u64 {
    DEFAULT_SEARCH_TIMEOUT_MS
}

fn default_data_dir() -> PathBuf {
    PathBuf::from("./laurus_data")
}

/// Reads [`IndexConfig::data_dir`] from the config file, where the key is
/// an error: the file does not set the index directory, and the message says
/// what does (Issue #1718). Without the key, the field's default applies.
fn reject_data_dir<'de, D>(_deserializer: D) -> Result<PathBuf, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Err(serde::de::Error::custom(
        "the index directory is not read from the config file: `laurus serve` takes it from \
         `--index-dir` or `LAURUS_INDEX_DIR` (default `./laurus_index`)",
    ))
}

impl Config {
    /// Load configuration from a TOML file.
    ///
    /// Every table accepts only the keys its type declares, so a misspelled
    /// key (`prot` under `[server]`) or a table the config does not have
    /// (`[log]`) is an error instead of leaving the setting at its default
    /// (Issue #1708). A `data_dir` key under `[index]` is an error too: the
    /// file does not set the index directory (Issue #1718).
    ///
    /// # Arguments
    ///
    /// * `path` - Filesystem path to the TOML configuration file.
    ///
    /// # Returns
    ///
    /// A fully populated [`Config`] instance with defaults applied for any
    /// missing sections or fields.
    ///
    /// # Errors
    ///
    /// Returns an error naming `path` if the file cannot be read, or if its
    /// content is not a valid configuration: invalid TOML, a value of the
    /// wrong type, or an unknown key. The source of the error is the I/O
    /// error, or the TOML error, which gives the line and the key.
    pub fn from_file(path: &Path) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config file: {}", path.display()))?;
        toml::from_str(&content)
            .with_context(|| format!("Failed to parse config file: {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_wal_policy_is_per_record() {
        // An empty config (no [index.wal] section) must keep per-record fsync.
        let config: Config = toml::from_str("").unwrap();
        assert_eq!(config.index.wal.sync_policy, SyncPolicyKind::PerRecord);
        assert_eq!(config.index.wal.to_policy(), WalSyncPolicy::PerRecord);
    }

    #[test]
    fn group_policy_uses_defaults_when_thresholds_omitted() {
        let toml = r#"
            [index.wal]
            sync_policy = "group"
        "#;
        let config: Config = toml::from_str(toml).unwrap();
        assert_eq!(config.index.wal.sync_policy, SyncPolicyKind::Group);
        assert_eq!(
            config.index.wal.to_policy(),
            WalSyncPolicy::Group {
                max_records: DEFAULT_GROUP_MAX_RECORDS,
                max_bytes: DEFAULT_GROUP_MAX_BYTES,
                max_interval: None,
            }
        );
    }

    #[test]
    fn group_policy_honors_explicit_thresholds_and_interval() {
        let toml = r#"
            [index.wal]
            sync_policy = "group"
            group_max_records = 256
            group_max_bytes = 4096
            group_max_interval_ms = 500
        "#;
        let config: Config = toml::from_str(toml).unwrap();
        assert_eq!(
            config.index.wal.to_policy(),
            WalSyncPolicy::Group {
                max_records: 256,
                max_bytes: 4096,
                max_interval: Some(Duration::from_millis(500)),
            }
        );
    }

    #[test]
    fn default_commit_policy_is_manual() {
        // An empty config (no [index.commit] section) must keep manual commits.
        let config: Config = toml::from_str("").unwrap();
        assert_eq!(config.index.commit.policy, CommitPolicyKind::Manual);
        assert_eq!(config.index.commit.to_policy(), CommitPolicy::Manual);
    }

    #[test]
    fn every_docs_policy_maps_threshold() {
        let toml = r#"
            [index.commit]
            policy = "every_docs"
            every_docs = 1000
        "#;
        let config: Config = toml::from_str(toml).unwrap();
        assert_eq!(config.index.commit.policy, CommitPolicyKind::EveryDocs);
        assert_eq!(
            config.index.commit.to_policy(),
            CommitPolicy::EveryDocs(1000)
        );
    }

    #[test]
    fn every_docs_policy_defaults_threshold_to_zero_when_omitted() {
        // policy = "every_docs" without a threshold maps to EveryDocs(0), which
        // the engine treats as disabled (equivalent to Manual).
        let toml = r#"
            [index.commit]
            policy = "every_docs"
        "#;
        let config: Config = toml::from_str(toml).unwrap();
        assert_eq!(config.index.commit.to_policy(), CommitPolicy::EveryDocs(0));
    }

    #[test]
    fn interval_policy_maps_duration() {
        let toml = r#"
            [index.commit]
            policy = "interval"
            interval_ms = 500
        "#;
        let config: Config = toml::from_str(toml).unwrap();
        assert_eq!(config.index.commit.policy, CommitPolicyKind::Interval);
        assert_eq!(
            config.index.commit.to_policy(),
            CommitPolicy::Interval(Duration::from_millis(500))
        );
    }

    #[test]
    fn interval_policy_defaults_interval_to_zero_when_omitted() {
        // policy = "interval" without interval_ms maps to Interval(0), which
        // the engine treats as disabled (Issue #1504).
        let toml = r#"
            [index.commit]
            policy = "interval"
        "#;
        let config: Config = toml::from_str(toml).unwrap();
        assert_eq!(
            config.index.commit.to_policy(),
            CommitPolicy::Interval(Duration::ZERO)
        );
    }

    #[test]
    fn group_zero_max_interval_ms_starts_no_timer() {
        // group_max_interval_ms = 0 runs no flush timer; the engine syncs
        // every append instead (Issue #1504).
        let toml = r#"
            [index.wal]
            sync_policy = "group"
            group_max_interval_ms = 0
        "#;
        let config: Config = toml::from_str(toml).unwrap();
        assert_eq!(config.index.wal.to_policy().flush_interval(), None);
    }

    #[test]
    fn max_result_window_defaults_to_10000_and_reads_toml() {
        let empty: Config = toml::from_str("").unwrap();
        assert_eq!(empty.server.max_result_window.get(), 10_000);
        assert_eq!(
            ServerConfig::default().max_result_window,
            DEFAULT_MAX_RESULT_WINDOW
        );

        let set: Config = toml::from_str("[server]\nmax_result_window = 50000").unwrap();
        assert_eq!(set.server.max_result_window.get(), 50_000);
    }

    /// Issue #1965: 30 seconds unless set; `0` sets none.
    #[test]
    fn search_timeout_defaults_to_30_seconds_and_0_sets_none() {
        let empty: Config = toml::from_str("").unwrap();
        assert_eq!(empty.server.search_timeout_ms, DEFAULT_SEARCH_TIMEOUT_MS);
        assert_eq!(empty.server.search_timeout(), Some(Duration::from_secs(30)));
        assert_eq!(ServerConfig::default().search_timeout_ms, 30_000);

        let set: Config = toml::from_str("[server]\nsearch_timeout_ms = 250").unwrap();
        assert_eq!(
            set.server.search_timeout(),
            Some(Duration::from_millis(250))
        );
        let none: Config = toml::from_str("[server]\nsearch_timeout_ms = 0").unwrap();
        assert_eq!(none.server.search_timeout(), None);
    }

    #[test]
    fn max_result_window_rejects_zero() {
        let err = toml::from_str::<Config>("[server]\nmax_result_window = 0").unwrap_err();
        assert!(err.to_string().contains("max_result_window"), "{err}");
    }

    /// Issue #1965: unset keys keep the engine's defaults, and set ones
    /// replace them one by one.
    #[test]
    fn query_limits_default_to_the_engines_and_take_each_key() {
        let empty: Config = toml::from_str("").unwrap();
        assert_eq!(empty.index.query_limits.to_limits(), QueryLimits::default());

        let one: Config = toml::from_str("[index.query_limits]\nmax_clause_count = 4096").unwrap();
        assert_eq!(
            one.index.query_limits.to_limits(),
            QueryLimits {
                max_clause_count: NonZeroUsize::new(4096).unwrap(),
                ..QueryLimits::default()
            }
        );

        let all: Config = toml::from_str(
            "[index.query_limits]\nmax_clause_count = 10\nmax_nested_depth = 5\n\
             max_suggest_tokens = 20\nmax_collation_tries = 30",
        )
        .unwrap();
        assert_eq!(
            all.index.query_limits.to_limits(),
            QueryLimits {
                max_clause_count: NonZeroUsize::new(10).unwrap(),
                max_nested_depth: NonZeroUsize::new(5).unwrap(),
                max_suggest_tokens: NonZeroUsize::new(20).unwrap(),
                max_collation_tries: NonZeroUsize::new(30).unwrap(),
            }
        );
    }

    /// Issue #2105: unset keys keep the engine's defaults, and set ones
    /// replace them one by one. `0`, which turns a cache off, is a value.
    #[test]
    fn query_cache_limits_default_to_the_engines_and_take_each_key() {
        let limits = |toml: &str| {
            let config: Config = toml::from_str(toml).unwrap();
            config.index.query_cache.to_limits()
        };
        let defaults = QueryCacheLimits::default();
        assert_eq!(limits(""), defaults);
        assert_eq!(limits("[index.query_cache]"), defaults);
        assert_eq!(
            limits("[index.query_cache]\nmax_cache_memory = 1073741824"),
            QueryCacheLimits {
                max_cache_memory: 1 << 30,
                ..defaults
            }
        );
        assert_eq!(
            limits("[index.query_cache]\nmax_filter_cache_memory = 0"),
            QueryCacheLimits {
                max_filter_cache_memory: 0,
                ..defaults
            }
        );
        let err = toml::from_str::<Config>("[index.query_cache]\nmax_cache_memory = -1")
            .unwrap_err()
            .to_string();
        assert!(err.contains("max_cache_memory = -1"), "{err}");
    }

    /// Issue #2105: the options of the engine hold what each table sets.
    #[test]
    fn engine_options_hold_every_table() {
        let options = |toml: &str| {
            let config: Config = toml::from_str(toml).unwrap();
            config.index.engine_options()
        };
        assert_eq!(options(""), EngineOptions::default());
        assert_eq!(
            options(
                "[index.wal]\nsync_policy = \"group\"\n\
                 [index.commit]\npolicy = \"every_docs\"\nevery_docs = 7\n\
                 [index.query_limits]\nmax_clause_count = 10\n\
                 [index.query_cache]\nmax_cache_memory = 1000\nmax_filter_cache_memory = 2000"
            ),
            EngineOptions {
                wal_policy: WalSyncPolicy::group_with_defaults(),
                commit_policy: CommitPolicy::EveryDocs(7),
                query_limits: QueryLimits {
                    max_clause_count: NonZeroUsize::new(10).unwrap(),
                    ..QueryLimits::default()
                },
                query_cache_limits: QueryCacheLimits {
                    max_cache_memory: 1000,
                    max_filter_cache_memory: 2000,
                },
            }
        );
    }

    /// Issue #1965: `max_nested_depth` takes values up to the ceiling only.
    #[test]
    fn max_nested_depth_rejects_a_value_above_the_ceiling() {
        let ceiling = QueryLimits::MAX_NESTED_DEPTH_CEILING.get();
        let at: Config = toml::from_str(&format!(
            "[index.query_limits]\nmax_nested_depth = {ceiling}"
        ))
        .unwrap();
        assert_eq!(
            at.index.query_limits.to_limits().max_nested_depth.get(),
            ceiling
        );
        let toml = format!("[index.query_limits]\nmax_nested_depth = {}", ceiling + 1);
        let err = toml::from_str::<Config>(&toml).unwrap_err().to_string();
        assert!(err.contains("max_nested_depth is 257"), "{err}");
    }

    /// Issue #1965: a limit of 0 would refuse every request.
    #[test]
    fn query_limits_reject_zero() {
        for key in [
            "max_clause_count",
            "max_nested_depth",
            "max_suggest_tokens",
            "max_collation_tries",
        ] {
            let toml = format!("[index.query_limits]\n{key} = 0");
            let err = toml::from_str::<Config>(&toml).unwrap_err();
            assert!(err.to_string().contains(key), "{key}: {err}");
        }
    }

    /// Issue #1708: every table rejects a key its type does not declare, and
    /// the error names the key. Every case is checked before the assert, so
    /// a failure lists each table that accepted its key.
    #[test]
    fn every_table_rejects_an_unknown_key() {
        let cases = [
            // A `[server]` key written without its table.
            ("top level", "port = 50999", "port"),
            // The logging table, removed before the first release.
            ("top level", "[log]\nlevel = \"debug\"", "log"),
            ("[server]", "[server]\nprot = 50999", "prot"),
            ("[index]", "[index]\ndata_dirr = \"./data\"", "data_dirr"),
            (
                "[index.wal]",
                "[index.wal]\nsync_polcy = \"group\"",
                "sync_polcy",
            ),
            (
                "[index.commit]",
                "[index.commit]\npolicy = \"every_docs\"\nevery_doc = 1000",
                "every_doc",
            ),
            (
                "[index.query_limits]",
                "[index.query_limits]\nmax_clauses = 10",
                "max_clauses",
            ),
            (
                "[index.query_cache]",
                "[index.query_cache]\nmax_memory = 1000",
                "max_memory",
            ),
        ];
        let mut wrong = Vec::new();
        for (table, toml, key) in cases {
            match toml::from_str::<Config>(toml) {
                Ok(_) => wrong.push(format!("{table}: accepted `{key}`")),
                Err(err) => {
                    let message = err.to_string();
                    if !message.contains(&format!("unknown field `{key}`")) {
                        wrong.push(format!(
                            "{table}: the error does not name `{key}`: {message}"
                        ));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Issue #1708: every TOML example in the configuration docs (en/ja) is a
    /// valid config, so the docs never show a key the server rejects.
    #[test]
    fn documented_examples_parse() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("the workspace root is one level up from laurus-server/");
        let mut wrong = Vec::new();
        for doc in [
            "docs/src/laurus-server/configuration.md",
            "docs/ja/src/laurus-server/configuration.md",
        ] {
            let text = std::fs::read_to_string(root.join(doc))
                .unwrap_or_else(|e| panic!("cannot read {doc}: {e}"));
            let mut lines = text.lines().enumerate();
            let mut examples = 0;
            while let Some((start, line)) = lines.next() {
                if line != "```toml" {
                    continue;
                }
                let example: Vec<&str> = lines
                    .by_ref()
                    .map(|(_, line)| line)
                    .take_while(|line| *line != "```")
                    .collect();
                examples += 1;
                if let Err(err) = toml::from_str::<Config>(&example.join("\n")) {
                    wrong.push(format!("{doc}:{}: {err}", start + 1));
                }
            }
            assert!(examples > 0, "no TOML example found in {doc}");
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Issue #1708: the error of `from_file` names the file, and its source
    /// names the key, so `laurus serve --config` says what to fix and where.
    #[test]
    fn from_file_names_the_file_and_the_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[server]\nprot = 50999\n").unwrap();

        let message = format!("{:#}", Config::from_file(&path).unwrap_err());
        assert!(
            message.contains(&format!("Failed to parse config file: {}", path.display())),
            "{message}"
        );
        assert!(message.contains("unknown field `prot`"), "{message}");
    }

    /// Issue #1708: a config file that cannot be read is named in the error.
    #[test]
    fn from_file_names_a_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing.toml");

        let message = format!("{:#}", Config::from_file(&path).unwrap_err());
        assert!(
            message.contains(&format!("Failed to read config file: {}", path.display())),
            "{message}"
        );
    }

    /// Issue #1718: the config file does not set the index directory, so a
    /// `data_dir` key is an error that names the key and says what to use,
    /// instead of being accepted and ignored. Without the key, the field keeps
    /// its default.
    #[test]
    fn data_dir_in_the_file_is_an_error_that_points_to_index_dir() {
        let toml = "[index]\ndata_dir = \"/var/lib/laurus/data\"\n";
        let message = toml::from_str::<Config>(toml).unwrap_err().to_string();
        for part in ["data_dir", "--index-dir", "LAURUS_INDEX_DIR"] {
            assert!(message.contains(part), "missing {part:?}: {message}");
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, toml).unwrap();
        let message = format!("{:#}", Config::from_file(&path).unwrap_err());
        for part in [
            format!("Failed to parse config file: {}", path.display()),
            "data_dir".to_string(),
            "--index-dir".to_string(),
        ] {
            assert!(message.contains(&part), "missing {part:?}: {message}");
        }

        let config: Config = toml::from_str("[index.wal]\nsync_policy = \"group\"").unwrap();
        assert_eq!(config.index.data_dir, PathBuf::from("./laurus_data"));
    }
}

//! gRPC server launcher for the laurus search engine.
//!
//! Builds a server configuration from an optional TOML config file merged with
//! CLI flags and environment variables, then starts the `laurus-server` gRPC
//! server (with an optional HTTP gateway).

use std::path::Path;

use anyhow::Result;
use laurus_server::config::Config;

use crate::cli::ServeCommand;

/// Start the gRPC server (and optional HTTP gateway).
///
/// Loads a base configuration from the TOML file specified in `cmd.config`
/// (or uses defaults), applies any overrides from CLI flags / environment
/// variables, sets the index directory from the global `--index-dir`
/// (`LAURUS_INDEX_DIR`), which the config file does not set (Issue #1718),
/// and delegates to the `laurus-server` runtime.
///
/// # Arguments
///
/// * `cmd` - Parsed [`ServeCommand`] containing optional config path, host,
///   port, and HTTP port.
/// * `index_dir` - Path to the index directory holding the index.
///
/// # Returns
///
/// This function runs indefinitely (until the server is shut down) and
/// returns `Ok(())` on graceful termination.
///
/// # Errors
///
/// Returns an error if:
/// - The configuration file cannot be read or parsed.
/// - The server fails to start or encounters a fatal runtime error.
pub async fn run(cmd: ServeCommand, index_dir: &Path) -> Result<()> {
    laurus_server::server::run(&server_config(cmd, index_dir)?).await
}

/// The configuration that `cmd` starts the server with: that of its config
/// file, or the default one, with the options given in place of its values.
///
/// # Errors
///
/// Returns an error if the configuration file cannot be read or parsed.
fn server_config(cmd: ServeCommand, index_dir: &Path) -> Result<Config> {
    let mut config = match &cmd.config {
        Some(path) => Config::from_file(path)?,
        None => Config::default(),
    };

    // Override with CLI arguments / environment variables when provided.
    if let Some(host) = cmd.host {
        config.server.host = host;
    }
    if let Some(port) = cmd.port {
        config.server.port = port;
    }
    if cmd.http_port.is_some() {
        config.server.http_port = cmd.http_port;
    }
    if let Some(max_result_window) = cmd.max_result_window {
        config.server.max_result_window = max_result_window;
    }
    if let Some(search_timeout_ms) = cmd.search_timeout_ms {
        config.server.search_timeout_ms = search_timeout_ms;
    }
    if let Some(max_cache_memory) = cmd.query_cache.max_cache_memory {
        config.index.query_cache.max_cache_memory = Some(max_cache_memory);
    }
    if let Some(max_filter_cache_memory) = cmd.query_cache.max_filter_cache_memory {
        config.index.query_cache.max_filter_cache_memory = Some(max_filter_cache_memory);
    }
    config.index.data_dir = index_dir.to_path_buf();

    Ok(config)
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use laurus::QueryCacheLimits;

    use super::*;
    use crate::cli::{Cli, Command};

    /// The limits of the caches that `laurus serve` with `args` starts the
    /// server with.
    fn cache_limits(args: &[&str]) -> QueryCacheLimits {
        let cli = Cli::try_parse_from(["laurus", "serve"].iter().chain(args)).unwrap();
        let Command::Serve(cmd) = cli.command else {
            unreachable!("parsed a serve command");
        };
        let config = server_config(cmd, Path::new("idx")).unwrap();
        config.index.engine_options().query_cache_limits
    }

    /// Issue #2105: an option wins over the config file, which wins over the
    /// default, for each limit on its own.
    #[test]
    fn the_cache_limits_come_from_the_options_then_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "[index.query_cache]\nmax_cache_memory = 1000\nmax_filter_cache_memory = 2000",
        )
        .unwrap();
        let file = path.to_str().unwrap();
        let limits = |max_cache_memory, max_filter_cache_memory| QueryCacheLimits {
            max_cache_memory,
            max_filter_cache_memory,
        };

        assert_eq!(cache_limits(&[]), QueryCacheLimits::default());
        assert_eq!(
            cache_limits(&["--max-cache-memory", "7"]),
            limits(7, QueryCacheLimits::DEFAULT_MAX_FILTER_CACHE_MEMORY)
        );
        assert_eq!(cache_limits(&["--config", file]), limits(1000, 2000));
        assert_eq!(
            cache_limits(&["--config", file, "--max-cache-memory", "0"]),
            limits(0, 2000)
        );
        assert_eq!(
            cache_limits(&["--config", file, "--max-filter-cache-memory", "8"]),
            limits(1000, 8)
        );
    }
}

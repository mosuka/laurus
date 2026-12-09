//! `laurus-mcp` provides a Model Context Protocol (MCP) server for the laurus
//! search engine.
//!
//! This crate acts as a gRPC client to a running laurus-server instance,
//! exposing its capabilities as MCP tools so that AI assistants such as Claude
//! can index documents and perform searches through the standard MCP stdio
//! transport.
//!
//! # Tools
//!
//! | Tool | Description |
//! |------|-------------|
//! | `connect` | Connect to a running laurus-server gRPC endpoint |
//! | `create_index` | Create a new search index from a JSON schema |
//! | `add_field` | Add a field to the schema |
//! | `delete_field` | Delete a field from the schema |
//! | `update_field` | Change a field's option |
//! | `get_stats` | Get index statistics |
//! | `get_schema` | Get the schema |
//! | `put_document` | Put a document, replacing any with the same ID |
//! | `add_document` | Add a document as a new chunk of its ID |
//! | `put_documents` | Put several documents |
//! | `add_documents` | Add several documents |
//! | `get_documents` | Retrieve the documents of an ID |
//! | `delete_documents` | Delete the documents of an ID |
//! | `commit` | Commit pending changes to disk |
//! | `search` | Perform lexical, vector or hybrid search |
//! | `search_batch` | Run several searches in one round trip |
//! | `suggest` | Suggest spelling corrections for each word of a text |
//!
//! # Usage
//!
//! Typically started via `laurus mcp [--endpoint <url>]` from the `laurus-cli`
//! crate.  The server reads from stdin and writes to stdout (MCP stdio
//! transport).

pub mod convert;
pub mod server;

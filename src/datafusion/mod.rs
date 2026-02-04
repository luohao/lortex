//! DataFusion integration for Lortex.
//!
//! This module provides DataFusion `FileFormat` integration for reading Lance files
//! through Vortex's query execution engine.
//!
//! # Example
//!
//! ```ignore
//! use datafusion::prelude::*;
//! use lortex::datafusion::{LanceFormat, LanceFormatFactory};
//! use vortex::session::VortexSession;
//!
//! // Register the Lance format with DataFusion
//! let session = VortexSession::default();
//! let ctx = SessionContext::new();
//! ctx.register_file_format("lance", Arc::new(LanceFormatFactory::new(session)));
//!
//! // Create an external table
//! ctx.sql("CREATE EXTERNAL TABLE my_table STORED AS lance LOCATION 'data.lance'").await?;
//!
//! // Query the table
//! let df = ctx.sql("SELECT * FROM my_table WHERE id > 100").await?;
//! ```

mod format;
mod opener;
mod source;

pub use format::{LanceFormat, LanceFormatFactory, LanceOptions};
pub use opener::LanceOpener;
pub use source::LanceSource;

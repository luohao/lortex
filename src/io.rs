//! I/O utilities for Lortex.
//!
//! This module re-exports Vortex's I/O types and provides convenience helpers.
//!
//! For file operations, use Vortex's `Handle::open_read()` which provides:
//! - Coalescing of nearby reads
//! - Prefetching optimization
//! - Configurable concurrency
//!
//! # Example
//!
//! ```ignore
//! use lortex::{LortexOpenOptions, LanceFile};
//! use vortex::session::VortexSession;
//!
//! // Simple: use LortexOpenOptions to open a file by path
//! let session = VortexSession::default();
//! let file = LortexOpenOptions::new(session.clone())
//!     .open("data.lance")
//!     .await?;
//!
//! // Or with explicit handle and reader control
//! use vortex::io::Handle;
//! let handle = Handle::find().unwrap();
//! let reader = handle.open_read("data.lance", Default::default())?;
//! let file = LanceFile::open(reader).await?;
//! ```

// Re-export Vortex's I/O types for convenience
pub use vortex::io::file::FileRead;
pub use vortex::io::runtime::Handle;
pub use vortex::io::VortexReadAt;
pub use vortex::metrics::VortexMetrics;

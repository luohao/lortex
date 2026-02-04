//! Lance protobuf definitions for page and column encodings.
//!
//! This module contains the generated Rust types from Lance's protobuf
//! definitions. These types describe how Lance encodes data in pages
//! and columns.
//!
//! # Key Types
//!
//! - [`PageLayout`] - Describes the layout of a page (MiniBlock, FullZip, AllNull, or Blob)
//! - [`MiniBlockLayout`] - Layout for pages with small values (chunked)
//! - [`FullZipLayout`] - Layout for pages with large values (zipped)
//! - [`CompressiveEncoding`] - Describes how a data block is compressed
//! - [`ColumnMetadata`] - Metadata for a column including pages
//! - [`FileDescriptor`] - File-level metadata including schema
//! - [`Schema`] - Schema describing columns and their types
//! - [`Field`] - Field metadata including logical type

/// Lance encoding V2.1 protobuf definitions (encodings_v2_1.proto)
pub mod encodings {
    include!(concat!(env!("OUT_DIR"), "/lance.encodings21.rs"));
}

/// Lance file format V2 protobuf definitions (file2.proto)
pub mod file {
    include!(concat!(env!("OUT_DIR"), "/lance.file.v2.rs"));
}

/// Lance schema definitions (schema.proto)
pub mod schema {
    include!(concat!(env!("OUT_DIR"), "/lance.file.rs"));
}

// Re-export commonly used types
pub use encodings::{
    compressive_encoding::Compression as CompressionType, page_layout::Layout as PageLayoutType,
    AllNullLayout, CompressiveEncoding, FullZipLayout, MiniBlockLayout, PageLayout,
};
pub use file::ColumnMetadata;
pub use schema::{Field, FileDescriptor, Schema};

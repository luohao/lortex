//! Lortex - Native Lance decoder for Vortex
//!
//! Reads Lance V2.1 encoded files directly into Vortex arrays.

pub mod decode;
pub mod file;
pub mod format;
pub mod io;
pub mod layout;
pub mod open;
pub mod page_reader;
pub mod proto;
pub mod schema;
pub mod segments;

#[cfg(feature = "datafusion-integration")]
pub mod datafusion;

// Re-export commonly used types
pub use decode::{
    parse_page_header, BitpackingDecoder, ByteStreamSplitDecoder, DecodedData, FlatDecoder,
    FsstDecoder, GeneralDecoder, LanceDecoder, MiniBlockDecoder, RleDecoder, VariableDecoder,
};
pub use file::{LanceFile, LanceScanBuilder, RowIndicesScan};
pub use format::{
    CmoEntry, ColumnInfo, CompactColumnMetadata, LanceFileMetadata, LanceFooter, PageEncoding,
    PageInfo, FOOTER_SIZE, LANCE_MAGIC,
};
pub use layout::{
    LanceColumnLayout, LanceColumnLayoutEncoding, LanceColumnMetadata, LanceColumnReader,
    LanceColumnVTable, LanceStructReader,
};
// Re-export Vortex I/O types for convenience
pub use io::{FileRead, Handle, VortexMetrics, VortexReadAt};
pub use open::{BufferReader, LortexOpenOptions};
pub use page_reader::{decode_page_simple, decode_page_with_buffers, PageBuffers, PageReader};
pub use schema::LanceSchemaInfo;
pub use segments::{LanceSegmentSource, MultiColumnSegmentSource};

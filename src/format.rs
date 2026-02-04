//! Lance file format parsing.
//!
//! Parses Lance V2.1 file metadata: footer, column metadata, and page information.

use std::sync::Arc;

use prost::Message;
use vortex::error::{vortex_bail, vortex_err, VortexResult};

use crate::proto::file::column_metadata::Page;
use crate::proto::{self, ColumnMetadata, PageLayout};

/// Magic bytes at the end of a Lance file: "LANC"
pub const LANCE_MAGIC: &[u8; 4] = b"LANC";

/// Footer size in bytes
pub const FOOTER_SIZE: usize = 40;

/// Lance file format versions
pub const LANCE_VERSION_MAJOR_V2_0: u16 = 2;
pub const LANCE_VERSION_MAJOR_V2_1: u16 = 2;
pub const LANCE_VERSION_MINOR_V2_0: u16 = 0;
pub const LANCE_VERSION_MINOR_V2_1: u16 = 1;

/// The 40-byte footer at the end of a Lance file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanceFooter {
    /// Offset to the first column's metadata in the file
    pub column_meta_start: u64,
    /// Offset to the Column Metadata Offset (CMO) table
    pub cmo_table_offset: u64,
    /// Offset to the Global Buffers Offset (GBO) table
    pub gbo_table_offset: u64,
    /// Number of global buffers
    pub num_global_buffers: u32,
    /// Number of columns in the file
    pub num_columns: u32,
    /// Major version (2 for Lance v2.x)
    pub major_version: u16,
    /// Minor version (0 for v2.0, 1 for v2.1)
    pub minor_version: u16,
}

impl LanceFooter {
    /// Parse a Lance footer from the last 40 bytes of a file.
    pub fn parse(bytes: &[u8]) -> VortexResult<Self> {
        if bytes.len() < FOOTER_SIZE {
            vortex_bail!(
                "Footer too small: expected {} bytes, got {}",
                FOOTER_SIZE,
                bytes.len()
            );
        }

        // Read from the last FOOTER_SIZE bytes
        let footer = &bytes[bytes.len() - FOOTER_SIZE..];

        // Verify magic bytes at the very end
        let magic = &footer[36..40];
        if magic != LANCE_MAGIC {
            vortex_bail!(
                "Invalid Lance file magic: expected {:?}, got {:?}",
                LANCE_MAGIC,
                magic
            );
        }

        // Parse fields (little-endian)
        let column_meta_start = u64::from_le_bytes(footer[0..8].try_into().unwrap());
        let cmo_table_offset = u64::from_le_bytes(footer[8..16].try_into().unwrap());
        let gbo_table_offset = u64::from_le_bytes(footer[16..24].try_into().unwrap());
        let num_global_buffers = u32::from_le_bytes(footer[24..28].try_into().unwrap());
        let num_columns = u32::from_le_bytes(footer[28..32].try_into().unwrap());
        let major_version = u16::from_le_bytes(footer[32..34].try_into().unwrap());
        let minor_version = u16::from_le_bytes(footer[34..36].try_into().unwrap());

        // Validate version
        if major_version != LANCE_VERSION_MAJOR_V2_1 {
            vortex_bail!(
                "Unsupported Lance major version: {}.{} (expected 2.x)",
                major_version,
                minor_version
            );
        }

        Ok(Self {
            column_meta_start,
            cmo_table_offset,
            gbo_table_offset,
            num_global_buffers,
            num_columns,
            major_version,
            minor_version,
        })
    }

    /// Returns true if this is a v2.1 file (with structural encodings).
    pub fn is_v2_1(&self) -> bool {
        self.major_version == 2 && self.minor_version >= 1
    }
}

/// Describes the structural layout of a page.
#[derive(Debug, Clone)]
pub enum PageEncoding {
    /// MiniBlock layout - for small values, chunked compression
    MiniBlock(proto::MiniBlockLayout),
    /// FullZip layout - for large values, zipped buffers
    FullZip(proto::FullZipLayout),
    /// AllNull layout - all values are null
    AllNull(proto::AllNullLayout),
    /// Blob layout - large binary data with external storage
    Blob(proto::encodings::BlobLayout),
    /// Constant layout - all values are the same scalar value (Lance 2.2+)
    Constant(proto::encodings::ConstantLayout),
}

impl PageEncoding {
    /// Parse a page encoding from a protobuf `PageLayout`.
    pub fn from_proto(layout: &PageLayout) -> VortexResult<Self> {
        use crate::proto::encodings::page_layout::Layout;

        match &layout.layout {
            Some(Layout::MiniBlockLayout(mb)) => Ok(Self::MiniBlock(mb.clone())),
            Some(Layout::FullZipLayout(fz)) => Ok(Self::FullZip(fz.clone())),
            Some(Layout::AllNullLayout(an)) => Ok(Self::AllNull(an.clone())),
            Some(Layout::BlobLayout(bl)) => Ok(Self::Blob(*bl.clone())),
            Some(Layout::ConstantLayout(cl)) => Ok(Self::Constant(cl.clone())),
            None => vortex_bail!("Page has no layout"),
        }
    }
}

/// Information about a single page within a column.
#[derive(Debug, Clone)]
pub struct PageInfo {
    /// File offsets of each buffer in this page
    pub buffer_offsets: Vec<u64>,
    /// Sizes of each buffer in this page
    pub buffer_sizes: Vec<u64>,
    /// Number of rows (logical length) in this page
    pub num_rows: u64,
    /// Row number of the first row in this page (priority field)
    pub first_row: u64,
    /// The encoding used for this page
    pub encoding: PageEncoding,
}

impl PageInfo {
    /// Parse page info from a protobuf `Page` message.
    pub fn from_proto(page: &Page) -> VortexResult<Self> {
        // Parse the encoding - propagate errors instead of silently falling back
        let encoding = Self::parse_encoding(page)?;

        Ok(Self {
            buffer_offsets: page.buffer_offsets.clone(),
            buffer_sizes: page.buffer_sizes.clone(),
            num_rows: page.length,
            first_row: page.priority,
            encoding,
        })
    }

    /// Try to parse the page encoding from the protobuf message.
    fn parse_encoding(page: &Page) -> VortexResult<PageEncoding> {
        let enc = page
            .encoding
            .as_ref()
            .ok_or_else(|| vortex_err!("Page has no encoding field"))?;

        let location = enc
            .location
            .as_ref()
            .ok_or_else(|| vortex_err!("Page encoding location not specified"))?;

        let encoding_bytes = match location {
            proto::file::encoding::Location::Direct(direct) => &direct.encoding,
            proto::file::encoding::Location::Indirect(_) => {
                vortex_bail!("Deferred/indirect page encodings not yet supported");
            }
            proto::file::encoding::Location::None(_) => {
                // No encoding means no data - this is valid for constant/empty pages
                return Ok(PageEncoding::AllNull(proto::AllNullLayout {
                    layers: vec![],
                }));
            }
        };

        // Lance v2.1 wraps the PageLayout in a google.protobuf.Any message.
        // We need to unwrap it first.
        let page_layout = Self::decode_page_layout(encoding_bytes)?;

        PageEncoding::from_proto(&page_layout)
    }

    /// Decode PageLayout from encoding bytes, handling Any wrapper if present.
    fn decode_page_layout(encoding_bytes: &[u8]) -> VortexResult<PageLayout> {
        // First, try to decode as a google.protobuf.Any wrapper
        // (Lance v2.1 wraps PageLayout in Any)
        if let Ok(any) = prost_types::Any::decode(encoding_bytes) {
            // Check if this is the expected type
            if any.type_url.ends_with("PageLayout") || any.type_url.contains("lance.encodings21") {
                // Decode the inner PageLayout from the Any value
                return PageLayout::decode(any.value.as_slice()).map_err(|e| {
                    vortex_err!(
                        "Failed to decode PageLayout from Any wrapper: {}. \
                             type_url: {}, value ({} bytes): {:02x?}{}",
                        e,
                        any.type_url,
                        any.value.len(),
                        &any.value[..std::cmp::min(32, any.value.len())],
                        if any.value.len() > 32 { "..." } else { "" }
                    )
                });
            }
        }

        // If not wrapped in Any, try direct PageLayout decode
        PageLayout::decode(encoding_bytes).map_err(|e| {
            vortex_err!(
                "Failed to decode page layout (v2.1 format): {}. \
                     Raw bytes ({} bytes): {:02x?}{}",
                e,
                encoding_bytes.len(),
                &encoding_bytes[..std::cmp::min(32, encoding_bytes.len())],
                if encoding_bytes.len() > 32 { "..." } else { "" }
            )
        })
    }

    /// Calculate the total size of all buffers in this page.
    pub fn total_buffer_size(&self) -> u64 {
        self.buffer_sizes.iter().sum()
    }

    /// Calculate the byte span from first buffer to end of last buffer.
    ///
    /// This is the actual range of bytes that must be read to get all buffers.
    /// Note: buffers may not be contiguous (there can be gaps), so this may be
    /// larger than `total_buffer_size()`.
    pub fn byte_span(&self) -> u64 {
        if self.buffer_offsets.is_empty() {
            return 0;
        }
        let first_offset = self.buffer_offsets[0];
        let last_idx = self.buffer_offsets.len() - 1;
        let last_end = self.buffer_offsets[last_idx] + self.buffer_sizes[last_idx];
        last_end - first_offset
    }

    /// Get the file range for the first buffer (often the only/main buffer).
    pub fn first_buffer_range(&self) -> Option<std::ops::Range<u64>> {
        if self.buffer_offsets.is_empty() {
            return None;
        }
        let start = self.buffer_offsets[0];
        let len = self.buffer_sizes[0];
        Some(start..start + len)
    }

    /// Get all buffer ranges for this page.
    pub fn buffer_ranges(&self) -> Vec<std::ops::Range<u64>> {
        self.buffer_offsets
            .iter()
            .zip(self.buffer_sizes.iter())
            .map(|(&offset, &size)| offset..offset + size)
            .collect()
    }
}

/// Metadata for a single column in a Lance file.
#[derive(Debug, Clone)]
pub struct ColumnInfo {
    /// Index of this column in the file
    pub column_index: u32,
    /// Pages in this column
    pub pages: Vec<PageInfo>,
    /// Cumulative row counts for O(log N) row lookup.
    /// `cumulative_rows[i]` = total rows in pages 0..i
    /// The last element equals the total number of rows in the column.
    pub cumulative_rows: Vec<u64>,
    /// Column-level buffer offsets (for statistics, dictionaries, etc.)
    pub buffer_offsets: Vec<u64>,
    /// Column-level buffer sizes
    pub buffer_sizes: Vec<u64>,
}

impl ColumnInfo {
    /// Parse column info from a protobuf `ColumnMetadata` message.
    pub fn from_proto(column_index: u32, metadata: &ColumnMetadata) -> VortexResult<Self> {
        let mut pages = Vec::with_capacity(metadata.pages.len());
        let mut cumulative_rows = Vec::with_capacity(metadata.pages.len());
        let mut total_rows = 0u64;

        for page in &metadata.pages {
            let page_info = PageInfo::from_proto(page)?;
            total_rows += page_info.num_rows;
            cumulative_rows.push(total_rows);
            pages.push(page_info);
        }

        Ok(Self {
            column_index,
            pages,
            cumulative_rows,
            buffer_offsets: metadata.buffer_offsets.clone(),
            buffer_sizes: metadata.buffer_sizes.clone(),
        })
    }

    /// Total number of rows in this column.
    pub fn num_rows(&self) -> u64 {
        self.cumulative_rows.last().copied().unwrap_or(0)
    }

    /// Number of pages in this column.
    pub fn num_pages(&self) -> usize {
        self.pages.len()
    }

    /// Find the page index containing a given row number using binary search.
    /// Returns the page index or None if the row is out of range.
    pub fn find_page_for_row(&self, row: u64) -> Option<usize> {
        if row >= self.num_rows() {
            return None;
        }

        // Binary search for the first cumulative_rows[i] > row
        // This gives us the page containing that row
        match self.cumulative_rows.binary_search(&(row + 1)) {
            Ok(idx) => Some(idx),
            Err(idx) => Some(idx),
        }
    }

    /// Get the row range for a given page index.
    pub fn page_row_range(&self, page_idx: usize) -> Option<std::ops::Range<u64>> {
        if page_idx >= self.pages.len() {
            return None;
        }

        let start = if page_idx == 0 {
            0
        } else {
            self.cumulative_rows[page_idx - 1]
        };
        let end = self.cumulative_rows[page_idx];

        Some(start..end)
    }

    /// Find the range of page indices that overlap with a given row range.
    pub fn find_pages_for_range(&self, row_range: std::ops::Range<u64>) -> std::ops::Range<usize> {
        if row_range.is_empty() || self.cumulative_rows.is_empty() {
            return 0..0;
        }

        let start_page = self.find_page_for_row(row_range.start).unwrap_or(0);
        let end_page = self
            .find_page_for_row(row_range.end.saturating_sub(1))
            .map(|p| p + 1)
            .unwrap_or(self.cumulative_rows.len());

        start_page..end_page
    }
}

/// Lance file metadata with lazy column loading.
#[derive(Debug)]
pub struct LanceFileMetadata {
    /// The parsed footer
    pub footer: LanceFooter,
    /// CMO entries for lazy column loading (position + size for each column)
    pub cmo_entries: Vec<CmoEntry>,
    /// Global buffer offsets
    pub global_buffer_offsets: Vec<u64>,
    /// Global buffer sizes
    pub global_buffer_sizes: Vec<u64>,
    /// Parsed schema information (if available)
    pub schema_info: Option<crate::schema::LanceSchemaInfo>,
    /// Lazily loaded column metadata using async OnceCell
    columns: Vec<tokio::sync::OnceCell<ColumnInfo>>,
}

impl LanceFileMetadata {
    /// Create metadata from parsed components (no column metadata yet).
    pub fn new(
        footer: LanceFooter,
        cmo_entries: Vec<CmoEntry>,
        global_buffer_offsets: Vec<u64>,
        global_buffer_sizes: Vec<u64>,
        schema_info: Option<crate::schema::LanceSchemaInfo>,
    ) -> Self {
        let num_columns = footer.num_columns as usize;
        let columns = (0..num_columns)
            .map(|_| tokio::sync::OnceCell::new())
            .collect();

        Self {
            footer,
            cmo_entries,
            global_buffer_offsets,
            global_buffer_sizes,
            schema_info,
            columns,
        }
    }

    /// Number of columns in the file.
    pub fn num_columns(&self) -> usize {
        self.footer.num_columns as usize
    }

    /// Get the byte range to read for a specific column's metadata.
    pub fn column_metadata_range(&self, column_idx: usize) -> Option<std::ops::Range<u64>> {
        let entry = self.cmo_entries.get(column_idx)?;
        Some(entry.position..entry.position + entry.size)
    }

    /// Check if a column's metadata has been loaded.
    pub fn is_column_loaded(&self, column_idx: usize) -> bool {
        self.columns
            .get(column_idx)
            .map(|cell| cell.get().is_some())
            .unwrap_or(false)
    }

    /// Get column info if already loaded (non-blocking).
    pub fn column_if_loaded(&self, column_idx: usize) -> Option<&ColumnInfo> {
        self.columns.get(column_idx)?.get()
    }

    /// Get or initialize column metadata.
    ///
    /// This is the core lazy loading method. It uses OnceCell to ensure
    /// the metadata is only loaded once, even with concurrent access.
    pub async fn column_info<F, Fut>(
        &self,
        column_idx: usize,
        loader: F,
    ) -> VortexResult<&ColumnInfo>
    where
        F: FnOnce(std::ops::Range<u64>, u32) -> Fut,
        Fut: std::future::Future<Output = VortexResult<ColumnInfo>>,
    {
        let cell = self
            .columns
            .get(column_idx)
            .ok_or_else(|| vortex_err!("Column index {} out of range", column_idx))?;

        cell.get_or_try_init(|| async {
            let range = self
                .column_metadata_range(column_idx)
                .ok_or_else(|| vortex_err!("No metadata range for column {}", column_idx))?;
            loader(range, column_idx as u32).await
        })
        .await
    }

    /// Total number of rows (from schema if available).
    ///
    /// # Warning: Schema-less Files
    ///
    /// This method returns 0 if schema information is not available (e.g., when
    /// opening with `with_dtype()` or when the schema failed to parse). In this
    /// case, scans and other operations will operate as if the file has zero rows.
    ///
    /// For schema-less use cases, callers should either:
    /// 1. Load column metadata first via `column_info()` and use `ColumnInfo::num_rows()`
    /// 2. Provide an explicit row count from external metadata
    ///
    /// This behavior is by design to avoid loading column metadata during file open,
    /// keeping the open operation cheap for large files.
    pub fn num_rows(&self) -> u64 {
        self.schema_info.as_ref().map(|s| s.num_rows).unwrap_or(0)
    }

    /// Get the schema information if available.
    pub fn schema(&self) -> Option<&crate::schema::LanceSchemaInfo> {
        self.schema_info.as_ref()
    }

    /// Get the DType for a column by index.
    pub fn column_dtype(&self, idx: usize) -> Option<vortex::dtype::DType> {
        self.schema_info.as_ref()?.column_dtype(idx).cloned()
    }

    /// Get the DType for a column by name.
    pub fn column_dtype_by_name(&self, name: &str) -> Option<vortex::dtype::DType> {
        self.schema_info
            .as_ref()?
            .column_dtype_by_name(name)
            .cloned()
    }
}

/// Entry in the Column Metadata Offset (CMO) table.
#[derive(Debug, Clone, Copy)]
pub struct CmoEntry {
    /// File offset of the column metadata
    pub position: u64,
    /// Size of the column metadata in bytes
    pub size: u64,
}

/// Parse the Column Metadata Offset (CMO) table.
///
/// The CMO table is an array of (position, size) pairs, one for each column.
/// Each entry is 16 bytes (2 x u64).
pub fn parse_cmo_table(bytes: &[u8], num_columns: u32) -> VortexResult<Vec<CmoEntry>> {
    let expected_size = num_columns as usize * 16;
    if bytes.len() < expected_size {
        vortex_bail!(
            "CMO table too small: expected {} bytes for {} columns, got {}",
            expected_size,
            num_columns,
            bytes.len()
        );
    }

    let mut entries = Vec::with_capacity(num_columns as usize);
    for i in 0..num_columns as usize {
        let offset = i * 16;
        let position = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
        let size = u64::from_le_bytes(bytes[offset + 8..offset + 16].try_into().unwrap());
        entries.push(CmoEntry { position, size });
    }

    Ok(entries)
}

/// Parse the Global Buffers Offset (GBO) table.
///
/// Similar to CMO table, an array of (position, size) pairs.
pub fn parse_gbo_table(bytes: &[u8], num_buffers: u32) -> VortexResult<(Vec<u64>, Vec<u64>)> {
    let expected_size = num_buffers as usize * 16;
    if bytes.len() < expected_size {
        vortex_bail!(
            "GBO table too small: expected {} bytes for {} buffers, got {}",
            expected_size,
            num_buffers,
            bytes.len()
        );
    }

    let mut offsets = Vec::with_capacity(num_buffers as usize);
    let mut sizes = Vec::with_capacity(num_buffers as usize);

    for i in 0..num_buffers as usize {
        let offset = i * 16;
        let position = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
        let size = u64::from_le_bytes(bytes[offset + 8..offset + 16].try_into().unwrap());
        offsets.push(position);
        sizes.push(size);
    }

    Ok((offsets, sizes))
}

/// Parse a column's metadata from protobuf bytes.
pub fn parse_column_metadata(bytes: &[u8], column_index: u32) -> VortexResult<ColumnInfo> {
    let metadata = ColumnMetadata::decode(bytes)
        .map_err(|e| vortex_err!("Failed to decode column {} metadata: {}", column_index, e))?;

    ColumnInfo::from_proto(column_index, &metadata)
}

/// Convenience struct for holding page metadata in a compact, column-oriented format.
/// This is optimized for `LanceColumnLayout` which needs fast O(1) vector lookups.
#[derive(Debug, Clone)]
pub struct CompactColumnMetadata {
    /// File offset of each page's first buffer
    pub page_offsets: Arc<[u64]>,
    /// Total size of each page's buffers
    pub page_sizes: Arc<[u64]>,
    /// Number of rows in each page
    pub page_row_counts: Arc<[u64]>,
    /// Cumulative row counts (for O(log N) binary search)
    pub cumulative_rows: Arc<[u64]>,
    /// Page encodings
    pub page_encodings: Arc<[PageEncoding]>,
    /// Per-page buffer offsets (relative to page start)
    pub page_buffer_offsets: Arc<[Arc<[u64]>]>,
    /// Per-page buffer sizes
    pub page_buffer_sizes: Arc<[Arc<[u64]>]>,
}

impl CompactColumnMetadata {
    /// Create compact metadata from a `ColumnInfo`.
    pub fn from_column_info(info: &ColumnInfo) -> Self {
        let page_offsets: Vec<u64> = info
            .pages
            .iter()
            .map(|p| p.buffer_offsets.first().copied().unwrap_or(0))
            .collect();

        let page_sizes: Vec<u64> = info.pages.iter().map(|p| p.byte_span()).collect();

        let page_row_counts: Vec<u64> = info.pages.iter().map(|p| p.num_rows).collect();

        let page_encodings: Vec<PageEncoding> =
            info.pages.iter().map(|p| p.encoding.clone()).collect();

        // Collect per-page buffer info
        // Offsets are stored relative to the first buffer in the page
        let page_buffer_offsets: Vec<Arc<[u64]>> = info
            .pages
            .iter()
            .map(|p| {
                let base = p.buffer_offsets.first().copied().unwrap_or(0);
                p.buffer_offsets
                    .iter()
                    .map(|&off| off - base)
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect();

        let page_buffer_sizes: Vec<Arc<[u64]>> = info
            .pages
            .iter()
            .map(|p| p.buffer_sizes.clone().into())
            .collect();

        Self {
            page_offsets: page_offsets.into(),
            page_sizes: page_sizes.into(),
            page_row_counts: page_row_counts.into(),
            cumulative_rows: info.cumulative_rows.clone().into(),
            page_encodings: page_encodings.into(),
            page_buffer_offsets: page_buffer_offsets.into(),
            page_buffer_sizes: page_buffer_sizes.into(),
        }
    }

    /// Find the page index for a given row using binary search.
    pub fn find_page_for_row(&self, row: u64) -> Option<usize> {
        let total_rows = self.cumulative_rows.last().copied().unwrap_or(0);
        if row >= total_rows {
            return None;
        }

        match self.cumulative_rows.binary_search(&(row + 1)) {
            Ok(idx) => Some(idx),
            Err(idx) => Some(idx),
        }
    }

    /// Total number of rows.
    pub fn num_rows(&self) -> u64 {
        self.cumulative_rows.last().copied().unwrap_or(0)
    }

    /// Number of pages.
    pub fn num_pages(&self) -> usize {
        self.page_offsets.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_footer_parse_valid() {
        // Create a valid 40-byte footer
        let mut footer = vec![0u8; 40];

        // column_meta_start = 1000
        footer[0..8].copy_from_slice(&1000u64.to_le_bytes());
        // cmo_table_offset = 2000
        footer[8..16].copy_from_slice(&2000u64.to_le_bytes());
        // gbo_table_offset = 3000
        footer[16..24].copy_from_slice(&3000u64.to_le_bytes());
        // num_global_buffers = 5
        footer[24..28].copy_from_slice(&5u32.to_le_bytes());
        // num_columns = 10
        footer[28..32].copy_from_slice(&10u32.to_le_bytes());
        // major_version = 2
        footer[32..34].copy_from_slice(&2u16.to_le_bytes());
        // minor_version = 1
        footer[34..36].copy_from_slice(&1u16.to_le_bytes());
        // magic = "LANC"
        footer[36..40].copy_from_slice(LANCE_MAGIC);

        let parsed = LanceFooter::parse(&footer).unwrap();

        assert_eq!(parsed.column_meta_start, 1000);
        assert_eq!(parsed.cmo_table_offset, 2000);
        assert_eq!(parsed.gbo_table_offset, 3000);
        assert_eq!(parsed.num_global_buffers, 5);
        assert_eq!(parsed.num_columns, 10);
        assert_eq!(parsed.major_version, 2);
        assert_eq!(parsed.minor_version, 1);
        assert!(parsed.is_v2_1());
    }

    #[test]
    fn test_footer_parse_invalid_magic() {
        let mut footer = vec![0u8; 40];
        footer[36..40].copy_from_slice(b"XXXX");

        let result = LanceFooter::parse(&footer);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("magic"));
    }

    #[test]
    fn test_footer_parse_too_small() {
        let footer = vec![0u8; 30];
        let result = LanceFooter::parse(&footer);
        assert!(result.is_err());
    }

    #[test]
    fn test_cmo_table_parse() {
        // 2 columns, each entry is 16 bytes
        let mut table = vec![0u8; 32];

        // Column 0: position=100, size=50
        table[0..8].copy_from_slice(&100u64.to_le_bytes());
        table[8..16].copy_from_slice(&50u64.to_le_bytes());

        // Column 1: position=200, size=75
        table[16..24].copy_from_slice(&200u64.to_le_bytes());
        table[24..32].copy_from_slice(&75u64.to_le_bytes());

        let entries = parse_cmo_table(&table, 2).unwrap();

        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].position, 100);
        assert_eq!(entries[0].size, 50);
        assert_eq!(entries[1].position, 200);
        assert_eq!(entries[1].size, 75);
    }

    #[test]
    fn test_column_info_row_lookup() {
        // Create a mock column with 3 pages: 100, 200, 150 rows
        let info = ColumnInfo {
            column_index: 0,
            pages: vec![], // Pages don't matter for this test
            cumulative_rows: vec![100, 300, 450],
            buffer_offsets: vec![],
            buffer_sizes: vec![],
        };

        // Test find_page_for_row
        assert_eq!(info.find_page_for_row(0), Some(0)); // First row
        assert_eq!(info.find_page_for_row(50), Some(0)); // Middle of page 0
        assert_eq!(info.find_page_for_row(99), Some(0)); // Last row of page 0
        assert_eq!(info.find_page_for_row(100), Some(1)); // First row of page 1
        assert_eq!(info.find_page_for_row(299), Some(1)); // Last row of page 1
        assert_eq!(info.find_page_for_row(300), Some(2)); // First row of page 2
        assert_eq!(info.find_page_for_row(449), Some(2)); // Last row
        assert_eq!(info.find_page_for_row(450), None); // Out of range
        assert_eq!(info.find_page_for_row(1000), None); // Way out of range

        // Test num_rows
        assert_eq!(info.num_rows(), 450);
    }

    #[test]
    fn test_column_info_page_ranges() {
        let info = ColumnInfo {
            column_index: 0,
            pages: vec![],
            cumulative_rows: vec![100, 300, 450],
            buffer_offsets: vec![],
            buffer_sizes: vec![],
        };

        // Test find_pages_for_range
        assert_eq!(info.find_pages_for_range(0..100), 0..1); // Exactly page 0
        assert_eq!(info.find_pages_for_range(0..150), 0..2); // Page 0 and part of page 1
        assert_eq!(info.find_pages_for_range(50..350), 0..3); // All pages
        assert_eq!(info.find_pages_for_range(100..300), 1..2); // Exactly page 1
        assert_eq!(info.find_pages_for_range(300..450), 2..3); // Exactly page 2
    }

    #[test]
    fn test_page_layout_proto_roundtrip() {
        use crate::proto::encodings::compressive_encoding::Compression;
        use crate::proto::encodings::page_layout::Layout;
        use crate::proto::encodings::Flat;
        use crate::proto::{CompressiveEncoding, MiniBlockLayout, PageLayout};
        use prost::Message;

        // Create a MiniBlockLayout with Flat value compression
        let layout = PageLayout {
            layout: Some(Layout::MiniBlockLayout(MiniBlockLayout {
                rep_compression: None,
                def_compression: None,
                value_compression: Some(CompressiveEncoding {
                    compression: Some(Compression::Flat(Flat {
                        bits_per_value: 32,
                        data: None,
                    })),
                }),
                dictionary: None,
                num_dictionary_items: 0,
                layers: vec![],
                num_buffers: 1,
                repetition_index_depth: 0,
                num_items: 1000,
                has_large_chunk: false,
            })),
        };

        // Encode to bytes
        let mut buf = Vec::new();
        layout
            .encode(&mut buf)
            .expect("Failed to encode PageLayout");
        println!("Encoded PageLayout bytes: {:?}", buf);

        // Decode back
        let decoded = PageLayout::decode(buf.as_slice()).expect("Failed to decode PageLayout");

        match decoded.layout {
            Some(Layout::MiniBlockLayout(mb)) => {
                assert_eq!(mb.num_items, 1000);
                assert_eq!(mb.num_buffers, 1);
                let vc = mb
                    .value_compression
                    .expect("value_compression should exist");
                match vc.compression {
                    Some(Compression::Flat(flat)) => {
                        assert_eq!(flat.bits_per_value, 32);
                    }
                    other => panic!("Expected Flat compression, got {:?}", other),
                }
            }
            other => panic!("Expected MiniBlockLayout, got {:?}", other),
        }
    }

    #[test]
    fn test_page_layout_with_inline_bitpacking() {
        use crate::proto::encodings::compressive_encoding::Compression;
        use crate::proto::encodings::page_layout::Layout;
        use crate::proto::encodings::InlineBitpacking;
        use crate::proto::{CompressiveEncoding, MiniBlockLayout, PageLayout};
        use prost::Message;

        // Create a MiniBlockLayout with InlineBitpacking (commonly used by Lance)
        let layout = PageLayout {
            layout: Some(Layout::MiniBlockLayout(MiniBlockLayout {
                rep_compression: None,
                def_compression: None,
                value_compression: Some(CompressiveEncoding {
                    compression: Some(Compression::InlineBitpacking(InlineBitpacking {
                        uncompressed_bits_per_value: 32,
                        values: None,
                    })),
                }),
                dictionary: None,
                num_dictionary_items: 0,
                layers: vec![],
                num_buffers: 1,
                repetition_index_depth: 0,
                num_items: 1024,
                has_large_chunk: false,
            })),
        };

        // Encode to bytes
        let mut buf = Vec::new();
        layout
            .encode(&mut buf)
            .expect("Failed to encode PageLayout");
        println!(
            "InlineBitpacking PageLayout bytes ({} bytes): {:?}",
            buf.len(),
            buf
        );

        // Decode back
        let decoded = PageLayout::decode(buf.as_slice()).expect("Failed to decode PageLayout");

        match decoded.layout {
            Some(Layout::MiniBlockLayout(mb)) => {
                assert_eq!(mb.num_items, 1024);
                let vc = mb
                    .value_compression
                    .expect("value_compression should exist");
                match vc.compression {
                    Some(Compression::InlineBitpacking(bp)) => {
                        assert_eq!(bp.uncompressed_bits_per_value, 32);
                    }
                    other => panic!("Expected InlineBitpacking, got {:?}", other),
                }
            }
            other => panic!("Expected MiniBlockLayout, got {:?}", other),
        }
    }
}

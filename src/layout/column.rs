//! Lance column layout implementation.

use std::sync::Arc;

use vortex::array::{ArrayContext, ProstMetadata};
use vortex::dtype::DType;
use vortex::error::{vortex_bail, vortex_panic, VortexResult};
use vortex::layout::segments::{SegmentId, SegmentSource};
use vortex::layout::{
    vtable, LayoutChildType, LayoutChildren, LayoutEncodingRef, LayoutId, LayoutReaderRef,
    LayoutRef, VTable,
};
use vortex::session::VortexSession;

use crate::format::{CompactColumnMetadata, PageEncoding};
use crate::layout::reader::LanceColumnReader;

// Generate the VTable boilerplate types
vtable!(LanceColumn);

/// Metadata for serialization of Lance column layouts.
#[derive(Clone, prost::Message)]
pub struct LanceColumnMetadata {
    /// Serialized page offsets
    #[prost(uint64, repeated, tag = "1")]
    pub page_offsets: Vec<u64>,
    /// Serialized page sizes
    #[prost(uint64, repeated, tag = "2")]
    pub page_sizes: Vec<u64>,
    /// Serialized page row counts
    #[prost(uint64, repeated, tag = "3")]
    pub page_row_counts: Vec<u64>,
    /// Serialized page encodings (as bytes)
    #[prost(bytes = "vec", repeated, tag = "4")]
    pub page_encodings: Vec<Vec<u8>>,
    /// Number of buffers per page (for reconstructing per-page buffer info)
    #[prost(uint32, repeated, tag = "5")]
    pub buffer_counts: Vec<u32>,
    /// Flattened buffer offsets (all pages' buffer offsets concatenated)
    #[prost(uint64, repeated, tag = "6")]
    pub buffer_offsets_flat: Vec<u64>,
    /// Flattened buffer sizes (all pages' buffer sizes concatenated)
    #[prost(uint64, repeated, tag = "7")]
    pub buffer_sizes_flat: Vec<u64>,
}

impl VTable for LanceColumnVTable {
    type Layout = LanceColumnLayout;
    type Encoding = LanceColumnLayoutEncoding;
    type Metadata = ProstMetadata<LanceColumnMetadata>;

    fn id(_encoding: &Self::Encoding) -> LayoutId {
        LayoutId::new_ref("lortex.lance_column")
    }

    fn encoding(_layout: &Self::Layout) -> LayoutEncodingRef {
        LayoutEncodingRef::new_ref(LanceColumnLayoutEncoding.as_ref())
    }

    fn row_count(layout: &Self::Layout) -> u64 {
        layout.row_count
    }

    fn dtype(layout: &Self::Layout) -> &DType {
        &layout.dtype
    }

    fn metadata(layout: &Self::Layout) -> Self::Metadata {
        // Flatten buffer offsets and sizes for serialization
        let mut buffer_counts = Vec::with_capacity(layout.metadata.page_buffer_offsets.len());
        let mut buffer_offsets_flat = Vec::new();
        let mut buffer_sizes_flat = Vec::new();

        for (offsets, sizes) in layout.metadata.page_buffer_offsets.iter()
            .zip(layout.metadata.page_buffer_sizes.iter())
        {
            buffer_counts.push(offsets.len() as u32);
            buffer_offsets_flat.extend_from_slice(offsets);
            buffer_sizes_flat.extend_from_slice(sizes);
        }

        ProstMetadata(LanceColumnMetadata {
            page_offsets: layout.metadata.page_offsets.to_vec(),
            page_sizes: layout.metadata.page_sizes.to_vec(),
            page_row_counts: layout.metadata.page_row_counts.to_vec(),
            page_encodings: layout
                .metadata
                .page_encodings
                .iter()
                .map(|e| serialize_page_encoding(e))
                .collect(),
            buffer_counts,
            buffer_offsets_flat,
            buffer_sizes_flat,
        })
    }

    fn segment_ids(layout: &Self::Layout) -> Vec<SegmentId> {
        layout.segment_ids.clone()
    }

    fn nchildren(_layout: &Self::Layout) -> usize {
        // Lance column layout is a "smart leaf" - no children exposed to Vortex
        0
    }

    fn child(_layout: &Self::Layout, _idx: usize) -> VortexResult<LayoutRef> {
        vortex_bail!("LanceColumnLayout is a leaf layout with no children");
    }

    fn child_type(_layout: &Self::Layout, _idx: usize) -> LayoutChildType {
        vortex_panic!("LanceColumnLayout is a leaf layout with no children");
    }

    fn new_reader(
        layout: &Self::Layout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: &VortexSession,
    ) -> VortexResult<LayoutReaderRef> {
        Ok(Arc::new(LanceColumnReader::new(
            layout.clone(),
            name,
            segment_source,
            session.clone(),
        )))
    }

    fn build(
        _encoding: &Self::Encoding,
        dtype: &DType,
        row_count: u64,
        metadata: &LanceColumnMetadata,
        segment_ids: Vec<SegmentId>,
        _children: &dyn LayoutChildren,
        ctx: ArrayContext,
    ) -> VortexResult<Self::Layout> {
        // Rebuild the compact metadata from serialized form
        let cumulative_rows = compute_cumulative_rows(&metadata.page_row_counts);
        let page_encodings: Vec<PageEncoding> = metadata
            .page_encodings
            .iter()
            .map(|bytes| deserialize_page_encoding(bytes))
            .collect::<VortexResult<_>>()?;

        let num_pages = metadata.page_offsets.len();

        // Reconstruct per-page buffer offsets and sizes from flattened format
        let (page_buffer_offsets, page_buffer_sizes) = if !metadata.buffer_counts.is_empty() {
            // We have serialized buffer info - reconstruct it
            let mut offsets_vec: Vec<Arc<[u64]>> = Vec::with_capacity(num_pages);
            let mut sizes_vec: Vec<Arc<[u64]>> = Vec::with_capacity(num_pages);
            let mut flat_idx = 0usize;

            for &count in &metadata.buffer_counts {
                let count = count as usize;
                let page_offsets: Vec<u64> = metadata.buffer_offsets_flat[flat_idx..flat_idx + count].to_vec();
                let page_sizes: Vec<u64> = metadata.buffer_sizes_flat[flat_idx..flat_idx + count].to_vec();
                offsets_vec.push(Arc::from(page_offsets.as_slice()));
                sizes_vec.push(Arc::from(page_sizes.as_slice()));
                flat_idx += count;
            }

            (offsets_vec, sizes_vec)
        } else {
            // Fallback: no buffer info serialized (backward compatibility)
            // Treat each page as a single buffer
            let fallback_offsets: Vec<Arc<[u64]>> = (0..num_pages)
                .map(|_| Arc::from(vec![0u64].as_slice()))
                .collect();
            let fallback_sizes: Vec<Arc<[u64]>> = metadata
                .page_sizes
                .iter()
                .map(|&size| Arc::from(vec![size].as_slice()))
                .collect();
            (fallback_offsets, fallback_sizes)
        };

        let compact_metadata = CompactColumnMetadata {
            page_offsets: metadata.page_offsets.clone().into(),
            page_sizes: metadata.page_sizes.clone().into(),
            page_row_counts: metadata.page_row_counts.clone().into(),
            cumulative_rows: cumulative_rows.into(),
            page_encodings: page_encodings.into(),
            page_buffer_offsets: page_buffer_offsets.into(),
            page_buffer_sizes: page_buffer_sizes.into(),
        };

        Ok(LanceColumnLayout {
            row_count,
            dtype: dtype.clone(),
            metadata: Arc::new(compact_metadata),
            segment_ids,
            ctx,
        })
    }

    fn with_children(_layout: &mut Self::Layout, children: Vec<LayoutRef>) -> VortexResult<()> {
        if !children.is_empty() {
            vortex_bail!("LanceColumnLayout has no children, got {}", children.len());
        }
        Ok(())
    }
}

/// Encoding marker for Lance column layouts.
#[derive(Debug)]
pub struct LanceColumnLayoutEncoding;

/// A Vortex layout representing a Lance column.
///
/// This layout acts as a "smart leaf" in Vortex's layout tree:
/// - Reports 0 children to Vortex
/// - Internally manages multiple pages with different encodings
/// - Provides O(log N) row-to-page lookup
#[derive(Clone, Debug)]
pub struct LanceColumnLayout {
    /// Total number of rows in the column
    pub(crate) row_count: u64,
    /// Data type of the column
    pub(crate) dtype: DType,
    /// Compact column metadata (page offsets, sizes, encodings)
    pub(crate) metadata: Arc<CompactColumnMetadata>,
    /// Segment IDs for all pages
    pub(crate) segment_ids: Vec<SegmentId>,
    /// Array context for deserialization
    pub(crate) ctx: ArrayContext,
}

impl LanceColumnLayout {
    /// Create a new Lance column layout.
    pub fn new(
        row_count: u64,
        dtype: DType,
        metadata: Arc<CompactColumnMetadata>,
        segment_ids: Vec<SegmentId>,
        ctx: ArrayContext,
    ) -> Self {
        Self {
            row_count,
            dtype,
            metadata,
            segment_ids,
            ctx,
        }
    }

    /// Create a layout from column info and segment IDs.
    pub fn from_column_info(
        column_info: &crate::format::ColumnInfo,
        dtype: DType,
        ctx: ArrayContext,
    ) -> Self {
        let metadata = Arc::new(CompactColumnMetadata::from_column_info(column_info));
        let segment_ids: Vec<SegmentId> = (0..column_info.pages.len())
            .map(|i| SegmentId::from(i as u32))
            .collect();

        Self {
            row_count: column_info.num_rows(),
            dtype,
            metadata,
            segment_ids,
            ctx,
        }
    }

    /// Get the number of pages in this column.
    pub fn num_pages(&self) -> usize {
        self.metadata.page_offsets.len()
    }

    /// Find the page index containing a given row.
    pub fn find_page_for_row(&self, row: u64) -> Option<usize> {
        self.metadata.find_page_for_row(row)
    }

    /// Get the row range for a given page.
    pub fn page_row_range(&self, page_idx: usize) -> Option<std::ops::Range<u64>> {
        if page_idx >= self.num_pages() {
            return None;
        }
        let start = if page_idx == 0 {
            0
        } else {
            self.metadata.cumulative_rows[page_idx - 1]
        };
        let end = self.metadata.cumulative_rows[page_idx];
        Some(start..end)
    }

    /// Get the compact metadata.
    pub fn metadata(&self) -> &CompactColumnMetadata {
        &self.metadata
    }

    /// Get the array context.
    pub fn array_ctx(&self) -> &ArrayContext {
        &self.ctx
    }
}

/// Compute cumulative row counts from page row counts.
fn compute_cumulative_rows(page_row_counts: &[u64]) -> Vec<u64> {
    let mut cumulative = Vec::with_capacity(page_row_counts.len());
    let mut total = 0u64;
    for &count in page_row_counts {
        total += count;
        cumulative.push(total);
    }
    cumulative
}

/// Serialize a page encoding to bytes.
fn serialize_page_encoding(encoding: &PageEncoding) -> Vec<u8> {
    use prost::Message;

    match encoding {
        PageEncoding::MiniBlock(layout) => {
            let mut bytes = vec![0u8]; // Type tag for MiniBlock
            bytes.extend(layout.encode_to_vec());
            bytes
        }
        PageEncoding::FullZip(layout) => {
            let mut bytes = vec![1u8]; // Type tag for FullZip
            bytes.extend(layout.encode_to_vec());
            bytes
        }
        PageEncoding::AllNull(layout) => {
            let mut bytes = vec![2u8]; // Type tag for AllNull
            bytes.extend(layout.encode_to_vec());
            bytes
        }
        PageEncoding::Blob(layout) => {
            let mut bytes = vec![3u8]; // Type tag for Blob
            bytes.extend(layout.encode_to_vec());
            bytes
        }
        PageEncoding::Constant(layout) => {
            let mut bytes = vec![4u8]; // Type tag for Constant
            bytes.extend(layout.encode_to_vec());
            bytes
        }
    }
}

/// Deserialize a page encoding from bytes.
fn deserialize_page_encoding(bytes: &[u8]) -> VortexResult<PageEncoding> {
    use prost::Message;

    if bytes.is_empty() {
        vortex_bail!("Empty page encoding bytes");
    }

    let type_tag = bytes[0];
    let data = &bytes[1..];

    match type_tag {
        0 => {
            let layout = crate::proto::MiniBlockLayout::decode(data).map_err(|e| {
                vortex::error::vortex_err!("Failed to decode MiniBlockLayout: {}", e)
            })?;
            Ok(PageEncoding::MiniBlock(layout))
        }
        1 => {
            let layout = crate::proto::FullZipLayout::decode(data)
                .map_err(|e| vortex::error::vortex_err!("Failed to decode FullZipLayout: {}", e))?;
            Ok(PageEncoding::FullZip(layout))
        }
        2 => {
            let layout = crate::proto::AllNullLayout::decode(data)
                .map_err(|e| vortex::error::vortex_err!("Failed to decode AllNullLayout: {}", e))?;
            Ok(PageEncoding::AllNull(layout))
        }
        3 => {
            let layout = crate::proto::encodings::BlobLayout::decode(data)
                .map_err(|e| vortex::error::vortex_err!("Failed to decode BlobLayout: {}", e))?;
            Ok(PageEncoding::Blob(layout))
        }
        4 => {
            let layout = crate::proto::encodings::ConstantLayout::decode(data)
                .map_err(|e| vortex::error::vortex_err!("Failed to decode ConstantLayout: {}", e))?;
            Ok(PageEncoding::Constant(layout))
        }
        _ => vortex_bail!("Unknown page encoding type tag: {}", type_tag),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::PageEncoding;
    use crate::proto::AllNullLayout;

    #[test]
    fn test_cumulative_rows() {
        let counts = vec![100, 200, 150];
        let cumulative = compute_cumulative_rows(&counts);
        assert_eq!(cumulative, vec![100, 300, 450]);
    }

    #[test]
    fn test_page_encoding_roundtrip() {
        let original = PageEncoding::AllNull(AllNullLayout { layers: vec![] });
        let bytes = serialize_page_encoding(&original);
        let decoded = deserialize_page_encoding(&bytes).unwrap();

        match decoded {
            PageEncoding::AllNull(_) => {}
            _ => panic!("Expected AllNull encoding"),
        }
    }
}

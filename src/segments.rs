//! Virtual segment source for Lance files.
//!
//! This module provides `LanceSegmentSource`, which implements the Vortex
//! `SegmentSource` trait for efficient O(1) page lookup in Lance files.
//!
//! # Architecture
//!
//! Instead of using a HashMap to map segment IDs to byte ranges, we use
//! compact vectors of page offsets and sizes. The `SegmentId` is interpreted
//! directly as a page index, giving O(1) lookup time.
//!
//! # Example
//!
//! ```ignore
//! use lortex::segments::LanceSegmentSource;
//! use lortex::format::CompactColumnMetadata;
//!
//! // Create a segment source from column metadata
//! let source = LanceSegmentSource::new(reader, metadata);
//!
//! // Request a page by its index
//! let buffer = source.request(SegmentId::from(0)).await?;
//! ```

use std::sync::Arc;

use futures::FutureExt;
use vortex::array::buffer::BufferHandle;
use vortex::buffer::Alignment;
use vortex::error::vortex_err;
use vortex::io::VortexReadAt;
use vortex::layout::segments::{SegmentFuture, SegmentId, SegmentSource};

use crate::format::CompactColumnMetadata;

/// A segment source for reading Lance file pages.
///
/// This implementation maps `SegmentId` directly to page indices, providing
/// O(1) lookup for page byte ranges. It wraps a `VortexReadAt` implementation
/// for the actual I/O.
///
/// # Design
///
/// Unlike typical segment sources that use a HashMap, `LanceSegmentSource`
/// stores page metadata in compact vectors. This design:
///
/// - Avoids allocating millions of HashMap entries for large files
/// - Provides O(1) lookup via direct vector indexing
/// - Shares metadata with `LanceColumnLayout` (single allocation)
///
/// # SegmentId Semantics
///
/// For `LanceSegmentSource`, a `SegmentId` represents a page index within
/// the column. The segment source will read all buffers for that page.
pub struct LanceSegmentSource<R: VortexReadAt> {
    /// The underlying reader for fetching bytes from storage
    reader: R,
    /// Compact column metadata with page offsets/sizes
    metadata: Arc<CompactColumnMetadata>,
}

impl<R: VortexReadAt> LanceSegmentSource<R> {
    /// Create a new segment source for a Lance column.
    ///
    /// # Arguments
    ///
    /// * `reader` - The I/O reader for fetching bytes from storage
    /// * `metadata` - Compact column metadata containing page offsets/sizes
    pub fn new(reader: R, metadata: Arc<CompactColumnMetadata>) -> Self {
        Self { reader, metadata }
    }

    /// Create a new segment source from page offset/size vectors directly.
    ///
    /// This is useful when you have the vectors but haven't created a
    /// `CompactColumnMetadata` struct.
    pub fn from_vectors(reader: R, page_offsets: Arc<[u64]>, page_sizes: Arc<[u64]>) -> Self {
        // Create simple buffer info: each page is treated as a single buffer
        let num_pages = page_offsets.len();
        let page_buffer_offsets: Vec<Arc<[u64]>> = (0..num_pages)
            .map(|_| Arc::from(vec![0u64].as_slice()))
            .collect();
        let page_buffer_sizes: Vec<Arc<[u64]>> = page_sizes
            .iter()
            .map(|&size| Arc::from(vec![size].as_slice()))
            .collect();

        Self {
            reader,
            metadata: Arc::new(CompactColumnMetadata {
                page_offsets,
                page_sizes,
                page_row_counts: Arc::new([]),
                cumulative_rows: Arc::new([]),
                page_encodings: Arc::new([]),
                page_buffer_offsets: page_buffer_offsets.into(),
                page_buffer_sizes: page_buffer_sizes.into(),
            }),
        }
    }

    /// Get the number of pages (segments) in this source.
    pub fn num_pages(&self) -> usize {
        self.metadata.page_offsets.len()
    }

    /// Get the byte range for a given page index.
    pub fn page_range(&self, page_idx: usize) -> Option<std::ops::Range<u64>> {
        if page_idx >= self.metadata.page_offsets.len() {
            return None;
        }
        let offset = self.metadata.page_offsets[page_idx];
        let size = self.metadata.page_sizes[page_idx];
        Some(offset..offset + size)
    }

    /// Get the metadata for this segment source.
    pub fn metadata(&self) -> &Arc<CompactColumnMetadata> {
        &self.metadata
    }
}

impl<R: VortexReadAt + Clone> LanceSegmentSource<R> {
    /// Request multiple pages with I/O coalescing.
    ///
    /// This method coalesces adjacent or nearby page reads into fewer larger I/O
    /// operations, significantly improving random access performance.
    ///
    /// # Arguments
    ///
    /// * `page_indices` - The page indices to read (will be deduplicated and sorted)
    ///
    /// # Returns
    ///
    /// A map from page index to its buffer.
    pub async fn request_batch(
        &self,
        page_indices: &[usize],
    ) -> vortex::error::VortexResult<std::collections::HashMap<usize, vortex::buffer::ByteBuffer>>
    {
        use std::collections::HashMap;
        use vortex::error::VortexResult;

        if page_indices.is_empty() {
            return Ok(HashMap::new());
        }

        let num_pages = self.metadata.page_offsets.len();

        // Deduplicate and sort page indices
        let mut sorted_indices: Vec<usize> = page_indices
            .iter()
            .copied()
            .filter(|&idx| idx < num_pages)
            .collect();
        sorted_indices.sort_unstable();
        sorted_indices.dedup();

        if sorted_indices.is_empty() {
            return Ok(HashMap::new());
        }

        // Coalescing parameters
        // Maximum gap between pages to coalesce (4KB)
        const MAX_GAP: u64 = 4096;
        // Maximum single read size (16MB)
        const MAX_READ_SIZE: u64 = 16 * 1024 * 1024;

        // Build coalesced read groups
        let mut groups: Vec<(u64, u64, Vec<usize>)> = Vec::new(); // (start, end, page_indices)

        for &page_idx in &sorted_indices {
            let page_start = self.metadata.page_offsets[page_idx];
            let page_size = self.metadata.page_sizes[page_idx];
            let page_end = page_start + page_size;

            if let Some((group_start, group_end, group_pages)) = groups.last_mut() {
                // Check if this page can be coalesced with the current group
                let gap = page_start.saturating_sub(*group_end);
                let new_size = page_end - *group_start;

                if gap <= MAX_GAP && new_size <= MAX_READ_SIZE {
                    // Extend the current group
                    *group_end = page_end;
                    group_pages.push(page_idx);
                    continue;
                }
            }

            // Start a new group
            groups.push((page_start, page_end, vec![page_idx]));
        }

        // Execute coalesced reads in parallel
        let read_futures: Vec<_> = groups
            .into_iter()
            .map(|(start, end, pages)| {
                let reader = self.reader.clone();
                let metadata = self.metadata.clone();
                async move {
                    let size = (end - start) as usize;
                    // Use 64-byte alignment for SIMD operations
                    let buffer = reader
                        .read_at(start, size, Alignment::new(64))
                        .await?;

                    // Split the buffer into individual pages
                    let mut page_buffers: Vec<(usize, vortex::buffer::ByteBuffer)> =
                        Vec::with_capacity(pages.len());

                    for page_idx in pages {
                        let page_start = metadata.page_offsets[page_idx];
                        let page_size = metadata.page_sizes[page_idx] as usize;
                        let offset_in_buffer = (page_start - start) as usize;

                        // Slice the buffer for this page
                        let page_buffer = buffer.slice(offset_in_buffer..offset_in_buffer + page_size);
                        page_buffers.push((page_idx, page_buffer));
                    }

                    VortexResult::Ok(page_buffers)
                }
            })
            .collect();

        let results = futures::future::try_join_all(read_futures).await?;

        // Collect into HashMap
        let mut result_map: HashMap<usize, vortex::buffer::ByteBuffer> = HashMap::new();
        for page_buffers in results {
            for (page_idx, buffer) in page_buffers {
                result_map.insert(page_idx, buffer);
            }
        }

        Ok(result_map)
    }

    /// Request arbitrary byte ranges with I/O coalescing.
    ///
    /// This method coalesces nearby byte ranges into fewer larger I/O operations,
    /// enabling sub-page granularity reads for sparse access patterns.
    ///
    /// # Arguments
    ///
    /// * `ranges` - List of (id, byte_range) tuples. The id is passed through for result mapping.
    ///
    /// # Returns
    ///
    /// A map from id to its buffer.
    pub async fn request_byte_ranges<Id: Ord + Copy + Send>(
        &self,
        ranges: &[(Id, std::ops::Range<u64>)],
    ) -> vortex::error::VortexResult<std::collections::BTreeMap<Id, vortex::buffer::ByteBuffer>>
    {
        use std::collections::BTreeMap;
        use vortex::error::VortexResult;

        if ranges.is_empty() {
            return Ok(BTreeMap::new());
        }

        // Sort ranges by start offset for coalescing
        let mut sorted_ranges: Vec<(Id, std::ops::Range<u64>)> = ranges.to_vec();
        sorted_ranges.sort_by_key(|(_, r)| r.start);

        // Coalescing parameters
        const MAX_GAP: u64 = 4096; // 4KB gap
        const MAX_READ_SIZE: u64 = 16 * 1024 * 1024; // 16MB max read

        // Build coalesced read groups
        // (start, end, list of (id, offset_in_group, length))
        let mut groups: Vec<(u64, u64, Vec<(Id, usize, usize)>)> = Vec::new();

        for (id, range) in sorted_ranges {
            let range_start = range.start;
            let range_len = (range.end - range.start) as usize;

            if let Some((group_start, group_end, group_items)) = groups.last_mut() {
                let gap = range_start.saturating_sub(*group_end);
                let new_size = range.end - *group_start;

                if gap <= MAX_GAP && new_size <= MAX_READ_SIZE {
                    // Extend current group
                    let offset_in_group = (range_start - *group_start) as usize;
                    group_items.push((id, offset_in_group, range_len));
                    *group_end = range.end;
                    continue;
                }
            }

            // Start new group
            groups.push((range_start, range.end, vec![(id, 0, range_len)]));
        }

        // Execute coalesced reads in parallel
        let read_futures: Vec<_> = groups
            .into_iter()
            .map(|(start, end, items)| {
                let reader = self.reader.clone();
                async move {
                    let size = (end - start) as usize;
                    let buffer = reader
                        .read_at(start, size, Alignment::new(64))
                        .await?;

                    // Split buffer into individual ranges
                    let mut results: Vec<(Id, vortex::buffer::ByteBuffer)> =
                        Vec::with_capacity(items.len());

                    for (id, offset, length) in items {
                        let slice = buffer.slice(offset..offset + length);
                        results.push((id, slice));
                    }

                    VortexResult::Ok(results)
                }
            })
            .collect();

        let results = futures::future::try_join_all(read_futures).await?;

        // Collect into BTreeMap
        let mut result_map: BTreeMap<Id, vortex::buffer::ByteBuffer> = BTreeMap::new();
        for group_results in results {
            for (id, buffer) in group_results {
                result_map.insert(id, buffer);
            }
        }

        Ok(result_map)
    }
}

impl<R: VortexReadAt + Clone> SegmentSource for LanceSegmentSource<R> {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let page_idx = *id as usize;
        let num_pages = self.metadata.page_offsets.len();

        // Check bounds - capture all needed values before creating the future
        if page_idx >= num_pages {
            return async move {
                Err(vortex_err!(
                    "Segment {} out of range (max {})",
                    page_idx,
                    num_pages
                ))
            }
            .boxed();
        }

        // O(1) lookup
        let offset = self.metadata.page_offsets[page_idx];
        let size = self.metadata.page_sizes[page_idx];

        // Clone the reader for the async block
        let reader = self.reader.clone();

        async move {
            // Read the page data with 64-byte alignment for SIMD operations
            let buffer = reader
                .read_at(offset, size as usize, Alignment::new(64))
                .await?;

            Ok(BufferHandle::Host(buffer))
        }
        .boxed()
    }
}

impl<R: VortexReadAt + Clone + Send + Sync + 'static> crate::layout::BatchSegmentSource
    for LanceSegmentSource<R>
{
    fn request_batch(
        &self,
        page_indices: &[usize],
    ) -> futures::future::BoxFuture<
        '_,
        vortex::error::VortexResult<std::collections::HashMap<usize, vortex::buffer::ByteBuffer>>,
    > {
        let page_indices = page_indices.to_vec();
        async move { self.request_batch(&page_indices).await }.boxed()
    }
}

/// A multi-column segment source that handles segments across multiple columns.
///
/// In a Lance file, each column has its own set of pages. This struct wraps
/// multiple `LanceSegmentSource` instances, one per column, and routes
/// segment requests to the appropriate column.
///
/// # SegmentId Encoding
///
/// The `SegmentId` is encoded as: `(column_index << 24) | page_index`
///
/// This allows up to 256 columns and 16M pages per column, which should be
/// sufficient for most use cases.
pub struct MultiColumnSegmentSource<R: VortexReadAt> {
    /// Per-column segment sources
    columns: Vec<LanceSegmentSource<R>>,
}

impl<R: VortexReadAt> MultiColumnSegmentSource<R> {
    /// Create a multi-column segment source.
    pub fn new(columns: Vec<LanceSegmentSource<R>>) -> Self {
        Self { columns }
    }

    /// Number of columns.
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// Encode a (column_index, page_index) pair into a SegmentId.
    pub fn encode_segment_id(column_idx: usize, page_idx: usize) -> SegmentId {
        let id = ((column_idx as u32) << 24) | (page_idx as u32 & 0x00FF_FFFF);
        SegmentId::from(id)
    }

    /// Decode a SegmentId into (column_index, page_index).
    pub fn decode_segment_id(id: SegmentId) -> (usize, usize) {
        let raw = *id;
        let column_idx = (raw >> 24) as usize;
        let page_idx = (raw & 0x00FF_FFFF) as usize;
        (column_idx, page_idx)
    }
}

impl<R: VortexReadAt + Clone> SegmentSource for MultiColumnSegmentSource<R> {
    fn request(&self, id: SegmentId) -> SegmentFuture {
        let (column_idx, page_idx) = Self::decode_segment_id(id);
        let num_columns = self.columns.len();

        if column_idx >= num_columns {
            return async move {
                Err(vortex_err!(
                    "Column {} out of range (max {})",
                    column_idx,
                    num_columns
                ))
            }
            .boxed();
        }

        // Delegate to the column's segment source
        self.columns[column_idx].request(SegmentId::from(page_idx as u32))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::FutureExt;
    use vortex::array::buffer::BufferHandle;
    use vortex::buffer::Alignment;
    use vortex::buffer::ByteBuffer;
    use vortex::error::VortexResult;
    use vortex::io::VortexReadAt;
    use vortex::layout::segments::{SegmentId, SegmentSource};

    use super::*;

    /// A simple in-memory reader for testing.
    #[derive(Clone)]
    struct TestReader {
        data: Arc<Vec<u8>>,
    }

    impl TestReader {
        fn new(data: Vec<u8>) -> Self {
            Self {
                data: Arc::new(data),
            }
        }
    }

    impl VortexReadAt for TestReader {
        fn read_at(
            &self,
            offset: u64,
            length: usize,
            _alignment: Alignment,
        ) -> futures::future::BoxFuture<'static, VortexResult<ByteBuffer>> {
            let data = self.data.clone();
            async move {
                let start = offset as usize;
                let end = start + length;
                if end > data.len() {
                    return Err(vortex::error::vortex_err!(
                        "Read beyond end of data: {} > {}",
                        end,
                        data.len()
                    ));
                }
                Ok(ByteBuffer::copy_from(&data[start..end]))
            }
            .boxed()
        }

        fn size(&self) -> futures::future::BoxFuture<'static, VortexResult<u64>> {
            let len = self.data.len() as u64;
            async move { Ok(len) }.boxed()
        }
    }

    #[tokio::test]
    async fn test_segment_source_basic() {
        // Create test data: 3 pages at different offsets
        // Page 0: bytes 0-9 (10 bytes, content "PAGE0....")
        // Page 1: bytes 10-24 (15 bytes, content "PAGE1..........")
        // Page 2: bytes 25-34 (10 bytes, content "PAGE2.....")
        let mut data = vec![0u8; 35];
        data[0..5].copy_from_slice(b"PAGE0");
        data[10..15].copy_from_slice(b"PAGE1");
        data[25..30].copy_from_slice(b"PAGE2");

        let reader = TestReader::new(data);

        let source = LanceSegmentSource::from_vectors(
            reader,
            vec![0, 10, 25].into(),  // offsets
            vec![10, 15, 10].into(), // sizes
        );

        assert_eq!(source.num_pages(), 3);

        // Read page 0
        let result = source.request(SegmentId::from(0)).await.unwrap();
        if let BufferHandle::Host(buf) = result {
            assert_eq!(buf.len(), 10);
            assert_eq!(&buf[0..5], b"PAGE0");
        } else {
            panic!("Expected Host buffer");
        }

        // Read page 1
        let result = source.request(SegmentId::from(1)).await.unwrap();
        if let BufferHandle::Host(buf) = result {
            assert_eq!(buf.len(), 15);
            assert_eq!(&buf[0..5], b"PAGE1");
        } else {
            panic!("Expected Host buffer");
        }

        // Read page 2
        let result = source.request(SegmentId::from(2)).await.unwrap();
        if let BufferHandle::Host(buf) = result {
            assert_eq!(buf.len(), 10);
            assert_eq!(&buf[0..5], b"PAGE2");
        } else {
            panic!("Expected Host buffer");
        }
    }

    #[tokio::test]
    async fn test_segment_source_out_of_bounds() {
        let reader = TestReader::new(vec![0u8; 100]);

        let source = LanceSegmentSource::from_vectors(
            reader,
            vec![0, 50].into(), // 2 pages
            vec![50, 50].into(),
        );

        // Page 3 doesn't exist
        let result = source.request(SegmentId::from(3)).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("out of range"));
    }

    #[test]
    fn test_page_range() {
        let reader = TestReader::new(vec![0u8; 100]);

        let source = LanceSegmentSource::from_vectors(
            reader,
            vec![0, 50, 75].into(),
            vec![50, 25, 25].into(),
        );

        assert_eq!(source.page_range(0), Some(0..50));
        assert_eq!(source.page_range(1), Some(50..75));
        assert_eq!(source.page_range(2), Some(75..100));
        assert_eq!(source.page_range(3), None);
    }

    #[test]
    fn test_multi_column_segment_id_encoding() {
        // Test encoding/decoding
        let id = MultiColumnSegmentSource::<TestReader>::encode_segment_id(5, 1000);
        let (col, page) = MultiColumnSegmentSource::<TestReader>::decode_segment_id(id);
        assert_eq!(col, 5);
        assert_eq!(page, 1000);

        // Test edge cases
        let id = MultiColumnSegmentSource::<TestReader>::encode_segment_id(255, 16777215);
        let (col, page) = MultiColumnSegmentSource::<TestReader>::decode_segment_id(id);
        assert_eq!(col, 255);
        assert_eq!(page, 16777215);

        // Test zero
        let id = MultiColumnSegmentSource::<TestReader>::encode_segment_id(0, 0);
        let (col, page) = MultiColumnSegmentSource::<TestReader>::decode_segment_id(id);
        assert_eq!(col, 0);
        assert_eq!(page, 0);
    }

    #[tokio::test]
    async fn test_multi_column_segment_source() {
        // Create test data for 2 columns
        // Column 0: pages at [0-9, 10-19]
        // Column 1: pages at [20-29]
        let mut data = vec![0u8; 30];
        data[0..4].copy_from_slice(b"C0P0");
        data[10..14].copy_from_slice(b"C0P1");
        data[20..24].copy_from_slice(b"C1P0");

        let reader = TestReader::new(data);

        let col0 = LanceSegmentSource::from_vectors(
            reader.clone(),
            vec![0, 10].into(),
            vec![10, 10].into(),
        );
        let col1 =
            LanceSegmentSource::from_vectors(reader.clone(), vec![20].into(), vec![10].into());

        let multi = MultiColumnSegmentSource::new(vec![col0, col1]);

        // Read column 0, page 0
        let id = MultiColumnSegmentSource::<TestReader>::encode_segment_id(0, 0);
        let result = multi.request(id).await.unwrap();
        if let BufferHandle::Host(buf) = result {
            assert_eq!(&buf[0..4], b"C0P0");
        }

        // Read column 0, page 1
        let id = MultiColumnSegmentSource::<TestReader>::encode_segment_id(0, 1);
        let result = multi.request(id).await.unwrap();
        if let BufferHandle::Host(buf) = result {
            assert_eq!(&buf[0..4], b"C0P1");
        }

        // Read column 1, page 0
        let id = MultiColumnSegmentSource::<TestReader>::encode_segment_id(1, 0);
        let result = multi.request(id).await.unwrap();
        if let BufferHandle::Host(buf) = result {
            assert_eq!(&buf[0..4], b"C1P0");
        }
    }
}

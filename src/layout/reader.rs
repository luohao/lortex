//! Lance column reader implementing `LayoutReader`.

use std::collections::BTreeSet;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use futures::future::{BoxFuture, Shared};
use futures::FutureExt;
use tokio::sync::RwLock;
use vortex::array::arrays::ChunkedArray;
use vortex::array::buffer::BufferHandle;
use vortex::array::expr::Expression;
use vortex::array::MaskFuture;
use vortex::array::{ArrayRef, IntoArray};
use vortex::buffer::ByteBuffer;
use vortex::compute::filter;
use vortex::dtype::{DType, FieldMask};
use vortex::error::{vortex_bail, vortex_err, VortexError, VortexExpect, VortexResult};
use vortex::layout::segments::SegmentSource;
use vortex::layout::LayoutReader;
use vortex::mask::Mask;
use vortex::session::VortexSession;

use crate::format::PageEncoding;
use crate::layout::column::LanceColumnLayout;

/// Shared future type for page arrays.
pub type SharedPageFuture = Shared<BoxFuture<'static, Result<ArrayRef, Arc<VortexError>>>>;

/// Cache for decoded page arrays.
pub type PageCache = Arc<RwLock<HashMap<usize, SharedPageFuture>>>;

/// Reader for Lance column layouts.
pub struct LanceColumnReader {
    layout: LanceColumnLayout,
    name: Arc<str>,
    segment_source: Arc<dyn SegmentSource>,
    /// Concrete segment source for batch I/O (optional, used when available)
    batch_segment_source: Option<Arc<dyn BatchSegmentSource>>,
    session: VortexSession,
    /// Cache for decoded pages, shared across filter and projection to avoid duplicate decodes.
    page_cache: PageCache,
}

/// Trait for segment sources that support batch I/O.
pub trait BatchSegmentSource: Send + Sync {
    /// Request multiple pages with I/O coalescing.
    fn request_batch(
        &self,
        page_indices: &[usize],
    ) -> BoxFuture<'_, VortexResult<std::collections::HashMap<usize, ByteBuffer>>>;
}

impl LanceColumnReader {
    /// Create a new Lance column reader.
    pub fn new(
        layout: LanceColumnLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self {
            layout,
            name,
            segment_source,
            batch_segment_source: None,
            session,
            page_cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Create a new Lance column reader with batch I/O support.
    pub fn with_batch_source(
        layout: LanceColumnLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        batch_segment_source: Arc<dyn BatchSegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self {
            layout,
            name,
            segment_source,
            batch_segment_source: Some(batch_segment_source),
            session,
            page_cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Clone this reader (preserving batch_segment_source and page_cache for shared state).
    fn clone_reader(&self) -> Self {
        Self {
            layout: self.layout.clone(),
            name: self.name.clone(),
            segment_source: self.segment_source.clone(),
            batch_segment_source: self.batch_segment_source.clone(),
            session: self.session.clone(),
            page_cache: self.page_cache.clone(),
        }
    }

    /// Take specific indices from a page using optimized sparse access.
    ///
    /// Only decodes the chunks containing the requested values, avoiding full page decode.
    pub async fn take_page_indices(&self, page_idx: usize, indices: &[u64]) -> VortexResult<ArrayRef> {
        let num_pages = self.layout.num_pages();
        if page_idx >= num_pages {
            vortex_bail!("Page index {} out of range (max {})", page_idx, num_pages);
        }

        let segment_id = self.layout.segment_ids[page_idx];
        let page_encoding = &self.layout.metadata.page_encodings[page_idx];
        let row_range = self
            .layout
            .page_row_range(page_idx)
            .ok_or_else(|| vortex_err!("Invalid page row range"))?;
        let num_rows = row_range.end - row_range.start;

        // Fetch page data
        let buffer_handle = self.segment_source.request(segment_id).await?;
        let page_buffer = match buffer_handle {
            BufferHandle::Host(buf) => buf,
            _ => vortex_bail!("Expected host buffer for page data"),
        };

        // Use optimized take for MiniBlock encoding
        match page_encoding {
            PageEncoding::MiniBlock(layout) => {
                let base_offset = self.layout.metadata.page_buffer_offsets[page_idx]
                    .first()
                    .copied()
                    .unwrap_or(0);
                let buffers: Vec<(u64, u64)> = self.layout.metadata.page_buffer_offsets[page_idx]
                    .iter()
                    .zip(self.layout.metadata.page_buffer_sizes[page_idx].iter())
                    .map(|(&offset, &size)| (offset - base_offset, size))
                    .collect();

                let decoder = crate::decode::MiniBlockDecoder::new(layout.clone());
                decoder.take_page_indices(
                    &page_buffer,
                    num_rows,
                    &buffers,
                    indices,
                    Some(&self.layout.dtype),
                )
            }
            _ => {
                // Fall back to full decode + take for other encodings
                let decoded = decode_page(
                    page_encoding,
                    &page_buffer,
                    num_rows,
                    &self.layout,
                    page_idx,
                )?;
                let indices_array =
                    vortex::array::arrays::PrimitiveArray::from_iter(indices.iter().copied());
                vortex::compute::take(&decoded, &indices_array.into_array())
            }
        }
    }

    /// Read and decode a single page with caching.
    ///
    /// Uses a shared future cache to deduplicate page reads across filter and projection.
    /// If the page is already being read or has been read, returns the cached result.
    async fn read_page(&self, page_idx: usize) -> VortexResult<ArrayRef> {
        let num_pages = self.layout.num_pages();
        if page_idx >= num_pages {
            vortex_bail!("Page index {} out of range (max {})", page_idx, num_pages);
        }

        // Check cache first (read lock)
        {
            let cache = self.page_cache.read().await;
            if let Some(shared_future) = cache.get(&page_idx) {
                // Found a cached future - await it
                return shared_future
                    .clone()
                    .await
                    .map_err(|e| vortex_err!("{}", e));
            }
        }

        // Not in cache - need to create a new future (write lock)
        let shared_future = {
            let mut cache = self.page_cache.write().await;
            // Double-check after acquiring write lock (another task may have inserted)
            if let Some(shared_future) = cache.get(&page_idx) {
                shared_future.clone()
            } else {
                // Create the decode future
                let reader = self.clone_reader();
                let future = async move {
                    reader
                        .read_page_uncached(page_idx)
                        .await
                        .map_err(Arc::new)
                }
                .boxed()
                .shared();

                cache.insert(page_idx, future.clone());
                future
            }
        };

        // Await the shared future outside the lock
        shared_future.await.map_err(|e| vortex_err!("{}", e))
    }

    /// Internal: read and decode a page without caching.
    async fn read_page_uncached(&self, page_idx: usize) -> VortexResult<ArrayRef> {
        let segment_id = self.layout.segment_ids[page_idx];
        let page_encoding = &self.layout.metadata.page_encodings[page_idx];
        let row_range = self
            .layout
            .page_row_range(page_idx)
            .ok_or_else(|| vortex_err!("Invalid page row range"))?;
        let num_rows = row_range.end - row_range.start;

        // Fetch page data
        let buffer_handle = self.segment_source.request(segment_id).await?;
        let page_buffer = match buffer_handle {
            BufferHandle::Host(buf) => buf,
            _ => vortex_bail!("Expected host buffer for page data"),
        };

        // Decode using zero-copy ByteBuffer path
        let decoded = decode_page(
            page_encoding,
            &page_buffer,
            num_rows,
            &self.layout,
            page_idx,
        )?;

        // Cast to expected dtype if different from decoded type
        // This handles type conversions (u64->f64, u64->i64) and nullability
        let target_dtype = &self.layout.dtype;
        if decoded.dtype() == target_dtype {
            return Ok(decoded);
        }

        // Try standard cast - handles numeric conversions and nullability
        vortex::compute::cast(&decoded, target_dtype)
    }

    /// Take specific indices from a row range using optimized sparse access.
    ///
    /// For small numbers of indices, this only decodes the chunks containing
    /// the requested values, avoiding full page decode.
    async fn take_indices_for_range(
        &self,
        row_range: Range<u64>,
        indices: &[u64],
    ) -> VortexResult<ArrayRef> {
        if indices.is_empty() {
            return Ok(ChunkedArray::try_new(vec![], self.layout.dtype.clone())?.into_array());
        }

        // Group indices by page
        let mut page_indices: std::collections::BTreeMap<usize, Vec<u64>> =
            std::collections::BTreeMap::new();

        for &idx in indices {
            let global_idx = row_range.start + idx;
            if let Some(page_idx) = self.layout.find_page_for_row(global_idx) {
                let page_start = self
                    .layout
                    .page_row_range(page_idx)
                    .map(|r| r.start)
                    .unwrap_or(0);
                let local_idx = global_idx - page_start;
                page_indices.entry(page_idx).or_default().push(local_idx);
            }
        }

        // Read needed pages in parallel with optimized take
        let target_dtype = self.layout.dtype.clone();
        let page_futures: Vec<_> = page_indices
            .into_iter()
            .map(|(page_idx, local_indices)| {
                let reader = self.clone_reader();
                let dtype = target_dtype.clone();
                async move {
                    let arr = reader.take_page_indices(page_idx, &local_indices).await?;
                    // Cast to target dtype if needed
                    if arr.dtype() == &dtype {
                        Ok(arr)
                    } else {
                        vortex::compute::cast(&arr, &dtype)
                    }
                }
            })
            .collect();

        let arrays = futures::future::try_join_all(page_futures).await?;

        if arrays.is_empty() {
            return Ok(ChunkedArray::try_new(vec![], self.layout.dtype.clone())?.into_array());
        }

        if arrays.len() == 1 {
            return Ok(arrays.into_iter().next().unwrap());
        }

        // Combine results
        Ok(ChunkedArray::try_new(arrays, self.layout.dtype.clone())?.into_array())
    }

    /// Read pages for a row range.
    ///
    /// Pages are read in parallel for improved I/O throughput.
    /// Uses batch I/O when available for coalesced reads.
    /// For small row ranges, uses optimized sparse take to avoid decoding entire pages.
    async fn read_pages_for_range(&self, row_range: Range<u64>) -> VortexResult<ArrayRef> {
        if row_range.is_empty() {
            // Return empty array of the correct type
            return Ok(ChunkedArray::try_new(vec![], self.layout.dtype.clone())?.into_array());
        }

        // For small row ranges, use optimized sparse take
        // This avoids decoding entire pages when we only need a few values
        const SPARSE_READ_THRESHOLD: u64 = 64;
        let range_len = row_range.end - row_range.start;
        if range_len <= SPARSE_READ_THRESHOLD {
            let indices: Vec<u64> = (0..range_len).collect();
            return self.take_indices_for_range(row_range, &indices).await;
        }

        // Find pages that overlap with the row range
        let start_page = self.layout.find_page_for_row(row_range.start).unwrap_or(0);
        let end_page = self
            .layout
            .find_page_for_row(row_range.end.saturating_sub(1))
            .map(|p| p + 1)
            .unwrap_or(self.layout.num_pages());

        let page_indices: Vec<usize> = (start_page..end_page).collect();

        // Use batch I/O when available for coalesced reads
        let arrays = if self.batch_segment_source.is_some() {
            let batch_source = self.batch_segment_source.as_ref().unwrap();
            // Batch I/O: single coalesced read for all pages
            let page_buffers = batch_source.request_batch(&page_indices).await?;

            // Decode pages synchronously (decode is CPU-bound, not I/O-bound)
            let mut arrays = Vec::with_capacity(page_indices.len());
            for &page_idx in &page_indices {
                let page_buffer = page_buffers
                    .get(&page_idx)
                    .ok_or_else(|| vortex_err!("Missing page buffer for page {}", page_idx))?;
                let page_encoding = &self.layout.metadata.page_encodings[page_idx];
                let row_range = self
                    .layout
                    .page_row_range(page_idx)
                    .ok_or_else(|| vortex_err!("Invalid page row range"))?;
                let num_rows = row_range.end - row_range.start;

                let decoded = decode_page(page_encoding, page_buffer, num_rows, &self.layout, page_idx)?;
                arrays.push(decoded);
            }
            arrays
        } else {
            // Fallback: read pages individually in parallel
            let page_futures: Vec<_> = page_indices
                .iter()
                .map(|&page_idx| self.read_page(page_idx))
                .collect();

            futures::future::try_join_all(page_futures).await?
        };

        // Combine into a single array
        let combined = if arrays.len() == 1 {
            arrays.into_iter().next().unwrap()
        } else {
            ChunkedArray::try_new(arrays, self.layout.dtype.clone())?.into_array()
        };

        // Slice to exact row range if needed
        // Get the first row of the start_page
        let first_page_start = self
            .layout
            .page_row_range(start_page)
            .map(|r| r.start)
            .unwrap_or(0);

        let slice_start = (row_range.start - first_page_start) as usize;
        let slice_len = (row_range.end - row_range.start) as usize;
        let array_len = combined.len();

        // Validate that we have enough data
        if slice_start >= array_len {
            // Return empty array if start is beyond data
            return Ok(ChunkedArray::try_new(vec![], self.layout.dtype.clone())?.into_array());
        }

        // Clamp slice_len to available data
        let actual_slice_len = slice_len.min(array_len - slice_start);

        if slice_start == 0 && actual_slice_len == array_len {
            // No slicing needed
            Ok(combined)
        } else {
            // Use slice for contiguous ranges (much more efficient than take)
            use vortex::array::Array;
            Ok(combined.slice(slice_start..slice_start + actual_slice_len))
        }
    }
}

impl LayoutReader for LanceColumnReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        &self.layout.dtype
    }

    fn row_count(&self) -> u64 {
        self.layout.row_count
    }

    fn register_splits(
        &self,
        _field_mask: &[FieldMask],
        row_range: &Range<u64>,
        splits: &mut BTreeSet<u64>,
    ) -> VortexResult<()> {
        // Register split points at page boundaries within the row range
        for &cumulative in self.layout.metadata.cumulative_rows.iter() {
            if cumulative > row_range.start && cumulative < row_range.end {
                splits.insert(cumulative);
            }
            if cumulative >= row_range.end {
                break;
            }
        }
        // Always register the end of the requested range, bounded by actual row count.
        // This ensures we don't create splits beyond the column's data.
        splits.insert(row_range.end.min(self.layout.row_count));
        Ok(())
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &Expression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        // TODO: Implement zone map pruning if stats are available
        // For now, just pass through the mask unchanged
        Ok(MaskFuture::ready(mask))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &Expression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        // Fast path: if the expression is a simple field reference (Root),
        // it's not a real filter - just pass through the mask without reading data
        if expr.is::<vortex::array::expr::Root>() {
            return Ok(mask);
        }

        let row_range = row_range.clone();
        let reader = self.clone_reader();

        Ok(MaskFuture::new(
            usize::try_from(row_range.end - row_range.start)
                .vortex_expect("Row range must fit in usize"),
            {
                let expr = expr.clone();
                async move {
                    let mask = mask.await?;

                    // Read the data for this range (uses batch I/O if available)
                    let array = reader.read_pages_for_range(row_range.clone()).await?;

                    // Evaluate the filter expression
                    let filter_result = expr.evaluate(&array).map_err(|err| {
                        err.with_context(format!("While evaluating filter {}", expr))
                    })?;
                    let array_mask = filter_result.try_to_mask_fill_null_false()?;

                    // Intersect with the input mask
                    Ok(mask.bitand(&array_mask))
                }
            },
        ))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &Expression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        let row_range = row_range.clone();
        let reader = self.clone_reader();
        let expr = expr.clone();

        Ok(async move {
            let mask = mask.await?;

            // Threshold for using optimized sparse take vs full decode
            const SPARSE_TAKE_THRESHOLD: usize = 64;

            let mut array = if mask.all_true() {
                // Full scan path: read all pages
                // Note: We skip canonicalization here to let Vortex's optimized Arrow conversion
                // handle the ChunkedArray<BitPackedArray> efficiently via execute_arrow().
                // Enable VORTEX_OPERATORS=1 for best performance.
                reader.read_pages_for_range(row_range).await?
            } else {
                // Sparse access path: check if mask is sparse enough for optimized take
                let true_count = mask.true_count();

                if true_count <= SPARSE_TAKE_THRESHOLD {
                    // Convert mask to indices and use optimized take
                    use vortex::mask::AllOr;
                    let indices: Vec<u64> = match mask.indices() {
                        AllOr::All => (0..mask.len() as u64).collect(),
                        AllOr::Some(slice) => slice.iter().map(|&i| i as u64).collect(),
                        AllOr::None => vec![], // No indices to take
                    };

                    reader.take_indices_for_range(row_range, &indices).await?
                } else {
                    // Too many values for sparse take - use full decode + filter
                    let arr = reader.read_pages_for_range(row_range).await?;
                    filter(&arr, &mask)?
                }
            };

            // Evaluate the projection expression if not identity
            if !expr.is::<vortex::array::expr::Root>() {
                array = expr.evaluate(&array).map_err(|err| {
                    err.with_context(format!("While evaluating projection {}", expr))
                })?;
            }

            Ok(array)
        }
        .boxed())
    }
}

/// Decode a page based on its encoding type using zero-copy ByteBuffer.
fn decode_page(
    encoding: &PageEncoding,
    page_buffer: &vortex::buffer::ByteBuffer,
    num_rows: u64,
    layout: &LanceColumnLayout,
    page_idx: usize,
) -> VortexResult<ArrayRef> {
    // Get the actual buffer offsets and sizes for this page
    let buffer_offsets = layout.metadata.page_buffer_offsets.get(page_idx);
    let buffer_sizes = layout.metadata.page_buffer_sizes.get(page_idx);

    let buffers: Vec<(u64, u64)> = match (buffer_offsets, buffer_sizes) {
        (Some(offsets), Some(sizes)) if !offsets.is_empty() && offsets.len() == sizes.len() => {
            offsets
                .iter()
                .zip(sizes.iter())
                .map(|(&o, &s)| (o, s))
                .collect()
        }
        _ => {
            // Fallback: treat entire page as single buffer
            vec![(0u64, page_buffer.len() as u64)]
        }
    };

    // Use zero-copy decode with ByteBuffer
    crate::page_reader::decode_page_with_buffer(
        encoding,
        page_buffer,
        num_rows,
        &buffers,
        Some(&layout.dtype),
    )
}

use std::ops::BitAnd;

#[cfg(test)]
mod tests {

    // Basic tests - more comprehensive tests in integration tests
    #[test]
    fn test_reader_name() {
        // This test would require setting up a full reader which needs segment source
        // Keeping as a placeholder for now
    }
}

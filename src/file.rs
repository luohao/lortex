//! High-level Lance file API with lazy column metadata loading.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
use std::sync::Arc;

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;

use once_cell::sync::OnceCell;
use vortex::array::arrays::ChunkedArray;
use vortex::array::expr::{root, Expression};
use vortex::array::{ArrayContext, ArrayRef, IntoArray};
use vortex::buffer::{Alignment, Buffer, ByteBufferMut};
use vortex::dtype::DType;
use vortex::error::{vortex_bail, vortex_err, VortexResult};
use vortex::io::VortexReadAt;
use vortex::layout::segments::{SegmentId, SegmentSource};
use vortex::layout::LayoutReaderRef;
use vortex::session::VortexSession;

use crate::format::{
    parse_column_metadata, ColumnInfo, CompactColumnMetadata, LanceFileMetadata, LanceFooter,
    FOOTER_SIZE,
};
use crate::layout::{BatchSegmentSource, LanceColumnLayout, LanceColumnReader, LanceStructReader};
use crate::schema::LanceSchemaInfo;
use crate::segments::LanceSegmentSource;

fn read_exact_at(file: &File, buffer: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buffer, offset)
    }
    #[cfg(windows)]
    {
        let mut bytes_read = 0;
        while bytes_read < buffer.len() {
            let read = file.seek_read(&mut buffer[bytes_read..], offset + bytes_read as u64)?;
            if read == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            bytes_read += read;
        }
        Ok(())
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        use std::io::Read;
        use std::io::Seek;
        use std::io::SeekFrom;
        let mut file_ref = file;
        file_ref.seek(SeekFrom::Start(offset))?;
        file_ref.read_exact(buffer)
    }
}

/// A Lance file with lazy column metadata loading.
pub struct LanceFile<R: VortexReadAt> {
    /// The underlying reader
    reader: R,
    /// Lazy file metadata (column metadata loaded on demand)
    metadata: Arc<LanceFileMetadata>,
    /// Array context for deserialization
    ctx: ArrayContext,
    /// Vortex session
    session: VortexSession,
    /// Lazy column layouts cache (per-file, like Vortex's LazyReaderChildren)
    /// Only used for random access optimization
    column_layouts_cache: OnceCell<Arc<Vec<(LanceColumnLayout, Arc<dyn SegmentSource>)>>>,
    /// Cached layout reader to avoid reloading metadata on every scan
    /// Key is the dtype's debug string representation (not ideal but works)
    layout_reader_cache: std::sync::Mutex<HashMap<String, LayoutReaderRef>>,
    /// I/O concurrency level for parallel page reads
    io_concurrency: usize,
    /// Optional local file handle for fast multi-range reads
    local_file: Option<Arc<File>>,
    /// Optional memory-mapped view for zero-copy local reads
    local_mmap: Option<Arc<vortex::buffer::ByteBuffer>>,
}

impl<R: VortexReadAt + Clone> LanceFile<R> {
    /// Default I/O concurrency based on available CPUs.
    fn default_io_concurrency() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(4, 16))
            .unwrap_or(8)
    }

    /// Open a Lance file with lazy column metadata loading.
    pub async fn open(reader: R) -> VortexResult<Arc<Self>> {
        Self::open_with_options(
            reader,
            VortexSession::empty(),
            None,
            None,
            Self::default_io_concurrency(),
            None,
            None,
        )
        .await
    }

    /// Open a Lance file with a specific session.
    pub async fn open_with_session(reader: R, session: VortexSession) -> VortexResult<Arc<Self>> {
        Self::open_with_options(
            reader,
            session,
            None,
            None,
            Self::default_io_concurrency(),
            None,
            None,
        )
        .await
    }

    /// Open a Lance file with explicit dtype (skips schema reading).
    ///
    /// # Arguments
    /// * `reader` - The underlying reader
    /// * `session` - Vortex session for array deserialization
    /// * `dtype` - Optional explicit dtype (skips schema reading if provided)
    /// * `known_file_size` - Optional known file size (skips size discovery I/O if provided)
    /// * `io_concurrency` - I/O concurrency level for parallel page reads
    pub async fn open_with_options(
        reader: R,
        session: VortexSession,
        dtype: Option<DType>,
        known_file_size: Option<u64>,
        io_concurrency: usize,
        local_file: Option<Arc<File>>,
        local_mmap: Option<Arc<vortex::buffer::ByteBuffer>>,
    ) -> VortexResult<Arc<Self>> {
        // Use provided file size or discover it
        let file_size = match known_file_size {
            Some(size) => size,
            None => reader.size().await?,
        };

        if file_size < FOOTER_SIZE as u64 {
            vortex_bail!(
                "File too small to be a Lance file: {} bytes (minimum {})",
                file_size,
                FOOTER_SIZE
            );
        }

        // Read the footer (40 bytes at EOF)
        let footer_offset = file_size - FOOTER_SIZE as u64;
        let footer_bytes = reader
            .read_at(footer_offset, FOOTER_SIZE, Alignment::none())
            .await?;
        let footer = LanceFooter::parse(footer_bytes.as_ref())?;

        // Validate CMO table offset and size before reading
        let cmo_start = footer.cmo_table_offset;
        let cmo_size = footer.num_columns as usize * 16;
        let cmo_end = cmo_start.saturating_add(cmo_size as u64);
        if cmo_end > footer_offset {
            vortex_bail!(
                "Invalid CMO table: offset {} + size {} = {} exceeds footer at {}",
                cmo_start,
                cmo_size,
                cmo_end,
                footer_offset
            );
        }

        // Read the CMO table
        let cmo_bytes = reader
            .read_at(cmo_start, cmo_size, Alignment::none())
            .await?;
        let cmo_entries = crate::format::parse_cmo_table(cmo_bytes.as_ref(), footer.num_columns)?;

        // Validate CMO entries point to valid ranges within the file
        for (idx, entry) in cmo_entries.iter().enumerate() {
            let entry_end = entry.position.saturating_add(entry.size);
            if entry_end > footer_offset {
                vortex_bail!(
                    "Invalid CMO entry {}: offset {} + size {} = {} exceeds footer at {}",
                    idx,
                    entry.position,
                    entry.size,
                    entry_end,
                    footer_offset
                );
            }
        }

        // Read the GBO table if present
        let (global_buffer_offsets, global_buffer_sizes) = if footer.num_global_buffers > 0 {
            // Validate GBO table offset and size before reading
            let gbo_start = footer.gbo_table_offset;
            let gbo_size = footer.num_global_buffers as usize * 16;
            let gbo_end = gbo_start.saturating_add(gbo_size as u64);
            if gbo_end > footer_offset {
                vortex_bail!(
                    "Invalid GBO table: offset {} + size {} = {} exceeds footer at {}",
                    gbo_start,
                    gbo_size,
                    gbo_end,
                    footer_offset
                );
            }

            let gbo_bytes = reader
                .read_at(gbo_start, gbo_size, Alignment::none())
                .await?;
            let (offsets, sizes) = crate::format::parse_gbo_table(gbo_bytes.as_ref(), footer.num_global_buffers)?;

            // Validate GBO entries point to valid ranges within the file
            for (idx, (offset, size)) in offsets.iter().zip(sizes.iter()).enumerate() {
                let entry_end = offset.saturating_add(*size);
                if entry_end > footer_offset {
                    vortex_bail!(
                        "Invalid GBO entry {}: offset {} + size {} = {} exceeds footer at {}",
                        idx,
                        offset,
                        size,
                        entry_end,
                        footer_offset
                    );
                }
            }

            (offsets, sizes)
        } else {
            (Vec::new(), Vec::new())
        };

        // Read schema from global buffer 0 ONLY if dtype is not provided
        let schema_info = if dtype.is_none() && !global_buffer_offsets.is_empty() {
            let schema_offset = global_buffer_offsets[0];
            let schema_size = global_buffer_sizes[0] as usize;
            let schema_bytes = reader
                .read_at(schema_offset, schema_size, Alignment::none())
                .await?;
            match LanceSchemaInfo::parse(schema_bytes.as_ref()) {
                Ok(schema) => Some(schema),
                Err(_e) => {
                    // Schema parsing failed - this can happen for:
                    // - Legacy Lance files with different schema format
                    // - Corrupted schema data
                    // Callers should use explicit dtype when schema is unavailable.
                    #[cfg(feature = "datafusion-integration")]
                    tracing::warn!("Failed to parse Lance schema: {}", _e);
                    None
                }
            }
        } else {
            None
        };

        let metadata = Arc::new(LanceFileMetadata::new(
            footer,
            cmo_entries,
            global_buffer_offsets,
            global_buffer_sizes,
            schema_info,
        ));

        Ok(Arc::new(Self {
            reader,
            metadata,
            ctx: ArrayContext::empty(),
            session,
            column_layouts_cache: OnceCell::new(),
            layout_reader_cache: std::sync::Mutex::new(HashMap::new()),
            io_concurrency,
            local_file,
            local_mmap,
        }))
    }

    /// Get the file footer.
    pub fn footer(&self) -> &LanceFooter {
        &self.metadata.footer
    }

    /// Get the number of columns in the file.
    pub fn num_columns(&self) -> usize {
        self.metadata.num_columns()
    }

    /// Get the number of rows (from schema if available).
    pub fn num_rows(&self) -> u64 {
        self.metadata.num_rows()
    }

    /// Get the schema information if available.
    pub fn schema(&self) -> Option<&LanceSchemaInfo> {
        self.metadata.schema()
    }

    /// Get the DType for the entire file as a struct.
    pub fn dtype(&self) -> Option<DType> {
        self.metadata.schema().map(|s| s.struct_dtype())
    }

    /// Get the DType for a specific column by index.
    pub fn column_dtype(&self, col_idx: usize) -> Option<DType> {
        self.metadata.column_dtype(col_idx)
    }

    /// Get the DType for a specific column by name.
    pub fn column_dtype_by_name(&self, name: &str) -> Option<DType> {
        self.metadata.column_dtype_by_name(name)
    }

    /// Get column info, loading it lazily if needed.
    pub async fn column_info(&self, col_idx: usize) -> VortexResult<&ColumnInfo> {
        let reader = self.reader.clone();
        self.metadata
            .column_info(col_idx, |range, col_idx| async move {
                let bytes = reader
                    .read_at(
                        range.start,
                        (range.end - range.start) as usize,
                        Alignment::none(),
                    )
                    .await?;
                parse_column_metadata(bytes.as_ref(), col_idx)
            })
            .await
    }

    /// Create a segment source for a specific column.
    ///
    /// This will lazily load the column metadata if not already loaded.
    pub async fn column_segment_source(
        &self,
        col_idx: usize,
    ) -> VortexResult<Arc<LanceSegmentSource<R>>> {
        let col_info = self.column_info(col_idx).await?;
        let compact_metadata = Arc::new(CompactColumnMetadata::from_column_info(col_info));
        Ok(Arc::new(LanceSegmentSource::new(
            self.reader.clone(),
            compact_metadata,
        )))
    }

    async fn request_byte_ranges<Id: Ord + Copy + Send + 'static>(
        &self,
        segment_source: &LanceSegmentSource<R>,
        ranges: &[(Id, Range<u64>)],
    ) -> VortexResult<std::collections::BTreeMap<Id, vortex::buffer::ByteBuffer>> {
        use std::collections::BTreeMap;

        if ranges.is_empty() {
            return Ok(BTreeMap::new());
        }

        if let Some(local_mmap) = &self.local_mmap {
            let mut sorted_ranges: Vec<(Id, Range<u64>)> = ranges.to_vec();
            sorted_ranges.sort_by_key(|(_, r)| r.start);
            let mut map = BTreeMap::new();
            for (id, range) in sorted_ranges {
                let start = range.start as usize;
                let end = range.end as usize;
                if end > local_mmap.len() {
                    vortex_bail!(
                        "Requested range {}..{} out of bounds for mapped file length {}",
                        start,
                        end,
                        local_mmap.len()
                    );
                }
                map.insert(id, local_mmap.slice_unaligned(start..end));
            }
            Ok(map)
        } else if let Some(local_file) = &self.local_file {
            let file = Arc::clone(local_file);
            let mut sorted_ranges: Vec<(Id, Range<u64>)> = ranges.to_vec();
            sorted_ranges.sort_by_key(|(_, r)| r.start);

            let results = tokio::task::spawn_blocking(move || {
                let mut out: Vec<(Id, vortex::buffer::ByteBuffer)> =
                    Vec::with_capacity(sorted_ranges.len());
                for (id, range) in sorted_ranges {
                    let len = (range.end - range.start) as usize;
                    let mut buffer = ByteBufferMut::with_capacity_aligned(len, Alignment::new(64));
                    unsafe { buffer.set_len(len) };
                    read_exact_at(&file, &mut buffer, range.start)?;
                    out.push((id, buffer.freeze()));
                }
                Ok::<_, std::io::Error>(out)
            })
            .await
            .map_err(|e| vortex::error::vortex_err!("blocking read failed: {}", e))??;

            let mut map = BTreeMap::new();
            for (id, buffer) in results {
                map.insert(id, buffer);
            }
            Ok(map)
        } else {
            segment_source.request_byte_ranges(ranges).await
        }
    }

    /// Create a layout for a specific column.
    ///
    /// This will lazily load the column metadata if not already loaded.
    pub async fn column_layout(
        &self,
        col_idx: usize,
        dtype: DType,
    ) -> VortexResult<LanceColumnLayout> {
        let col_info = self.column_info(col_idx).await?;
        Ok(LanceColumnLayout::from_column_info(
            col_info,
            dtype,
            self.ctx.clone(),
        ))
    }

    /// Create a layout reader for a specific column.
    ///
    /// This will lazily load the column metadata if not already loaded.
    pub async fn column_reader(
        &self,
        col_idx: usize,
        dtype: DType,
    ) -> VortexResult<LayoutReaderRef> {
        let layout = self.column_layout(col_idx, dtype).await?;
        let segment_source = self.column_segment_source(col_idx).await?;

        // Use with_batch_source for coalesced I/O during scans
        let reader = LanceColumnReader::with_batch_source(
            layout,
            format!("column_{}", col_idx).into(),
            segment_source.clone() as Arc<dyn SegmentSource>,
            segment_source as Arc<dyn BatchSegmentSource>,
            self.session.clone(),
        );
        Ok(Arc::new(reader))
    }

    /// Read all data from a column.
    ///
    /// This will lazily load the column metadata if not already loaded.
    pub async fn read_column(&self, col_idx: usize, dtype: DType) -> VortexResult<ArrayRef> {
        let col_info = self.column_info(col_idx).await?;
        let segment_source = self.column_segment_source(col_idx).await?;
        let mut arrays = Vec::with_capacity(col_info.pages.len());

        for page_idx in 0..col_info.pages.len() {
            let page_info = &col_info.pages[page_idx];
            let num_rows = page_info.num_rows;

            let segment_id = SegmentId::from(page_idx as u32);
            let buffer_handle = segment_source.request(segment_id).await?;
            let page_bytes = match buffer_handle {
                vortex::array::buffer::BufferHandle::Host(buf) => buf,
                _ => vortex_bail!("Expected host buffer"),
            };

            let page_start = page_info.buffer_offsets.first().copied().unwrap_or(0);
            let relative_buffers: Vec<(u64, u64)> = page_info
                .buffer_offsets
                .iter()
                .zip(page_info.buffer_sizes.iter())
                .map(|(&offset, &size)| (offset - page_start, size))
                .collect();

            let array = crate::page_reader::decode_page_with_buffers_and_dtype(
                &page_info.encoding,
                page_bytes.as_ref(),
                num_rows,
                &relative_buffers,
                Some(&dtype),
            )?;
            arrays.push(array);
        }

        if arrays.len() == 1 {
            Ok(arrays.into_iter().next().unwrap())
        } else {
            Ok(ChunkedArray::try_new(arrays, dtype)?.into_array())
        }
    }

    /// Create a layout reader using the embedded schema.
    ///
    /// For struct types, this creates a composite reader that reads all columns.
    /// For primitive types, this reads column 0.
    pub async fn layout_reader(&self) -> VortexResult<LayoutReaderRef> {
        let dtype = self.dtype().ok_or_else(|| {
            vortex_err!(
                "Schema not available; use layout_reader_with_dtype() to provide dtype manually"
            )
        })?;
        self.layout_reader_with_dtype(dtype).await
    }

    /// Create a layout reader with an explicit dtype.
    ///
    /// For struct types, this creates a composite reader that reads all columns.
    /// For primitive types, this reads column 0.
    pub async fn layout_reader_with_dtype(&self, dtype: DType) -> VortexResult<LayoutReaderRef> {
        // Use a stable string representation for the cache key
        let cache_key = dtype_to_cache_key(&dtype);

        // Fast path: check cache (gracefully handle poisoned mutex)
        {
            let cache = match self.layout_reader_cache.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(reader) = cache.get(&cache_key) {
                return Ok(reader.clone());
            }
        }

        // Slow path: create reader
        let reader = match &dtype {
            DType::Struct(_, _) => {
                // Get field info from schema
                let schema_info = self
                    .schema()
                    .ok_or_else(|| vortex_err!("Schema required for struct dtype"))?;

                let field_names: Vec<vortex::dtype::FieldName> = schema_info
                    .column_to_field
                    .iter()
                    .map(|f| vortex::dtype::FieldName::from(f.name.as_str()))
                    .collect();
                let field_dtypes = schema_info.column_dtypes.clone();

                self.struct_layout_reader(
                    vortex::dtype::FieldNames::from(field_names),
                    field_dtypes,
                    dtype.clone(),
                )
                .await?
            }
            _ => {
                // Single column read
                self.column_reader(0, dtype).await?
            }
        };

        // Cache the reader (gracefully handle poisoned mutex)
        {
            let mut cache = match self.layout_reader_cache.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            cache.insert(cache_key, reader.clone());
        }

        Ok(reader)
    }

    /// Create a struct layout reader from multiple columns.
    async fn struct_layout_reader(
        &self,
        field_names: vortex::dtype::FieldNames,
        field_dtypes: Vec<DType>,
        struct_dtype: DType,
    ) -> VortexResult<LayoutReaderRef> {
        let num_columns = field_names.len();

        // Load all column readers in parallel
        let mut column_readers = Vec::with_capacity(num_columns);
        for col_idx in 0..num_columns {
            let field_dtype = field_dtypes
                .get(col_idx)
                .cloned()
                .ok_or_else(|| vortex_err!("Missing dtype for column {}", col_idx))?;

            let layout = self.column_layout(col_idx, field_dtype).await?;
            let segment_source = self.column_segment_source(col_idx).await?;

            // Use with_batch_source for coalesced I/O during scans
            let reader = LanceColumnReader::with_batch_source(
                layout,
                format!("column_{}", col_idx).into(),
                segment_source.clone() as Arc<dyn SegmentSource>,
                segment_source as Arc<dyn BatchSegmentSource>,
                self.session.clone(),
            );
            column_readers.push(Arc::new(reader));
        }

        let struct_reader = LanceStructReader::new(
            struct_dtype,
            field_names,
            column_readers,
            "lance_struct".into(),
        )?;

        Ok(Arc::new(struct_reader))
    }

    /// Initiate a scan of the file using the embedded schema.
    ///
    /// This will lazily load the column 0 metadata.
    pub async fn scan(self: &Arc<Self>) -> VortexResult<LanceScanBuilder<R>> {
        let dtype = self.dtype().ok_or_else(|| {
            vortex_err!("Schema not available; use scan_with_dtype() to provide dtype manually")
        })?;
        let layout_reader = self.layout_reader().await?;
        let num_rows = self.num_rows();
        let mut builder = LanceScanBuilder::new(
            self.session.clone(),
            layout_reader,
            num_rows,
            dtype,
        );
        builder.file = Some(Arc::clone(self));
        builder.concurrency = self.io_concurrency;
        Ok(builder)
    }

    /// Initiate a scan of a single column by name.
    ///
    /// This is more efficient than scanning all columns when you only need one,
    /// as it bypasses the struct reader and reads only the target column.
    pub async fn scan_column(self: &Arc<Self>, column_name: &str) -> VortexResult<LanceScanBuilder<R>> {
        let schema_info = self.schema().ok_or_else(|| {
            vortex_err!("Schema not available; use scan_column_idx() with explicit dtype")
        })?;

        // Find column index by name
        let col_idx = schema_info
            .field_name_to_column
            .get(column_name)
            .copied()
            .ok_or_else(|| vortex_err!("Column '{}' not found in schema", column_name))?;

        let dtype = schema_info.column_dtypes[col_idx].clone();
        self.scan_column_idx(col_idx, dtype).await
    }

    /// Initiate a scan of a single column by index.
    ///
    /// This is more efficient than scanning all columns when you only need one.
    pub async fn scan_column_idx(self: &Arc<Self>, col_idx: usize, dtype: DType) -> VortexResult<LanceScanBuilder<R>> {
        let layout_reader = self.column_reader(col_idx, dtype.clone()).await?;
        let num_rows = self.num_rows();
        let mut builder = LanceScanBuilder::new(
            self.session.clone(),
            layout_reader,
            num_rows,
            dtype,
        );
        builder.file = Some(Arc::clone(self));
        builder.single_column_idx = Some(col_idx);
        builder.concurrency = self.io_concurrency;
        Ok(builder)
    }

    /// Initiate a scan with an explicit dtype.
    pub async fn scan_with_dtype(self: &Arc<Self>, dtype: DType) -> VortexResult<LanceScanBuilder<R>> {
        let layout_reader = self.layout_reader_with_dtype(dtype.clone()).await?;
        let num_rows = self.num_rows();
        let mut builder = LanceScanBuilder::new(
            self.session.clone(),
            layout_reader,
            num_rows,
            dtype,
        );
        builder.file = Some(Arc::clone(self));
        builder.concurrency = self.io_concurrency;
        Ok(builder)
    }

    /// Take specific indices from a column using coalesced I/O.
    ///
    /// Results are returned in the same order as the input indices.
    ///
    /// # Errors
    ///
    /// Returns an error if any index is out of range (>= total rows).
    /// This explicit behavior prevents surprising silent data loss that
    /// could occur if invalid indices were silently filtered out.
    pub async fn take_column_indices(
        &self,
        col_idx: usize,
        dtype: DType,
        indices: &[u64],
    ) -> VortexResult<ArrayRef> {
        use vortex::array::arrays::{ChunkedArray, PrimitiveArray};
        use vortex::array::IntoArray;
        use vortex::compute::take;

        if indices.is_empty() {
            return Ok(ChunkedArray::try_new(vec![], dtype)?.into_array());
        }

        let total_rows = self.num_rows();

        // Validate all indices are in range - return error for invalid indices
        // to prevent surprising silent data loss
        for (i, &idx) in indices.iter().enumerate() {
            if idx >= total_rows {
                vortex_bail!(
                    "Index {} at position {} is out of range (total rows: {})",
                    idx,
                    i,
                    total_rows
                );
            }
        }

        // Get layout and segment source
        let layout = self.column_layout(col_idx, dtype.clone()).await?;
        let segment_source = self.column_segment_source(col_idx).await?;

        // Group indices by page, tracking original result positions
        // page_idx -> Vec<(result_position, local_page_index)>
        let mut page_to_indices: std::collections::BTreeMap<usize, Vec<(usize, u64)>> =
            std::collections::BTreeMap::new();

        for (result_pos, &idx) in indices.iter().enumerate() {
            // find_page_for_row should always succeed since we validated indices above
            let page_idx = layout.find_page_for_row(idx).ok_or_else(|| {
                vortex_err!("Internal error: validated index {} not found in layout", idx)
            })?;
            let page_start = layout
                .page_row_range(page_idx)
                .map(|r| r.start)
                .unwrap_or(0);
            let local_idx = idx - page_start;
            page_to_indices
                .entry(page_idx)
                .or_default()
                .push((result_pos, local_idx));
        }


        // Two-phase I/O strategy:
        // - For MiniBlock pages with Bitpacking: Read rep buffer first, then only needed chunks
        // - For other pages (including ByteStreamSplit): Read full pages
        //
        // ByteStreamSplit uses full-page I/O because:
        // 1. Chunk sizes are large (8KB for F64) so I/O savings are minimal
        // 2. The per-chunk decode overhead is higher than full-page decode + take
        use crate::format::PageEncoding;
        use crate::proto::encodings::compressive_encoding::Compression as CompressionType;

        // Helper to check if encoding supports efficient chunk-level random access.
        // MiniBlock pages have a rep buffer (buffer 0) with chunk metadata that lets us
        // read only the needed chunks instead of the full page.
        let supports_chunk_io = |encoding: &PageEncoding| -> bool {
            match encoding {
                PageEncoding::MiniBlock(mb_layout) => {
                    // Dictionary encoding requires reading the full dictionary buffer
                    let has_dict =
                        mb_layout.dictionary.is_some() && mb_layout.num_dictionary_items > 0;
                    if has_dict {
                        return false;
                    }

                    let Some(ref compression) = mb_layout.value_compression else {
                        return false;
                    };

                    // Inline bitpacking and ByteStreamSplit both benefit from chunk-level I/O
                    // (variable-width vs fixed-width but large pages).
                    match compression.compression {
                        Some(CompressionType::InlineBitpacking(_)) => true,
                        Some(CompressionType::ByteStreamSplit(_)) => true,
                        Some(CompressionType::Fsst(_)) => false,
                        Some(CompressionType::General(ref general)) => {
                            general
                                .values
                                .as_ref()
                                .and_then(|inner| inner.compression.as_ref())
                                .map(|inner| matches!(inner, CompressionType::ByteStreamSplit(_)))
                                .unwrap_or(false)
                        }
                        _ => false,
                    }
                }
                _ => false,
            }
        };

        // Helper to extract ByteStreamSplit byte width when present.
        let bss_byte_width = |mb_layout: &crate::proto::MiniBlockLayout| -> Option<usize> {
            fn find_bss_values<'a>(
                encoding: &'a crate::proto::CompressiveEncoding,
            ) -> Option<&'a crate::proto::CompressiveEncoding> {
                let compression = encoding.compression.as_ref()?;
                match compression {
                    CompressionType::ByteStreamSplit(bss) => bss.values.as_deref(),
                    CompressionType::General(general) => {
                        general.values.as_deref().and_then(find_bss_values)
                    }
                    _ => None,
                }
            }

            let values = mb_layout
                .value_compression
                .as_ref()
                .and_then(find_bss_values)?;

            let bits = values
                .compression
                .as_ref()
                .and_then(|c| match c {
                    CompressionType::Flat(flat) => Some(flat.bits_per_value),
                    _ => None,
                })?;

            match bits {
                32 => Some(4),
                64 => Some(8),
                _ => None,
            }
        };

        // Separate pages by encoding type for different I/O strategies
        enum MiniBlockChunkMode {
            RepBuffer,
            FixedBss { byte_width: usize },
        }

        let mut miniblock_pages: Vec<(usize, Vec<(usize, u64)>, MiniBlockChunkMode)> = Vec::new();
        let mut other_pages: Vec<(usize, Vec<(usize, u64)>)> = Vec::new();

        for (page_idx, positions_and_indices) in page_to_indices {
            let page_encoding = &layout.metadata.page_encodings[page_idx];
            let num_buffers = layout.metadata.page_buffer_sizes[page_idx].len();

            // Use two-phase I/O only for ByteStreamSplit with sparse access
            let row_range = layout.page_row_range(page_idx);
            let page_rows = row_range.as_ref().map(|r| r.end - r.start).unwrap_or(0);
            let requested_rows = positions_and_indices.len() as u64;
            let is_sparse = page_rows > 0 && requested_rows * 2 < page_rows;

            if supports_chunk_io(page_encoding) && is_sparse {
                if num_buffers >= 2 {
                    miniblock_pages.push((
                        page_idx,
                        positions_and_indices,
                        MiniBlockChunkMode::RepBuffer,
                    ));
                } else if let PageEncoding::MiniBlock(mb_layout) = page_encoding {
                    if let Some(byte_width) = bss_byte_width(mb_layout) {
                        miniblock_pages.push((
                            page_idx,
                            positions_and_indices,
                            MiniBlockChunkMode::FixedBss { byte_width },
                        ));
                    } else {
                        other_pages.push((page_idx, positions_and_indices));
                    }
                } else {
                    other_pages.push((page_idx, positions_and_indices));
                }
            } else {
                other_pages.push((page_idx, positions_and_indices));
            }
        }

        // Store results with their original positions: (page_idx, positions, array)
        let mut page_results: Vec<(usize, Vec<usize>, ArrayRef)> = Vec::with_capacity(
            miniblock_pages.len() + other_pages.len()
        );

        // Fallback pages: MiniBlock pages that couldn't use two-phase I/O
        let mut fallback_pages: Vec<(usize, Vec<(usize, u64)>)> = Vec::new();

        // === Two-phase I/O for MiniBlock pages ===
        if !miniblock_pages.is_empty() {
            #[cfg(debug_assertions)]
            eprintln!("[two-phase I/O] Processing {} MiniBlock pages with two-phase I/O", miniblock_pages.len());

            // Phase 1: Read only rep buffers (buffer 0) for pages that have them
            let rep_buffer_ranges: Vec<((usize, usize), Range<u64>)> = miniblock_pages
                .iter()
                .filter_map(|(page_idx, _, mode)| match mode {
                    MiniBlockChunkMode::RepBuffer => {
                        let base_offset = layout.metadata.page_offsets[*page_idx];
                        let rep_offset = layout.metadata.page_buffer_offsets[*page_idx][0];
                        let rep_size = layout.metadata.page_buffer_sizes[*page_idx][0];
                        // Include 8-byte header in the read
                        let start = base_offset + rep_offset;
                        Some(((*page_idx, 0), start..start + rep_size))
                    }
                    _ => None,
                })
                .collect();

            let rep_buffers = if rep_buffer_ranges.is_empty() {
                std::collections::BTreeMap::new()
            } else {
                self.request_byte_ranges(segment_source.as_ref(), &rep_buffer_ranges)
                    .await?
            };


            // Phase 2: Parse chunk metadata and calculate needed chunk byte ranges
            const MINIBLOCK_DATA_HEADER_SIZE: usize = 8;
            let mut chunk_ranges: Vec<((usize, usize), Range<u64>)> = Vec::new();
            let mut page_chunk_info: Vec<(
                usize,  // page_idx
                Vec<(usize, u64)>,  // positions_and_indices
                crate::decode::MiniBlockPageMeta,  // chunk metadata
                crate::decode::MiniBlockDecoder,  // decoder
                Vec<usize>,  // needed_chunk_indices
                bool, // coalesced read
                u64,  // coalesced range start (relative to value buffer, after header)
            )> = Vec::new();

            // Helper for fixed-size BSS chunk metadata (no rep buffer).
            let build_bss_chunk_meta = |num_rows: u64, byte_width: usize| -> crate::decode::MiniBlockPageMeta {
                const BSS_MINIBLOCK_SIZE: u64 = 1024;
                let chunk_size_bytes = BSS_MINIBLOCK_SIZE * byte_width as u64;
                let mut chunks = Vec::new();
                let mut first_row = 0u64;
                let mut offset_bytes = 0u64;

                while first_row < num_rows {
                    let remaining = num_rows - first_row;
                    let num_values = remaining.min(BSS_MINIBLOCK_SIZE);
                    chunks.push(crate::decode::MiniBlockChunkMeta {
                        num_values,
                        chunk_size_bytes,
                        offset_bytes,
                        first_row,
                    });
                    first_row += num_values;
                    offset_bytes += chunk_size_bytes;
                }

                crate::decode::MiniBlockPageMeta {
                    chunks,
                    total_values: num_rows,
                    has_large_chunk: false,
                }
            };

            for (page_idx, positions_and_indices, mode) in &miniblock_pages {
                let page_encoding = &layout.metadata.page_encodings[*page_idx];
                let mb_layout = match page_encoding {
                    PageEncoding::MiniBlock(mb) => mb,
                    _ => unreachable!(),
                };

                let row_range = layout
                    .page_row_range(*page_idx)
                    .ok_or_else(|| vortex_err!("Invalid page row range"))?;
                let num_rows = row_range.end - row_range.start;

                let decoder = crate::decode::MiniBlockDecoder::new(mb_layout.clone());
                let chunk_meta = match mode {
                    MiniBlockChunkMode::RepBuffer => {
                        let rep_buffer = rep_buffers.get(&(*page_idx, 0)).ok_or_else(|| {
                            vortex_err!("Missing rep buffer for page {}", page_idx)
                        })?;
                        // Skip 8-byte header to get rep data
                        let rep_data = if rep_buffer.len() > MINIBLOCK_DATA_HEADER_SIZE {
                            &rep_buffer.as_ref()[MINIBLOCK_DATA_HEADER_SIZE..]
                        } else {
                            &[]
                        };
                        decoder.parse_rep_buffer(rep_data, num_rows)?
                    }
                    MiniBlockChunkMode::FixedBss { byte_width } => {
                        build_bss_chunk_meta(num_rows, *byte_width)
                    }
                };

                // Get local indices for this page
                let local_indices: Vec<u64> = positions_and_indices
                    .iter()
                    .map(|(_, idx)| *idx)
                    .collect();

                // Check if two-phase I/O is safe for these indices
                // The last chunk may have "remainder" values that don't fit in one block
                if !chunk_meta.two_phase_io_safe(&local_indices) {
                    #[cfg(debug_assertions)]
                    eprintln!(
                        "[two-phase I/O] Page {}: indices in problematic last chunk, falling back to full page I/O",
                        page_idx
                    );
                    // Move this page to other_pages for full page read
                    fallback_pages.push((*page_idx, positions_and_indices.clone()));
                    continue;
                }

                // Calculate needed chunk byte ranges
                let mut needed_chunks = chunk_meta.byte_ranges_for_indices(&local_indices);

                // Value buffer is the last buffer (needed for last-chunk sizing)
                let value_buffer_idx = layout.metadata.page_buffer_sizes[*page_idx].len() - 1;
                let base_offset = layout.metadata.page_offsets[*page_idx];
                let value_buffer_offset =
                    layout.metadata.page_buffer_offsets[*page_idx][value_buffer_idx];
                let value_buffer_size =
                    layout.metadata.page_buffer_sizes[*page_idx][value_buffer_idx];
                let value_data_len =
                    value_buffer_size.saturating_sub(MINIBLOCK_DATA_HEADER_SIZE as u64);

                // If the last chunk spans multiple bitpack blocks, its rep-buffer size
                // may only reflect a single block. Read to the end of the value buffer.
                if chunk_meta.chunks.last().is_some() {
                    let last_chunk_idx = chunk_meta.chunks.len() - 1;
                    for (chunk_idx, range) in needed_chunks.iter_mut() {
                        if *chunk_idx == last_chunk_idx {
                            range.end = value_data_len.max(range.end);
                        }
                    }
                }

                // Track which chunk indices we're reading
                let needed_chunk_indices: Vec<usize> =
                    needed_chunks.iter().map(|(idx, _)| *idx).collect();

                #[cfg(debug_assertions)]
                eprintln!(
                    "[two-phase I/O] Page {}: {} total chunks, reading {} chunks for {} indices",
                    page_idx,
                    chunk_meta.chunks.len(),
                    needed_chunk_indices.len(),
                    local_indices.len()
                );

                let _ = value_buffer_idx;
                let _ = base_offset;
                let _ = value_buffer_offset;
                let _ = value_buffer_size;

                // Only coalesce if chunks are close enough; otherwise let request_byte_ranges
                // handle per-chunk coalescing to avoid spanning most of the page.
                const COALESCE_MAX_GAP: u64 = 4096;
                let coalesced_start = needed_chunks.iter().map(|(_, r)| r.start).min().unwrap_or(0);
                let coalesced_end = needed_chunks.iter().map(|(_, r)| r.end).max().unwrap_or(0);
                let sum_chunk_bytes: u64 = needed_chunks
                    .iter()
                    .map(|(_, r)| r.end.saturating_sub(r.start))
                    .sum();
                let max_allowed_span =
                    sum_chunk_bytes + COALESCE_MAX_GAP.saturating_mul(needed_chunks.len().saturating_sub(1) as u64);
                let coalesced = needed_chunks.len() > 1
                    && (coalesced_end.saturating_sub(coalesced_start) <= max_allowed_span);

                if coalesced {
                    let absolute_start = base_offset
                        + value_buffer_offset
                        + MINIBLOCK_DATA_HEADER_SIZE as u64
                        + coalesced_start;
                    let absolute_end = base_offset
                        + value_buffer_offset
                        + MINIBLOCK_DATA_HEADER_SIZE as u64
                        + coalesced_end;
                    #[cfg(debug_assertions)]
                    eprintln!(
                        "[two-phase I/O]   Coalesced range: bytes {}..{} ({} bytes) vs full page {} bytes",
                        absolute_start,
                        absolute_end,
                        absolute_end - absolute_start,
                        value_buffer_size
                    );
                    // Use usize::MAX as a sentinel chunk id for coalesced reads.
                    chunk_ranges.push(((*page_idx, usize::MAX), absolute_start..absolute_end));
                } else {
                    // Add per-chunk ranges (offset within value buffer, after header)
                    for (chunk_idx, chunk_range) in &needed_chunks {
                        let absolute_start = base_offset + value_buffer_offset + MINIBLOCK_DATA_HEADER_SIZE as u64 + chunk_range.start;
                        let absolute_end = base_offset + value_buffer_offset + MINIBLOCK_DATA_HEADER_SIZE as u64 + chunk_range.end;
                        #[cfg(debug_assertions)]
                        eprintln!(
                            "[two-phase I/O]   Chunk {}: bytes {}..{} ({} bytes) vs full page {} bytes",
                            chunk_idx,
                            absolute_start,
                            absolute_end,
                            absolute_end - absolute_start,
                            value_buffer_size
                        );
                        chunk_ranges.push(((*page_idx, *chunk_idx), absolute_start..absolute_end));
                    }
                }

                page_chunk_info.push((
                    *page_idx,
                    positions_and_indices.clone(),
                    chunk_meta,
                    decoder,
                    needed_chunk_indices,
                    coalesced,
                    coalesced_start,
                ));
            }

            // Read all needed chunks
            let chunk_buffers = self
                .request_byte_ranges(segment_source.as_ref(), &chunk_ranges)
                .await?;


            // Decode each MiniBlock page from its chunks
            for (page_idx, positions_and_indices, chunk_meta, decoder, needed_chunk_indices, coalesced, coalesced_start) in page_chunk_info {
                // Collect chunk buffers for this page - only the chunks we requested
                let mut page_chunk_buffers: std::collections::BTreeMap<usize, vortex::buffer::ByteBuffer> =
                    std::collections::BTreeMap::new();

                if coalesced {
                    if let Some(buf) = chunk_buffers.get(&(page_idx, usize::MAX)) {
                        for chunk_idx in &needed_chunk_indices {
                            if let Some(chunk) = chunk_meta.chunks.get(*chunk_idx) {
                                let start = (chunk.offset_bytes - coalesced_start) as usize;
                                let end = start + chunk.chunk_size_bytes as usize;
                                if end <= buf.len() {
                                    page_chunk_buffers.insert(*chunk_idx, buf.slice(start..end));
                                }
                            }
                        }
                    }
                } else {
                    for chunk_idx in &needed_chunk_indices {
                        if let Some(buf) = chunk_buffers.get(&(page_idx, *chunk_idx)) {
                            page_chunk_buffers.insert(*chunk_idx, buf.clone());
                        }
                    }
                }

                let local_indices: Vec<u64> = positions_and_indices
                    .iter()
                    .map(|(_, idx)| *idx)
                    .collect();
                let result_positions: Vec<usize> = positions_and_indices
                    .iter()
                    .map(|(pos, _)| *pos)
                    .collect();

                // Decode from chunks
                let page_array = decoder.decode_from_chunks(
                    &page_chunk_buffers,
                    &chunk_meta,
                    &local_indices,
                    Some(&dtype),
                )?;

                // Cast to target dtype if needed
                let page_array = if page_array.dtype() == &dtype {
                    page_array
                } else {
                    vortex::compute::cast(&page_array, &dtype)?
                };

                page_results.push((page_idx, result_positions, page_array));
            }

        }

        // === Full page read for non-MiniBlock pages ===
        // Also include fallback pages that were in miniblock_pages but couldn't use two-phase I/O
        let mut all_other_pages = other_pages;
        all_other_pages.extend(fallback_pages);

        if !all_other_pages.is_empty() {
            #[cfg(feature = "perf-debug")]
            let _t0 = std::time::Instant::now();

            let other_page_indices: Vec<usize> =
                all_other_pages.iter().map(|(idx, _)| *idx).collect();
            let page_buffers = if let Some(local_mmap) = &self.local_mmap {
                let mut map: std::collections::HashMap<usize, vortex::buffer::ByteBuffer> =
                    std::collections::HashMap::new();
                for &page_idx in &other_page_indices {
                    let start = layout.metadata.page_offsets[page_idx] as usize;
                    let size = layout.metadata.page_sizes[page_idx] as usize;
                    let end = start + size;
                    if end <= local_mmap.len() {
                        map.insert(page_idx, local_mmap.slice_unaligned(start..end));
                    }
                }
                map
            } else {
                segment_source.request_batch(&other_page_indices).await?
            };

            #[cfg(feature = "perf-debug")]
            eprintln!("[perf] request_batch for {} pages took {:?}", other_page_indices.len(), _t0.elapsed());

            for (page_idx, positions_and_indices) in all_other_pages {
                let page_buffer = page_buffers.get(&page_idx).ok_or_else(|| {
                    vortex_err!("Missing buffer for page {}", page_idx)
                })?;

                let page_encoding = &layout.metadata.page_encodings[page_idx];
                let row_range = layout
                    .page_row_range(page_idx)
                    .ok_or_else(|| vortex_err!("Invalid page row range"))?;
                let num_rows = row_range.end - row_range.start;

                // Get buffer offsets for this page
                let base_offset = layout.metadata.page_buffer_offsets[page_idx]
                    .first()
                    .copied()
                    .unwrap_or(0);
                let buffers: Vec<(u64, u64)> = layout.metadata.page_buffer_offsets[page_idx]
                    .iter()
                    .zip(layout.metadata.page_buffer_sizes[page_idx].iter())
                    .map(|(&offset, &size)| (offset - base_offset, size))
                    .collect();

                // Extract positions and local indices
                let result_positions: Vec<usize> = positions_and_indices.iter().map(|(pos, _)| *pos).collect();
                let local_indices: Vec<u64> = positions_and_indices.iter().map(|(_, idx)| *idx).collect();

                // Decode using optimized take for MiniBlock/FullZip, or full decode + take otherwise
                let page_array = match page_encoding {
                    PageEncoding::MiniBlock(mb_layout) => {
                        let decoder = crate::decode::MiniBlockDecoder::new(mb_layout.clone());
                        decoder.take_page_indices(
                            page_buffer,
                            num_rows,
                            &buffers,
                            &local_indices,
                            Some(&dtype),
                        )?
                    }
                    PageEncoding::FullZip(fz_layout) => {
                        // Use sparse take for FullZip (especially important for strings)
                        crate::page_reader::take_fullzip_indices(
                            fz_layout,
                            page_buffer,
                            &buffers,
                            &local_indices,
                            Some(&dtype),
                        )?
                    }
                    _ => {
                        // Full decode + take for other encodings (AllNull, Constant, Blob)
                        let decoded = crate::page_reader::decode_page_with_buffer(
                            page_encoding,
                            page_buffer,
                            num_rows,
                            &buffers,
                            Some(&dtype),
                        )?;
                        let indices_array = PrimitiveArray::from_iter(local_indices.iter().copied());
                        vortex::compute::take(&decoded, &indices_array.into_array())?
                    }
                };

                // Cast to target dtype if needed
                let page_array = if page_array.dtype() == &dtype {
                    page_array
                } else {
                    vortex::compute::cast(&page_array, &dtype)?
                };

                page_results.push((page_idx, result_positions, page_array));
            }
        }

        // Combine results, preserving input order
        if page_results.is_empty() {
            return Ok(ChunkedArray::try_new(vec![], dtype)?.into_array());
        }

        // Fast path: single page with all indices in input order
        if page_results.len() == 1 {
            let (_, ref positions, _) = page_results[0];
            // Check if positions are already in order [0, 1, 2, ...]
            let in_order = positions.iter().enumerate().all(|(i, &p)| p == i);
            if in_order {
                return Ok(page_results.into_iter().next().unwrap().2);
            }
        }

        // Check if indices are sorted (fast path: results already in correct order)
        let indices_sorted = indices.windows(2).all(|w| w[0] <= w[1]);
        if indices_sorted {
            // Sort page_results by page_idx to ensure correct order
            // (page_results may be out of order due to two-phase vs full-page I/O passes)
            page_results.sort_by_key(|(page_idx, _, _)| *page_idx);

            // When indices are sorted, page results are naturally ordered after sorting by page
            let arrays: Vec<ArrayRef> = page_results.into_iter().map(|(_, _, arr)| arr).collect();
            if arrays.len() == 1 {
                return Ok(arrays.into_iter().next().unwrap());
            }
            return Ok(ChunkedArray::try_new(arrays, dtype)?.into_array());
        }

        // General case: scatter-assemble to preserve input order
        // Build a flat (final_position, page_idx, idx_within_page_result) mapping
        let mut position_map: Vec<(usize, usize, usize)> = Vec::with_capacity(indices.len());
        for (page_result_idx, (_, positions, _)) in page_results.iter().enumerate() {
            for (idx_in_page, &final_pos) in positions.iter().enumerate() {
                position_map.push((final_pos, page_result_idx, idx_in_page));
            }
        }

        // Sort by final position to get correct output order
        position_map.sort_by_key(|(pos, _, _)| *pos);

        // Build ordered result by taking from page arrays
        let mut ordered_arrays: Vec<ArrayRef> = Vec::new();
        let mut i = 0;

        while i < position_map.len() {
            let (_, page_result_idx, _) = position_map[i];

            // Find run of consecutive items from the same page result
            let run_start = i;
            while i < position_map.len() && position_map[i].1 == page_result_idx {
                i += 1;
            }

            // Extract indices within this page result for this run
            let page_indices: Vec<u64> = position_map[run_start..i]
                .iter()
                .map(|(_, _, idx_in_page)| *idx_in_page as u64)
                .collect();

            let (_, _, ref array) = page_results[page_result_idx];

            // Check if we can use the whole array or a slice
            let is_consecutive = page_indices.iter().enumerate()
                .all(|(j, &idx)| idx == page_indices[0] + j as u64);
            let is_full_array = is_consecutive
                && page_indices[0] == 0
                && page_indices.len() == array.len();

            if is_full_array {
                ordered_arrays.push(array.clone());
            } else {
                let indices_array = PrimitiveArray::from_iter(page_indices).into_array();
                ordered_arrays.push(take(array, &indices_array)?);
            }
        }

        if ordered_arrays.len() == 1 {
            Ok(ordered_arrays.into_iter().next().unwrap())
        } else {
            Ok(ChunkedArray::try_new(ordered_arrays, dtype)?.into_array())
        }
    }

    /// Get the Vortex session.
    pub fn session(&self) -> &VortexSession {
        &self.session
    }

    /// Get the array context.
    pub fn array_ctx(&self) -> &ArrayContext {
        &self.ctx
    }

    /// Get the I/O concurrency level.
    pub fn io_concurrency(&self) -> usize {
        self.io_concurrency
    }

    /// Get access to the lazy metadata.
    pub fn metadata(&self) -> &Arc<LanceFileMetadata> {
        &self.metadata
    }

    /// Get or load column layouts for sparse access (lazy + cached).
    ///
    /// Always loads ALL column layouts and caches them, then returns the appropriate
    /// subset based on the requested dtype:
    /// - For struct dtypes: returns all column layouts
    /// - For non-struct dtypes: returns only the first column layout
    async fn get_column_layouts(&self, dtype: &DType) -> VortexResult<Arc<Vec<(LanceColumnLayout, Arc<dyn SegmentSource>)>>> {
        // Ensure all layouts are cached
        let all_layouts = self.get_all_column_layouts().await?;

        // Return appropriate subset based on dtype
        if let DType::Struct(..) = dtype {
            // Multi-column case: return all layouts
            Ok(all_layouts)
        } else {
            // Single column case: return only first column
            if all_layouts.is_empty() {
                return Ok(Arc::new(Vec::new()));
            }
            Ok(Arc::new(vec![all_layouts[0].clone()]))
        }
    }

    /// Load and cache ALL column layouts.
    async fn get_all_column_layouts(&self) -> VortexResult<Arc<Vec<(LanceColumnLayout, Arc<dyn SegmentSource>)>>> {
        // Fast path: already cached
        if let Some(layouts) = self.column_layouts_cache.get() {
            return Ok(Arc::clone(layouts));
        }

        // Slow path: load ALL column layouts
        let schema_info = self.schema().ok_or_else(|| {
            vortex_err!("Schema required for column layouts")
        })?;

        let mut layouts_vec = Vec::new();
        for (col_idx, field_dtype) in schema_info.column_dtypes.iter().enumerate() {
            let layout = self.column_layout(col_idx, field_dtype.clone()).await?;
            let segment_source = self.column_segment_source(col_idx).await?;
            layouts_vec.push((layout, segment_source as Arc<dyn SegmentSource>));
        }

        let layouts = Arc::new(layouts_vec);

        // Try to cache - if another thread beat us, use their value
        match self.column_layouts_cache.set(Arc::clone(&layouts)) {
            Ok(_) => Ok(layouts),
            Err(_) => Ok(Arc::clone(self.column_layouts_cache.get().unwrap())),
        }
    }
}

/// Scan builder for Lance files.
pub struct LanceScanBuilder<R: VortexReadAt> {
    session: VortexSession,
    layout_reader: LayoutReaderRef,
    row_count: u64,
    dtype: DType,
    filter: Option<Expression>,
    projection: Option<Expression>,
    row_range: Option<Range<u64>>,
    row_indices: Option<Buffer<u64>>,
    concurrency: usize,
    /// Reference to file for lazy layout loading (Vortex pattern)
    file: Option<Arc<LanceFile<R>>>,
    /// If set, this is a single-column scan (more efficient path)
    single_column_idx: Option<usize>,
    _phantom: std::marker::PhantomData<R>,
}

impl<R: VortexReadAt + Clone> LanceScanBuilder<R> {
    /// Create a new scan builder.
    pub fn new(
        session: VortexSession,
        layout_reader: LayoutReaderRef,
        row_count: u64,
        dtype: DType,
    ) -> Self {
        // Default concurrency based on available CPUs, clamped to reasonable range
        let default_concurrency = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 16))
            .unwrap_or(4);

        Self {
            session,
            layout_reader,
            row_count,
            dtype,
            filter: None,
            projection: None,
            row_range: None,
            row_indices: None,
            concurrency: default_concurrency,
            file: None,
            single_column_idx: None,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Set a filter expression.
    pub fn with_filter(mut self, filter: Expression) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Set an optional filter expression.
    pub fn with_some_filter(mut self, filter: Option<Expression>) -> Self {
        self.filter = filter;
        self
    }

    /// Set a projection expression.
    pub fn with_projection(mut self, projection: Expression) -> Self {
        self.projection = Some(projection);
        self
    }

    /// Restrict the scan to a specific row range.
    pub fn with_row_range(mut self, row_range: Range<u64>) -> Self {
        self.row_range = Some(row_range);
        self
    }

    /// Set the concurrency level.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        assert!(concurrency > 0, "Concurrency must be greater than 0");
        self.concurrency = concurrency;
        self
    }

    /// Set specific row indices to fetch (random access).
    pub fn with_row_indices(mut self, indices: impl Into<Buffer<u64>>) -> Self {
        self.row_indices = Some(indices.into());
        self
    }

    /// Get the data type.
    pub fn dtype(&self) -> VortexResult<DType> {
        Ok(self.dtype.clone())
    }

    /// Get the session.
    pub fn session(&self) -> &VortexSession {
        &self.session
    }

    fn effective_row_range(&self) -> Range<u64> {
        self.row_range.clone().unwrap_or(0..self.row_count)
    }

    /// Build the scan into futures.
    pub fn build(
        self,
    ) -> VortexResult<Vec<futures::future::BoxFuture<'static, VortexResult<Option<ArrayRef>>>>>
    {
        use futures::FutureExt;

        let row_range = self.effective_row_range();
        let mut splits = BTreeSet::new();
        self.layout_reader
            .register_splits(&[], &row_range, &mut splits)?;

        let mut ranges = Vec::new();
        let mut prev = row_range.start;
        for split in splits {
            if split > prev && split <= row_range.end {
                ranges.push(prev..split);
                prev = split;
            }
        }
        if prev < row_range.end {
            ranges.push(prev..row_range.end);
        }

        let futures: Vec<_> = ranges
            .into_iter()
            .map(|range| {
                let reader = self.layout_reader.clone();
                let projection = self.projection.clone().unwrap_or_else(root);
                let filter = self.filter.clone();

                async move {
                    use vortex::array::MaskFuture;
                    use vortex::mask::Mask;

                    let mask =
                        MaskFuture::ready(Mask::new_true((range.end - range.start) as usize));

                    let mask = if let Some(filter_expr) = filter {
                        reader.filter_evaluation(&range, &filter_expr, mask)?
                    } else {
                        mask
                    };

                    let result = reader
                        .projection_evaluation(&range, &projection, mask)?
                        .await?;
                    Ok(Some(result))
                }
                .boxed()
            })
            .collect();

        Ok(futures)
    }

    /// Build the scan for specific row indices (random access).
    pub fn build_for_indices(self) -> VortexResult<RowIndicesScan> {
        use futures::FutureExt;
        use vortex::array::arrays::PrimitiveArray;
        use vortex::compute::take;

        let indices = self
            .row_indices
            .ok_or_else(|| vortex_err!("build_for_indices() requires row_indices to be set"))?;

        // Check if indices are sorted for fast path optimization
        let indices_sorted = indices.windows(2).all(|w| w[0] <= w[1]);

        // Group indices by page and track original positions
        // Using BTreeMap for deterministic iteration order by page index
        // page_idx -> Vec<(result_position, offset_in_page)>
        let mut page_groups: std::collections::BTreeMap<usize, Vec<(usize, u64)>> = std::collections::BTreeMap::new();
        let reader = self.layout_reader.clone();

        // Register splits to find page boundaries
        let row_range = 0..self.row_count;
        let mut splits = BTreeSet::new();
        reader.register_splits(&[], &row_range, &mut splits)?;

        // Build cumulative row counts from splits
        let mut page_boundaries: Vec<u64> = Vec::new();
        let mut prev = 0u64;
        for split in splits {
            if split > prev {
                page_boundaries.push(split);
                prev = split;
            }
        }

        // Group indices by page using binary search on cumulative rows
        for (result_idx, &row_idx) in indices.iter().enumerate() {
            if row_idx >= self.row_count {
                vortex_bail!(
                    "Row index {} out of range (max {})",
                    row_idx,
                    self.row_count
                );
            }

            // Find page using binary search
            let page_idx = match page_boundaries.binary_search(&(row_idx + 1)) {
                Ok(idx) => idx,
                Err(idx) => idx,
            };

            // Calculate offset within page
            let page_start = if page_idx == 0 {
                0
            } else {
                page_boundaries[page_idx - 1]
            };
            let offset_in_page = row_idx - page_start;

            page_groups
                .entry(page_idx)
                .or_default()
                .push((result_idx, offset_in_page));
        }

        let num_indices = indices.len();
        let projection = self.projection.clone().unwrap_or_else(root);
        let dtype = self.dtype.clone();

        // Check if we can use chunk-level sparse access (Phase 1 optimization)
        // Only use when we have file reference and no custom projection (identity projection)
        let use_sparse_access = self.file.is_some() && self.projection.is_none();
        let file_ref = self.file.clone();
        let single_column_idx = self.single_column_idx;

        // Create futures for each page that needs to be read
        let page_futures: Vec<_> = page_groups
            .into_iter()
            .map(|(page_idx, positions)| {
                let reader = reader.clone();
                let projection = projection.clone();
                let page_boundaries = page_boundaries.clone();
                let file_ref = file_ref.clone();
                let dtype = dtype.clone();

                async move {
                    use vortex::array::MaskFuture;
                    use vortex::mask::Mask;

                    // Extract page offsets for sparse access
                    let page_offsets: Vec<u64> = positions.iter().map(|(_, off)| *off).collect();

                    let extracted = if use_sparse_access {
                        // Phase 1: Chunk-level sparse access via LanceColumnReader
                        // This only decodes chunks containing target indices
                        let file = file_ref.as_ref().unwrap();

                        if let Some(col_idx) = single_column_idx {
                            // Single-column scan: load only the requested column
                            let layout = file.column_layout(col_idx, dtype.clone()).await?;
                            let segment_source = file.column_segment_source(col_idx).await?;
                            // Use with_batch_source for coalesced I/O
                            let column_reader = LanceColumnReader::with_batch_source(
                                layout,
                                Arc::from("value"),
                                segment_source.clone() as Arc<dyn SegmentSource>,
                                segment_source as Arc<dyn BatchSegmentSource>,
                                file.session.clone(),
                            );

                            // Use sparse access - only decodes needed chunks
                            column_reader
                                .take_page_indices(page_idx, &page_offsets)
                                .await?
                        } else if let DType::Struct(_, _) = &dtype {
                            // Multi-column case: get layouts for all fields
                            let layouts: Arc<Vec<(LanceColumnLayout, Arc<dyn SegmentSource>)>> =
                                file.get_column_layouts(&dtype).await?;

                            let schema_info = file.schema().ok_or_else(|| {
                                vortex_err!("Schema required for struct dtype")
                            })?;

                            let mut field_arrays = Vec::new();
                            for (col_idx, (layout, segment_source)) in layouts.iter().enumerate() {
                                let field_name = &schema_info.column_to_field[col_idx].name;
                                let column_reader = LanceColumnReader::new(
                                    layout.clone(),
                                    Arc::from(field_name.as_str()),
                                    segment_source.clone(),
                                    file.session.clone(),
                                );

                                // Use sparse access - only decodes needed chunks
                                let field_array = column_reader
                                    .take_page_indices(page_idx, &page_offsets)
                                    .await?;
                                field_arrays.push(field_array);
                            }

                            // Combine fields into struct
                            use vortex::array::arrays::StructArray;
                            use vortex::array::validity::Validity;
                            let field_names: Vec<vortex::dtype::FieldName> = schema_info
                                .column_to_field
                                .iter()
                                .map(|f| vortex::dtype::FieldName::from(f.name.as_str()))
                                .collect();
                            StructArray::try_new(
                                vortex::dtype::FieldNames::from(field_names),
                                field_arrays,
                                page_offsets.len(),
                                Validity::AllValid,
                            )?.into_array()
                        } else {
                            // Single column case (dtype is not struct, no single_column_idx set)
                            // Use column_segment_source for batch I/O support
                            let layout = file.column_layout(0, dtype.clone()).await?;
                            let segment_source = file.column_segment_source(0).await?;
                            let column_reader = LanceColumnReader::with_batch_source(
                                layout,
                                Arc::from("value"),
                                segment_source.clone() as Arc<dyn SegmentSource>,
                                segment_source as Arc<dyn BatchSegmentSource>,
                                file.session.clone(),
                            );

                            // Use sparse access - only decodes needed chunks
                            column_reader
                                .take_page_indices(page_idx, &page_offsets)
                                .await?
                        }
                    } else {
                        // Fallback: Full page read + take (current approach)
                        // Calculate row range for this page
                        let page_start = if page_idx == 0 {
                            0
                        } else {
                            page_boundaries[page_idx - 1]
                        };
                        let page_end = page_boundaries.get(page_idx).copied().unwrap_or(page_start);
                        let range = page_start..page_end;
                        let page_len = (range.end - range.start) as usize;

                        // Read the entire page
                        let mask = MaskFuture::ready(Mask::new_true(page_len));
                        let page_array = reader
                            .projection_evaluation(&range, &projection, mask)?
                            .await?;

                        // Build indices array for take operation
                        let indices_array = PrimitiveArray::from_iter(page_offsets.clone()).into_array();

                        // Extract the target rows using take
                        take(&page_array, &indices_array)?
                    };

                    // Return result positions along with the extracted array
                    let result_positions: Vec<usize> =
                        positions.iter().map(|(pos, _)| *pos).collect();
                    Ok((result_positions, extracted))
                }
                .boxed()
            })
            .collect();

        Ok(RowIndicesScan {
            page_futures,
            num_indices,
            dtype,
            indices_sorted,
        })
    }
}

/// Result of building a row indices scan.
pub struct RowIndicesScan {
    /// Futures that read pages and extract target rows.
    /// Each future returns (result_positions, extracted_array) where:
    /// - result_positions: indices in the final result array
    /// - extracted_array: the rows extracted from this page
    page_futures: Vec<futures::future::BoxFuture<'static, VortexResult<(Vec<usize>, ArrayRef)>>>,
    /// Total number of indices requested
    num_indices: usize,
    /// Data type of the result
    dtype: DType,
    /// Whether the original indices were sorted
    indices_sorted: bool,
}

impl RowIndicesScan {
    /// Execute all page reads and collect results into a single array.
    pub async fn collect(self) -> VortexResult<ArrayRef> {
        use vortex::array::arrays::PrimitiveArray;
        use vortex::compute::take;

        // Execute all futures concurrently
        let mut results: Vec<(Vec<usize>, ArrayRef)> =
            futures::future::try_join_all(self.page_futures).await?;

        // If only one page was accessed and indices are in order, we can return directly
        if results.len() == 1 {
            let (ref positions, _) = results[0];
            // Check if positions are already in order [0, 1, 2, ...]
            let in_order = positions.iter().enumerate().all(|(i, &p)| p == i);
            if in_order {
                return Ok(results.remove(0).1);
            }
        }

        // Fast path: if original indices were sorted, results are naturally ordered
        // Just need to ensure each page's results are in order and concatenate
        if self.indices_sorted {
            // Pages are already in order, just check/fix ordering within each page
            let mut ordered_arrays = Vec::with_capacity(results.len());

            for (positions, array) in results {
                // Sorted input means positions within a page should already be ordered
                // But verify to be safe
                let in_order = positions.windows(2).all(|w| w[0] < w[1]);

                if in_order {
                    ordered_arrays.push(array);
                } else {
                    // Rare case: need to reorder within this page
                    let mut index_map: Vec<(usize, usize)> = positions
                        .into_iter()
                        .enumerate()
                        .map(|(i, pos)| (pos, i))
                        .collect();
                    index_map.sort_by_key(|(pos, _)| *pos);

                    let reorder_indices: Vec<u64> = index_map
                        .into_iter()
                        .map(|(_, orig_idx)| orig_idx as u64)
                        .collect();
                    let reorder_array = PrimitiveArray::from_iter(reorder_indices).into_array();
                    ordered_arrays.push(take(&array, &reorder_array)?);
                }
            }

            // Concatenate in order
            if ordered_arrays.len() == 1 {
                return Ok(ordered_arrays.into_iter().next().unwrap());
            } else {
                return Ok(ChunkedArray::try_new(ordered_arrays, self.dtype.clone())?.into_array());
            }
        }

        // General case: use scatter-assembly to handle interleaved positions correctly
        // This is necessary because positions from different pages can interleave,
        // e.g., page A has positions [0, 5] and page B has [2, 3], so correct order
        // is [A[0], B[0], B[1], A[1]] for positions [0, 2, 3, 5].

        // Collect all (final_position, page_idx, idx_within_page) tuples
        let mut position_map: Vec<(usize, usize, usize)> = Vec::with_capacity(self.num_indices);
        for (page_idx, (positions, _)) in results.iter().enumerate() {
            for (idx_in_page, &final_pos) in positions.iter().enumerate() {
                position_map.push((final_pos, page_idx, idx_in_page));
            }
        }

        // Sort by final position to get correct output order
        position_map.sort_by_key(|(pos, _, _)| *pos);

        // Now we need to build the result by taking from each page array
        // Group consecutive items from the same page to minimize take operations
        let mut ordered_arrays: Vec<ArrayRef> = Vec::new();
        let mut i = 0;

        while i < position_map.len() {
            let (_, page_idx, _) = position_map[i];

            // Find the run of consecutive items from the same page
            let run_start = i;
            while i < position_map.len() && position_map[i].1 == page_idx {
                i += 1;
            }

            // Extract indices within this page for this run
            let page_indices: Vec<u64> = position_map[run_start..i]
                .iter()
                .map(|(_, _, idx_in_page)| *idx_in_page as u64)
                .collect();

            let (_, ref array) = results[page_idx];

            // Check if indices are already [0, 1, 2, ...] consecutive
            let is_consecutive = page_indices.iter().enumerate()
                .all(|(i, &idx)| idx == page_indices[0] + i as u64);
            let is_full_array = is_consecutive
                && page_indices[0] == 0
                && page_indices.len() == array.len();

            if is_full_array {
                // Use the whole array directly
                ordered_arrays.push(array.clone());
            } else {
                // Use take to extract the needed indices
                let indices_array = PrimitiveArray::from_iter(page_indices).into_array();
                ordered_arrays.push(take(array, &indices_array)?);
            }
        }

        // Concatenate arrays that are now in the correct order
        if ordered_arrays.len() == 1 {
            Ok(ordered_arrays.into_iter().next().unwrap())
        } else {
            Ok(ChunkedArray::try_new(ordered_arrays, self.dtype.clone())?.into_array())
        }
    }

    /// Get the number of indices in this scan.
    pub fn num_indices(&self) -> usize {
        self.num_indices
    }

    /// Get the data type of the result.
    pub fn dtype(&self) -> &DType {
        &self.dtype
    }
}

/// Create a stable, canonical cache key from a DType.
///
/// This function generates a deterministic string representation that is
/// stable across Rust versions, unlike Debug output which may change.
/// For struct types, it recursively includes field names and types to
/// prevent cache collisions between different struct schemas.
fn dtype_to_cache_key(dtype: &DType) -> String {
    match dtype {
        DType::Null => "null".to_string(),
        DType::Bool(n) => format!("bool:{}", nullability_str(n)),
        DType::Primitive(ptype, n) => format!("prim:{:?}:{}", ptype, nullability_str(n)),
        DType::Utf8(n) => format!("utf8:{}", nullability_str(n)),
        DType::Binary(n) => format!("binary:{}", nullability_str(n)),
        DType::Struct(fields, n) => {
            // Include field names and types recursively to prevent collisions
            // between different struct schemas with the same field count
            let mut field_parts = Vec::with_capacity(fields.names().len());
            for (name, dtype) in fields.names().iter().zip(fields.fields()) {
                field_parts.push(format!("{}={}", name, dtype_to_cache_key(&dtype)));
            }
            format!("struct:[{}]:{}", field_parts.join(","), nullability_str(n))
        }
        DType::List(inner, n) => {
            format!("list:{}:{}", dtype_to_cache_key(inner), nullability_str(n))
        }
        DType::FixedSizeList(inner, size, n) => {
            format!(
                "fsl:{}:{}:{}",
                dtype_to_cache_key(inner),
                size,
                nullability_str(n)
            )
        }
        DType::Decimal(decimal_dtype, n) => {
            format!(
                "decimal:{}:{}:{}",
                decimal_dtype.precision(),
                decimal_dtype.scale(),
                nullability_str(n)
            )
        }
        DType::Extension(ext) => format!("ext:{}", ext.id()),
    }
}

/// Convert Nullability to a stable string.
fn nullability_str(n: &vortex::dtype::Nullability) -> &'static str {
    match n {
        vortex::dtype::Nullability::NonNullable => "nn",
        vortex::dtype::Nullability::Nullable => "n",
    }
}

#[cfg(test)]
mod tests {
    // Integration tests will be in tests/lance_file.rs
}

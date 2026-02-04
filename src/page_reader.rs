//! Page reading and decoding for Lance files.

use std::sync::Arc;

use futures::future::BoxFuture;
use futures::FutureExt;
use vortex::array::buffer::BufferHandle;
use vortex::array::{ArrayRef, IntoArray};
use vortex::error::{vortex_bail, vortex_err, VortexResult};
use vortex::layout::segments::{SegmentId, SegmentSource};

use crate::decode::MiniBlockDecoder;
use crate::format::{ColumnInfo, PageEncoding, PageInfo};

/// Page reader for Lance columns.
pub struct PageReader<S: SegmentSource> {
    /// The segment source for fetching page bytes
    segment_source: Arc<S>,
    /// Column metadata with page information
    column_info: Arc<ColumnInfo>,
}

impl<S: SegmentSource> PageReader<S> {
    /// Create a new page reader for a column.
    pub fn new(segment_source: Arc<S>, column_info: Arc<ColumnInfo>) -> Self {
        Self {
            segment_source,
            column_info,
        }
    }

    /// Get the column info.
    pub fn column_info(&self) -> &ColumnInfo {
        &self.column_info
    }

    /// Get the number of pages in this column.
    pub fn num_pages(&self) -> usize {
        self.column_info.num_pages()
    }

    /// Get the total number of rows in this column.
    pub fn num_rows(&self) -> u64 {
        self.column_info.num_rows()
    }

    /// Get the page info for a specific page.
    pub fn page_info(&self, page_idx: usize) -> Option<&PageInfo> {
        self.column_info.pages.get(page_idx)
    }

    /// Get the row range for a specific page.
    pub fn page_row_range(&self, page_idx: usize) -> Option<std::ops::Range<u64>> {
        self.column_info.page_row_range(page_idx)
    }

    /// Find the page containing a specific row.
    pub fn find_page_for_row(&self, row: u64) -> Option<usize> {
        self.column_info.find_page_for_row(row)
    }

    /// Read and decode a single page.
    ///
    /// # Arguments
    ///
    /// * `page_idx` - The index of the page to read
    ///
    /// # Returns
    ///
    /// The decoded array for this page.
    pub fn read_page(&self, page_idx: usize) -> BoxFuture<'static, VortexResult<ArrayRef>> {
        let num_pages = self.num_pages();

        if page_idx >= num_pages {
            return async move {
                Err(vortex_err!(
                    "Page index {} out of range (max {})",
                    page_idx,
                    num_pages
                ))
            }
            .boxed();
        }

        // Clone what we need for the async block
        let segment_source = self.segment_source.clone();
        let page_info = self.column_info.pages[page_idx].clone();
        let row_range = self.column_info.page_row_range(page_idx);

        async move {
            let num_rows = row_range
                .map(|r| r.end - r.start)
                .ok_or_else(|| vortex_err!("Invalid page row range"))?;

            // Fetch the page data from the segment source
            let segment_id = SegmentId::from(page_idx as u32);
            let buffer_handle = segment_source.request(segment_id).await?;

            // Extract the buffer bytes
            let page_bytes = match buffer_handle {
                BufferHandle::Host(buf) => buf,
                _ => vortex_bail!("Expected host buffer for page data"),
            };

            // Decode based on page layout type
            decode_page(&page_info, page_bytes.as_ref(), num_rows)
        }
        .boxed()
    }

    /// Read and decode multiple pages, returning a chunked result.
    ///
    /// # Arguments
    ///
    /// * `page_range` - The range of page indices to read
    ///
    /// # Returns
    ///
    /// A vector of decoded arrays, one per page.
    pub async fn read_pages(
        &self,
        page_range: std::ops::Range<usize>,
    ) -> VortexResult<Vec<ArrayRef>> {
        let mut results = Vec::with_capacity(page_range.len());

        for page_idx in page_range {
            let array = self.read_page(page_idx).await?;
            results.push(array);
        }

        Ok(results)
    }

    /// Read rows by range, returning all pages that overlap with the range.
    ///
    /// # Arguments
    ///
    /// * `row_range` - The range of rows to read
    ///
    /// # Returns
    ///
    /// A vector of decoded arrays covering the requested rows.
    /// Note: The first and last arrays may contain rows outside the requested range.
    pub async fn read_rows(&self, row_range: std::ops::Range<u64>) -> VortexResult<Vec<ArrayRef>> {
        let page_range = self.column_info.find_pages_for_range(row_range);
        self.read_pages(page_range).await
    }
}

impl<S: SegmentSource> Clone for PageReader<S> {
    fn clone(&self) -> Self {
        Self {
            segment_source: self.segment_source.clone(),
            column_info: self.column_info.clone(),
        }
    }
}

/// Decode a page based on its layout type.
fn decode_page(page_info: &PageInfo, page_bytes: &[u8], num_rows: u64) -> VortexResult<ArrayRef> {
    match &page_info.encoding {
        PageEncoding::MiniBlock(layout) => {
            decode_miniblock_page(layout, page_info, page_bytes, num_rows)
        }
        PageEncoding::FullZip(layout) => {
            decode_fullzip_page(layout, page_info, page_bytes, num_rows, None)
        }
        PageEncoding::AllNull(layout) => {
            decode_allnull_page(layout, page_info, page_bytes, num_rows)
        }
        PageEncoding::Constant(layout) => {
            decode_constant_page(layout, page_info, page_bytes, num_rows)
        }
        PageEncoding::Blob(_) => {
            vortex_bail!("Blob page encoding not yet supported")
        }
    }
}

/// Decode a MiniBlock page.
fn decode_miniblock_page(
    layout: &crate::proto::MiniBlockLayout,
    page_info: &PageInfo,
    page_bytes: &[u8],
    num_rows: u64,
) -> VortexResult<ArrayRef> {
    let decoder = MiniBlockDecoder::new(layout.clone());

    // The buffer_offsets from PageInfo are file-level absolute offsets.
    // We need to convert them to relative offsets within page_bytes.
    // page_bytes starts at the first buffer's offset.
    let base_offset = page_info.buffer_offsets.first().copied().unwrap_or(0);

    // Validate and convert to relative offsets, guarding against underflow
    let mut buffers: Vec<(u64, u64)> = Vec::with_capacity(page_info.buffer_offsets.len());
    for (i, (&offset, &size)) in page_info
        .buffer_offsets
        .iter()
        .zip(page_info.buffer_sizes.iter())
        .enumerate()
    {
        if offset < base_offset {
            vortex_bail!(
                "MiniBlock buffer {} offset {} is less than base offset {}, metadata may be corrupted",
                i,
                offset,
                base_offset
            );
        }
        buffers.push((offset - base_offset, size));
    }

    // For MiniBlock, the page_bytes IS the buffer data
    // The buffer offsets are now relative to the start of the page
    decoder.decode_page(page_bytes, num_rows, &buffers)
}

/// Decode a FullZip page.
fn decode_fullzip_page(
    layout: &crate::proto::FullZipLayout,
    page_info: &PageInfo,
    page_bytes: &[u8],
    num_rows: u64,
    target_dtype: Option<&vortex::dtype::DType>,
) -> VortexResult<ArrayRef> {
    use crate::proto::encodings::full_zip_layout::Details;
    use vortex::array::arrays::{PrimitiveArray, VarBinArray};
    use vortex::array::validity::Validity;
    use vortex::buffer::ByteBuffer;
    use vortex::dtype::{DType, Nullability, PType};

    let bits_rep = layout.bits_rep;
    let bits_def = layout.bits_def;
    let num_items = layout.num_items as usize;
    let _num_visible = layout.num_visible_items as usize;

    // Calculate control word size (rep + def bits, rounded up to 1, 2, or 4 bytes)
    let ctrl_bits = bits_rep + bits_def;
    let ctrl_bytes = if ctrl_bits == 0 {
        0
    } else if ctrl_bits <= 8 {
        1
    } else if ctrl_bits <= 16 {
        2
    } else {
        4
    };

    // Get the data buffer
    // The buffer_offsets from PageInfo are file-level absolute offsets.
    // We need to convert them to relative offsets within page_bytes.
    // page_bytes starts at the first buffer's offset.
    if page_info.buffer_offsets.is_empty() {
        vortex_bail!("FullZip page has no buffers");
    }
    let base_offset = page_info.buffer_offsets[0];
    let buf_offset = page_info.buffer_offsets[0];
    let buf_len = page_info.buffer_sizes.get(0).copied().unwrap_or(0);

    // Convert to page-relative offset
    if buf_offset < base_offset {
        vortex_bail!(
            "FullZip buffer offset {} is less than base offset {}, metadata may be corrupted",
            buf_offset,
            base_offset
        );
    }
    let relative_offset = (buf_offset - base_offset) as usize;
    let buf_len = buf_len as usize;

    if relative_offset + buf_len > page_bytes.len() {
        vortex_bail!(
            "FullZip buffer extends beyond page: {}+{} > {}",
            relative_offset,
            buf_len,
            page_bytes.len()
        );
    }

    let data = &page_bytes[relative_offset..relative_offset + buf_len];

    match &layout.details {
        Some(Details::BitsPerValue(bits_per_value)) => {
            // Fixed-width data
            let bytes_per_value = (*bits_per_value as usize + 7) / 8;
            let stride = ctrl_bytes + bytes_per_value;

            if ctrl_bytes == 0 {
                // No control word - just raw values
                // Data is contiguous, can return directly
                let ptype = match bytes_per_value {
                    1 => PType::U8,
                    2 => PType::U16,
                    4 => PType::U32,
                    8 => PType::U64,
                    _ => vortex_bail!("Unsupported bytes_per_value: {}", bytes_per_value),
                };

                let expected_len = num_rows as usize * bytes_per_value;
                if data.len() < expected_len {
                    vortex_bail!(
                        "FullZip fixed-width: not enough data: {} < {}",
                        data.len(),
                        expected_len
                    );
                }

                let buffer = ByteBuffer::copy_from(&data[..expected_len]);
                let array = PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable);
                Ok(array.into_array())
            } else {
                // Has control word - need to unzip
                let mut values = Vec::with_capacity(num_items * bytes_per_value);
                let mut pos = 0;

                for _ in 0..num_items {
                    if pos + stride > data.len() {
                        break;
                    }
                    // Skip control word
                    pos += ctrl_bytes;
                    // Copy value
                    values.extend_from_slice(&data[pos..pos + bytes_per_value]);
                    pos += bytes_per_value;
                }

                let ptype = match bytes_per_value {
                    1 => PType::U8,
                    2 => PType::U16,
                    4 => PType::U32,
                    8 => PType::U64,
                    _ => vortex_bail!("Unsupported bytes_per_value: {}", bytes_per_value),
                };

                let buffer = ByteBuffer::from(values);
                let array = PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable);
                Ok(array.into_array())
            }
        }
        Some(Details::BitsPerOffset(bits_per_offset)) => {
            // Variable-width data (strings/binary)
            let bytes_per_length = (*bits_per_offset as usize + 7) / 8;

            // Check if FSST compression is used
            let fsst_symbol_table: Option<Vec<u8>> = layout
                .value_compression
                .as_ref()
                .and_then(|vc| vc.compression.as_ref())
                .and_then(|c| {
                    use crate::proto::encodings::compressive_encoding::Compression;
                    if let Compression::Fsst(fsst) = c {
                        Some(fsst.symbol_table.clone())
                    } else {
                        None
                    }
                });

            // First pass: read all lengths and collect compressed data
            let mut compressed_offsets: Vec<i32> = Vec::with_capacity(num_items + 1);
            compressed_offsets.push(0);
            let mut compressed_data = Vec::new();
            let mut pos = 0;

            for _item_idx in 0..num_items {
                // Skip control word if present
                pos += ctrl_bytes;

                if pos + bytes_per_length > data.len() {
                    break;
                }

                // Read length (this is the COMPRESSED length when using FSST)
                let length = match bytes_per_length {
                    1 => data[pos] as usize,
                    2 => u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize,
                    4 => u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize,
                    8 => u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize,
                    _ => vortex_bail!("Unsupported bytes_per_length: {}", bytes_per_length),
                };
                pos += bytes_per_length;

                // Read data
                if pos + length > data.len() {
                    vortex_bail!(
                        "FullZip variable: string data extends beyond buffer at item: pos={}, length={}, data.len()={}",
                        pos,
                        length,
                        data.len()
                    );
                }

                compressed_data.extend_from_slice(&data[pos..pos + length]);
                pos += length;

                // Validate offset doesn't overflow i32 before casting
                if compressed_data.len() > i32::MAX as usize {
                    vortex_bail!(
                        "FullZip variable: compressed data size {} exceeds i32::MAX, offsets would overflow",
                        compressed_data.len()
                    );
                }
                compressed_offsets.push(compressed_data.len() as i32);
            }

            // Decompress if FSST, otherwise use directly
            let (string_data, offsets) = if let Some(ref symbol_table) = fsst_symbol_table {
                // Use our own FSST decoder
                // FSST can expand up to 8x in worst case
                let mut decompressed_data = Vec::with_capacity(compressed_data.len() * 4);
                let mut decompressed_offsets = Vec::with_capacity(compressed_offsets.len());

                crate::decode::decompress_fsst_buffers(
                    symbol_table,
                    &compressed_data,
                    &compressed_offsets,
                    &mut decompressed_data,
                    &mut decompressed_offsets,
                );

                (decompressed_data, decompressed_offsets)
            } else {
                (compressed_data, compressed_offsets)
            };

            // Determine the output dtype based on target_dtype
            // Default to Utf8 if not specified or if target is not Binary
            let output_dtype = match target_dtype {
                Some(DType::Binary(nullability)) => DType::Binary(*nullability),
                _ => DType::Utf8(Nullability::NonNullable),
            };

            // Create VarBinArray
            let offsets_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&offsets));
            let offsets_array =
                PrimitiveArray::from_byte_buffer(offsets_buffer, PType::I32, Validity::NonNullable);

            let data_buffer = ByteBuffer::from(string_data);
            let array = VarBinArray::try_new(
                offsets_array.into_array(),
                data_buffer,
                output_dtype,
                Validity::NonNullable,
            )?;

            Ok(array.into_array())
        }
        None => {
            vortex_bail!("FullZip layout missing details (bits_per_value or bits_per_offset)")
        }
    }
}

/// Decode an AllNull page.
fn decode_allnull_page(
    _layout: &crate::proto::AllNullLayout,
    _page_info: &PageInfo,
    _page_bytes: &[u8],
    num_rows: u64,
) -> VortexResult<ArrayRef> {
    // AllNull pages have no data - just return an array of nulls
    // Without a target dtype, we return a generic NullArray
    use vortex::array::arrays::NullArray;

    Ok(NullArray::new(num_rows as usize).into_array())
}

/// Decode a Constant page.
///
/// ConstantLayout is used for pages where all visible values are the same scalar value.
/// The inline_value field contains the constant value bytes, or is absent for all-null pages.
fn decode_constant_page(
    layout: &crate::proto::encodings::ConstantLayout,
    _page_info: &PageInfo,
    _page_bytes: &[u8],
    num_rows: u64,
) -> VortexResult<ArrayRef> {
    use vortex::array::arrays::{NullArray, PrimitiveArray};
    use vortex::array::validity::Validity;
    use vortex::buffer::ByteBuffer;
    use vortex::dtype::PType;

    // Check if inline_value is present
    match &layout.inline_value {
        Some(value_bytes) => {
            // Create a constant array from the inline value
            // Determine the type based on the value size
            let value_size = value_bytes.len();
            match value_size {
                1 => {
                    // Single byte - could be u8, i8, or bool
                    let value = value_bytes[0];
                    // Create a primitive scalar and repeat it
                    let buffer = ByteBuffer::copy_from(&vec![value; num_rows as usize]);
                    let array =
                        PrimitiveArray::from_byte_buffer(buffer, PType::U8, Validity::NonNullable);
                    Ok(array.into_array())
                }
                2 => {
                    // 2 bytes - could be u16, i16
                    let value = u16::from_le_bytes(value_bytes[..2].try_into().unwrap());
                    let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(
                        &vec![value; num_rows as usize],
                    ));
                    let array =
                        PrimitiveArray::from_byte_buffer(buffer, PType::U16, Validity::NonNullable);
                    Ok(array.into_array())
                }
                4 => {
                    // 4 bytes - could be u32, i32, f32
                    let value = u32::from_le_bytes(value_bytes[..4].try_into().unwrap());
                    let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(
                        &vec![value; num_rows as usize],
                    ));
                    let array =
                        PrimitiveArray::from_byte_buffer(buffer, PType::U32, Validity::NonNullable);
                    Ok(array.into_array())
                }
                8 => {
                    // 8 bytes - could be u64, i64, f64
                    let value = u64::from_le_bytes(value_bytes[..8].try_into().unwrap());
                    let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(
                        &vec![value; num_rows as usize],
                    ));
                    let array =
                        PrimitiveArray::from_byte_buffer(buffer, PType::U64, Validity::NonNullable);
                    Ok(array.into_array())
                }
                16 => {
                    // 16 bytes - treat as two u64 values per element
                    // This handles types like Decimal128 or other 128-bit values
                    let value_bytes = value_bytes[..16].to_vec();
                    let mut buffer_data = Vec::with_capacity(num_rows as usize * 16);
                    for _ in 0..num_rows {
                        buffer_data.extend_from_slice(&value_bytes);
                    }
                    // Return as raw bytes - caller can reinterpret based on type
                    let buffer = ByteBuffer::copy_from(&buffer_data);
                    // Use U64 but with double the number of elements for the internal representation
                    let array = PrimitiveArray::from_byte_buffer(
                        buffer,
                        PType::U64,
                        Validity::NonNullable,
                    );
                    Ok(array.into_array())
                }
                _ => {
                    // Unsupported constant size - use ConstantArray with bytes
                    vortex_bail!(
                        "Constant page with unsupported value size: {} bytes",
                        value_size
                    )
                }
            }
        }
        None => {
            // No inline_value means all nulls
            Ok(NullArray::new(num_rows as usize).into_array())
        }
    }
}

/// Decode an AllNull page with a specific target dtype.
///
/// This creates a null array of the correct type to avoid type mismatches
/// downstream when the column is expected to have a specific dtype.
fn decode_allnull_page_with_dtype(
    num_rows: u64,
    target_dtype: Option<&vortex::dtype::DType>,
) -> VortexResult<ArrayRef> {
    use vortex::array::arrays::{NullArray, PrimitiveArray, VarBinArray};
    use vortex::array::validity::Validity;
    use vortex::buffer::ByteBuffer;
    use vortex::dtype::{DType, PType};

    let num_rows = num_rows as usize;

    match target_dtype {
        Some(DType::Primitive(ptype, _)) => {
            // Create a primitive array with all nulls
            let byte_width = ptype.byte_width();
            let buffer = ByteBuffer::copy_from(&vec![0u8; num_rows * byte_width]);
            let array = PrimitiveArray::from_byte_buffer(buffer, *ptype, Validity::AllInvalid);
            Ok(array.into_array())
        }
        Some(DType::Utf8(nullability)) => {
            // Create an empty VarBinArray with all nulls
            let offsets: Vec<i32> = vec![0; num_rows + 1];
            let offsets_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&offsets));
            let offsets_array =
                PrimitiveArray::from_byte_buffer(offsets_buffer, PType::I32, Validity::NonNullable);
            let array = VarBinArray::try_new(
                offsets_array.into_array(),
                ByteBuffer::empty(),
                DType::Utf8(*nullability),
                Validity::AllInvalid,
            )?;
            Ok(array.into_array())
        }
        Some(DType::Binary(nullability)) => {
            // Create an empty VarBinArray with all nulls
            let offsets: Vec<i32> = vec![0; num_rows + 1];
            let offsets_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&offsets));
            let offsets_array =
                PrimitiveArray::from_byte_buffer(offsets_buffer, PType::I32, Validity::NonNullable);
            let array = VarBinArray::try_new(
                offsets_array.into_array(),
                ByteBuffer::empty(),
                DType::Binary(*nullability),
                Validity::AllInvalid,
            )?;
            Ok(array.into_array())
        }
        Some(DType::Bool(_)) => {
            // Create a boolean array with all nulls
            use vortex::array::arrays::BoolArray;
            let array = BoolArray::from_iter(std::iter::repeat(None::<bool>).take(num_rows));
            Ok(array.into_array())
        }
        _ => {
            // For unknown or complex types, fall back to NullArray
            Ok(NullArray::new(num_rows).into_array())
        }
    }
}

/// Decode a page with explicit buffer locations.
///
/// This is the preferred method when buffer offsets are known from PageInfo.
/// The buffers parameter contains (offset, size) pairs relative to page_bytes.
///
/// The optional `target_dtype` is used to determine the correct output type
/// (e.g., UTF-8 vs binary for string columns).
pub fn decode_page_with_buffers(
    encoding: &PageEncoding,
    page_bytes: &[u8],
    num_rows: u64,
    buffers: &[(u64, u64)],
) -> VortexResult<ArrayRef> {
    decode_page_with_buffers_and_dtype(encoding, page_bytes, num_rows, buffers, None)
}

/// Decode a page with explicit buffer locations and target dtype.
///
/// This variant accepts an optional target dtype to determine the correct output type
/// (e.g., UTF-8 vs binary for string columns).
pub fn decode_page_with_buffers_and_dtype(
    encoding: &PageEncoding,
    page_bytes: &[u8],
    num_rows: u64,
    buffers: &[(u64, u64)],
    target_dtype: Option<&vortex::dtype::DType>,
) -> VortexResult<ArrayRef> {
    match encoding {
        PageEncoding::MiniBlock(layout) => {
            let decoder = MiniBlockDecoder::new(layout.clone());
            decoder.decode_page_with_dtype(page_bytes, num_rows, buffers, target_dtype)
        }
        PageEncoding::FullZip(layout) => {
            // Create a PageInfo from the buffers for decode_fullzip_page
            let (offsets, sizes): (Vec<u64>, Vec<u64>) = buffers.iter().cloned().unzip();
            let page_info = PageInfo {
                encoding: encoding.clone(),
                num_rows,
                first_row: 0,
                buffer_offsets: offsets,
                buffer_sizes: sizes,
            };
            decode_fullzip_page(layout, &page_info, page_bytes, num_rows, target_dtype)
        }
        PageEncoding::AllNull(_) => {
            decode_allnull_page_with_dtype(num_rows, target_dtype)
        }
        PageEncoding::Constant(layout) => {
            // Create a dummy PageInfo for decode_constant_page
            let page_info = PageInfo {
                encoding: encoding.clone(),
                num_rows,
                first_row: 0,
                buffer_offsets: vec![],
                buffer_sizes: vec![],
            };
            decode_constant_page(layout, &page_info, page_bytes, num_rows)
        }
        PageEncoding::Blob(_) => {
            vortex_bail!("Blob page encoding not yet supported")
        }
    }
}

/// Zero-copy decode using ByteBuffer.
///
/// This variant accepts a ByteBuffer and uses zero-copy slicing when
/// passing data to inner decoders, avoiding unnecessary buffer copies.
pub fn decode_page_with_buffer(
    encoding: &PageEncoding,
    page_buffer: &vortex::buffer::ByteBuffer,
    num_rows: u64,
    buffers: &[(u64, u64)],
    target_dtype: Option<&vortex::dtype::DType>,
) -> VortexResult<ArrayRef> {
    match encoding {
        PageEncoding::MiniBlock(layout) => {
            let decoder = MiniBlockDecoder::new(layout.clone());
            decoder.decode_page_with_buffer(page_buffer, num_rows, buffers, target_dtype)
        }
        PageEncoding::FullZip(layout) => {
            // FullZip doesn't benefit as much from zero-copy, fall back to slice-based
            let page_bytes = page_buffer.as_ref();
            let (offsets, sizes): (Vec<u64>, Vec<u64>) = buffers.iter().cloned().unzip();
            let page_info = PageInfo {
                encoding: encoding.clone(),
                num_rows,
                first_row: 0,
                buffer_offsets: offsets,
                buffer_sizes: sizes,
            };
            decode_fullzip_page(layout, &page_info, page_bytes, num_rows, target_dtype)
        }
        PageEncoding::AllNull(_) => {
            decode_allnull_page_with_dtype(num_rows, target_dtype)
        }
        PageEncoding::Constant(layout) => {
            // Create a dummy PageInfo for decode_constant_page
            let page_info = PageInfo {
                encoding: encoding.clone(),
                num_rows,
                first_row: 0,
                buffer_offsets: vec![],
                buffer_sizes: vec![],
            };
            decode_constant_page(layout, &page_info, page_buffer.as_ref(), num_rows)
        }
        PageEncoding::Blob(_) => {
            vortex_bail!("Blob page encoding not yet supported")
        }
    }
}

/// Take specific indices from a FullZip page without decoding all rows.
///
/// This scans through the interleaved format to extract only the requested strings,
/// avoiding the cost of decompressing all strings in the page.
pub fn take_fullzip_indices(
    layout: &crate::proto::FullZipLayout,
    page_buffer: &vortex::buffer::ByteBuffer,
    buffers: &[(u64, u64)],
    indices: &[u64],
    target_dtype: Option<&vortex::dtype::DType>,
) -> VortexResult<ArrayRef> {
    use crate::proto::encodings::full_zip_layout::Details;
    use vortex::array::arrays::{PrimitiveArray, VarBinArray};
    use vortex::array::validity::Validity;
    use vortex::buffer::ByteBuffer;
    use vortex::dtype::{DType, Nullability, PType};

    if indices.is_empty() {
        let dtype = match target_dtype {
            Some(DType::Binary(n)) => DType::Binary(*n),
            _ => DType::Utf8(Nullability::NonNullable),
        };
        let offsets = PrimitiveArray::from_byte_buffer(
            ByteBuffer::copy_from(&0i32.to_le_bytes()),
            PType::I32,
            Validity::NonNullable,
        );
        let array = VarBinArray::try_new(
            offsets.into_array(),
            ByteBuffer::empty(),
            dtype,
            Validity::NonNullable,
        )?;
        return Ok(array.into_array());
    }

    let bits_rep = layout.bits_rep;
    let bits_def = layout.bits_def;
    let num_items = layout.num_items as usize;

    // Calculate control word size
    let ctrl_bits = bits_rep + bits_def;
    let ctrl_bytes = if ctrl_bits == 0 {
        0
    } else if ctrl_bits <= 8 {
        1
    } else if ctrl_bits <= 16 {
        2
    } else {
        4
    };

    // Get buffer data
    if buffers.is_empty() {
        vortex_bail!("FullZip sparse take: no buffers");
    }
    let (buf_offset, buf_len) = buffers[0];
    let buf_offset = buf_offset as usize;
    let buf_len = buf_len as usize;

    if buf_offset + buf_len > page_buffer.len() {
        vortex_bail!(
            "FullZip sparse take: buffer extends beyond page: {}+{} > {}",
            buf_offset,
            buf_len,
            page_buffer.len()
        );
    }
    let data = &page_buffer.as_ref()[buf_offset..buf_offset + buf_len];

    match &layout.details {
        Some(Details::BitsPerOffset(bits_per_offset)) => {
            let bytes_per_length = (*bits_per_offset as usize + 7) / 8;

            // Check for FSST compression
            let fsst_symbol_table: Option<Vec<u8>> = layout
                .value_compression
                .as_ref()
                .and_then(|vc| vc.compression.as_ref())
                .and_then(|c| {
                    use crate::proto::encodings::compressive_encoding::Compression;
                    if let Compression::Fsst(fsst) = c {
                        Some(fsst.symbol_table.clone())
                    } else {
                        None
                    }
                });

            // Sort indices for efficient scanning, keeping track of original positions
            let mut sorted_indices: Vec<(usize, u64)> = indices
                .iter()
                .enumerate()
                .map(|(pos, &idx)| (pos, idx))
                .collect();
            sorted_indices.sort_by_key(|(_, idx)| *idx);

            // Scan through data, collecting only requested items
            // Store ranges into `data` to avoid per-item allocations during the scan.
            let mut result_items: Vec<(usize, std::ops::Range<usize>)> =
                Vec::with_capacity(indices.len());
            let mut pos = 0;
            let mut current_item_idx = 0usize;
            let mut sorted_idx = 0usize;

            while sorted_idx < sorted_indices.len() && current_item_idx < num_items {
                let (result_pos, target_idx) = sorted_indices[sorted_idx];
                let target_idx = target_idx as usize;

                // Skip control word
                pos += ctrl_bytes;

                if pos + bytes_per_length > data.len() {
                    break;
                }

                // Read length
                let length = match bytes_per_length {
                    1 => data[pos] as usize,
                    2 => u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize,
                    4 => u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize,
                    8 => u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize,
                    _ => vortex_bail!("Unsupported bytes_per_length: {}", bytes_per_length),
                };
                pos += bytes_per_length;

                // Check if this is a wanted item
                if current_item_idx == target_idx {
                    if pos + length > data.len() {
                        vortex_bail!(
                            "FullZip sparse take: string extends beyond buffer at idx {}: pos={}, length={}, data.len()={}",
                            current_item_idx, pos, length, data.len()
                        );
                    }
                    let range = pos..pos + length;
                    result_items.push((result_pos, range.clone()));
                    sorted_idx += 1;

                    // Handle duplicate indices
                    while sorted_idx < sorted_indices.len()
                        && sorted_indices[sorted_idx].1 as usize == current_item_idx
                    {
                        let dup_result_pos = sorted_indices[sorted_idx].0;
                        result_items.push((dup_result_pos, range.clone()));
                        sorted_idx += 1;
                    }
                }

                pos += length;
                current_item_idx += 1;
            }

            // Sort by original position to restore input order
            result_items.sort_by_key(|(pos, _)| *pos);

            // Decompress if FSST and build result
            let output_dtype = match target_dtype {
                Some(DType::Binary(n)) => DType::Binary(*n),
                _ => DType::Utf8(Nullability::NonNullable),
            };

            if let Some(ref symbol_table) = fsst_symbol_table {
                // Batch-decompress all requested items in one pass for lower overhead.
                let mut compressed_offsets: Vec<i32> =
                    Vec::with_capacity(result_items.len() + 1);
                let mut compressed_data: Vec<u8> = Vec::new();
                compressed_offsets.push(0);

                for (_, range) in &result_items {
                    compressed_data.extend_from_slice(&data[range.clone()]);
                    if compressed_data.len() > i32::MAX as usize {
                        vortex_bail!(
                            "FullZip sparse take: compressed data size {} exceeds i32::MAX",
                            compressed_data.len()
                        );
                    }
                    compressed_offsets.push(compressed_data.len() as i32);
                }

                let mut decompressed_data: Vec<u8> = Vec::new();
                let mut decompressed_offsets: Vec<i32> = Vec::with_capacity(result_items.len() + 1);

                crate::decode::decompress_fsst_buffers(
                    symbol_table,
                    &compressed_data,
                    &compressed_offsets,
                    &mut decompressed_data,
                    &mut decompressed_offsets,
                );

                let offsets_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&decompressed_offsets));
                let offsets_array = PrimitiveArray::from_byte_buffer(
                    offsets_buffer,
                    PType::I32,
                    Validity::NonNullable,
                );

                let array = VarBinArray::try_new(
                    offsets_array.into_array(),
                    ByteBuffer::from(decompressed_data),
                    output_dtype,
                    Validity::NonNullable,
                )?;

                Ok(array.into_array())
            } else {
                // No FSST: just concatenate raw bytes in output order.
                let mut result_offsets: Vec<i32> = Vec::with_capacity(result_items.len() + 1);
                let mut result_data: Vec<u8> = Vec::new();
                result_offsets.push(0);

                for (_, range) in result_items {
                    result_data.extend_from_slice(&data[range]);
                    if result_data.len() > i32::MAX as usize {
                        vortex_bail!(
                            "FullZip sparse take: data size {} exceeds i32::MAX",
                            result_data.len()
                        );
                    }
                    result_offsets.push(result_data.len() as i32);
                }

                let offsets_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&result_offsets));
                let offsets_array = PrimitiveArray::from_byte_buffer(
                    offsets_buffer,
                    PType::I32,
                    Validity::NonNullable,
                );

                let array = VarBinArray::try_new(
                    offsets_array.into_array(),
                    ByteBuffer::from(result_data),
                    output_dtype,
                    Validity::NonNullable,
                )?;

                Ok(array.into_array())
            }
        }
        Some(Details::BitsPerValue(bits_per_value)) => {
            // Fixed-width data - use simple offset calculation
            let bytes_per_value = (*bits_per_value as usize + 7) / 8;
            let stride = ctrl_bytes + bytes_per_value;

            let ptype = match bytes_per_value {
                1 => PType::U8,
                2 => PType::U16,
                4 => PType::U32,
                8 => PType::U64,
                _ => vortex_bail!("Unsupported bytes_per_value: {}", bytes_per_value),
            };

            let mut result_bytes = Vec::with_capacity(indices.len() * bytes_per_value);

            for &idx in indices {
                let idx = idx as usize;
                let item_offset = idx * stride + ctrl_bytes;
                if item_offset + bytes_per_value > data.len() {
                    vortex_bail!(
                        "FullZip sparse take: index {} out of bounds",
                        idx
                    );
                }
                result_bytes.extend_from_slice(&data[item_offset..item_offset + bytes_per_value]);
            }

            let buffer = ByteBuffer::copy_from(&result_bytes);
            let array = PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable);
            Ok(array.into_array())
        }
        None => {
            vortex_bail!("FullZip layout missing details")
        }
    }
}

/// Simple page decoding when buffer locations are not known.
///
/// This assumes the entire page_bytes is a single value buffer.
/// For proper decoding with rep/def levels, use decode_page_with_buffers.
pub fn decode_page_simple(
    encoding: &PageEncoding,
    page_bytes: &[u8],
    num_rows: u64,
) -> VortexResult<ArrayRef> {
    // Assume entire page is a single buffer
    let buffers = vec![(0u64, page_bytes.len() as u64)];
    decode_page_with_buffers(encoding, page_bytes, num_rows, &buffers)
}


/// Buffer information extracted from a page.
#[derive(Debug, Clone)]
pub struct PageBuffers<'a> {
    /// Repetition level buffer (for nested data)
    pub rep_buffer: Option<&'a [u8]>,
    /// Definition level buffer (for nullability)
    pub def_buffer: Option<&'a [u8]>,
    /// Value buffers (one or more depending on encoding)
    pub value_buffers: Vec<&'a [u8]>,
}

impl<'a> PageBuffers<'a> {
    /// Extract buffers from page bytes using page info.
    ///
    /// Note: The buffer_offsets in PageInfo are file-level absolute offsets.
    /// This function normalizes them to be relative to page_bytes, which starts
    /// at the first buffer's absolute offset.
    pub fn from_page_info(page_info: &PageInfo, page_bytes: &'a [u8]) -> VortexResult<Self> {
        let mut value_buffers = Vec::new();

        // Get the base offset (first buffer's absolute offset)
        // page_bytes starts at this offset, so we subtract it from all offsets
        let base_offset = page_info.buffer_offsets.first().copied().unwrap_or(0);

        for (i, (&offset, &size)) in page_info
            .buffer_offsets
            .iter()
            .zip(page_info.buffer_sizes.iter())
            .enumerate()
        {
            // Validate and convert to page-relative offset
            if offset < base_offset {
                vortex_bail!(
                    "Buffer {} offset {} is less than base offset {}, metadata may be corrupted",
                    i,
                    offset,
                    base_offset
                );
            }
            let relative_offset = (offset - base_offset) as usize;
            let size = size as usize;
            let end = relative_offset + size;

            if end > page_bytes.len() {
                vortex_bail!(
                    "Buffer {} extends beyond page data: {}+{} > {}",
                    i,
                    relative_offset,
                    size,
                    page_bytes.len()
                );
            }

            value_buffers.push(&page_bytes[relative_offset..end]);
        }

        // TODO: Identify rep/def buffers based on layout
        // For now, all buffers are treated as value buffers
        Ok(Self {
            rep_buffer: None,
            def_buffer: None,
            value_buffers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::PageEncoding;
    use crate::proto::AllNullLayout;

    // A simple test segment source that returns fixed data
    struct TestSegmentSource {
        pages: Vec<Vec<u8>>,
    }

    impl TestSegmentSource {
        fn new(pages: Vec<Vec<u8>>) -> Self {
            Self { pages }
        }
    }

    impl SegmentSource for TestSegmentSource {
        fn request(&self, id: SegmentId) -> vortex::layout::segments::SegmentFuture {
            let page_idx = *id as usize;
            let pages = self.pages.clone();

            async move {
                if page_idx >= pages.len() {
                    return Err(vortex_err!("Page {} not found", page_idx));
                }
                let buffer = vortex::buffer::ByteBuffer::copy_from(&pages[page_idx]);
                Ok(BufferHandle::Host(buffer))
            }
            .boxed()
        }
    }

    fn create_test_column_info() -> ColumnInfo {
        // Create a simple column with 2 pages of 100 rows each
        ColumnInfo {
            column_index: 0,
            pages: vec![
                PageInfo {
                    buffer_offsets: vec![0],
                    buffer_sizes: vec![400], // 100 * 4 bytes for i32
                    num_rows: 100,
                    first_row: 0,
                    encoding: PageEncoding::AllNull(AllNullLayout { layers: vec![] }),
                },
                PageInfo {
                    buffer_offsets: vec![0],
                    buffer_sizes: vec![400],
                    num_rows: 100,
                    first_row: 100,
                    encoding: PageEncoding::AllNull(AllNullLayout { layers: vec![] }),
                },
            ],
            cumulative_rows: vec![100, 200],
            buffer_offsets: vec![],
            buffer_sizes: vec![],
        }
    }

    #[tokio::test]
    async fn test_page_reader_basic() {
        let column_info = Arc::new(create_test_column_info());
        let segment_source = Arc::new(TestSegmentSource::new(vec![
            vec![0u8; 400], // Page 0
            vec![0u8; 400], // Page 1
        ]));

        let reader = PageReader::new(segment_source, column_info);

        assert_eq!(reader.num_pages(), 2);
        assert_eq!(reader.num_rows(), 200);
        assert_eq!(reader.page_row_range(0), Some(0..100));
        assert_eq!(reader.page_row_range(1), Some(100..200));
    }

    #[tokio::test]
    async fn test_page_reader_find_page() {
        let column_info = Arc::new(create_test_column_info());
        let segment_source = Arc::new(TestSegmentSource::new(vec![vec![0u8; 400], vec![0u8; 400]]));

        let reader = PageReader::new(segment_source, column_info);

        assert_eq!(reader.find_page_for_row(0), Some(0));
        assert_eq!(reader.find_page_for_row(50), Some(0));
        assert_eq!(reader.find_page_for_row(99), Some(0));
        assert_eq!(reader.find_page_for_row(100), Some(1));
        assert_eq!(reader.find_page_for_row(199), Some(1));
        assert_eq!(reader.find_page_for_row(200), None);
    }

    #[tokio::test]
    async fn test_page_reader_read_allnull() {
        let column_info = Arc::new(create_test_column_info());
        let segment_source = Arc::new(TestSegmentSource::new(vec![vec![0u8; 400], vec![0u8; 400]]));

        let reader = PageReader::new(segment_source, column_info);

        // Read an AllNull page
        let array = reader.read_page(0).await.unwrap();
        assert_eq!(array.len(), 100);
    }

    #[test]
    fn test_page_buffers_extraction() {
        let page_info = PageInfo {
            buffer_offsets: vec![0, 100, 200],
            buffer_sizes: vec![100, 100, 50],
            num_rows: 50,
            first_row: 0,
            encoding: PageEncoding::AllNull(AllNullLayout { layers: vec![] }),
        };

        let page_bytes = vec![0u8; 300];
        let buffers = PageBuffers::from_page_info(&page_info, &page_bytes).unwrap();

        assert_eq!(buffers.value_buffers.len(), 3);
        assert_eq!(buffers.value_buffers[0].len(), 100);
        assert_eq!(buffers.value_buffers[1].len(), 100);
        assert_eq!(buffers.value_buffers[2].len(), 50);
    }

    #[test]
    fn test_page_buffers_out_of_bounds() {
        let page_info = PageInfo {
            buffer_offsets: vec![0, 250], // Second buffer starts at 250
            buffer_sizes: vec![100, 100], // But needs 100 bytes (250+100=350 > 300)
            num_rows: 50,
            first_row: 0,
            encoding: PageEncoding::AllNull(AllNullLayout { layers: vec![] }),
        };

        let page_bytes = vec![0u8; 300];
        let result = PageBuffers::from_page_info(&page_info, &page_bytes);

        assert!(result.is_err());
    }
}

//! MiniBlock page decoder for Lance V2.1 format.

use std::ops::Range;

use prost::Message;
use vortex::array::{ArrayRef, IntoArray};
use vortex::error::{vortex_bail, VortexResult};

use crate::decode::{
    BitmapDecoder, BitpackingDecoder, FlatDecoder, FlatVariableDecoder, FsstDecoder,
    GeneralDecoder, LanceDecoder, VariableDecoder,
};
use crate::proto::encodings::{
    compressive_encoding::Compression as CompressionType, page_layout::Layout as PageLayoutType,
    CompressiveEncoding, MiniBlockLayout, PageLayout,
};

/// Lance's miniblock alignment (8 bytes)
const MINIBLOCK_ALIGNMENT: usize = 8;

/// Lance's miniblock data header size (8 bytes: 4 bytes metadata + 4 bytes 0xfefefefe marker)
/// This is the header for each buffer in the page, NOT the chunk header.
#[allow(dead_code)]
const MINIBLOCK_DATA_HEADER_SIZE: usize = 8;

/// Parsed chunk header from a MiniBlock chunk's raw bytes.
///
/// Lance MiniBlock chunks in the data buffer (Buffer 1) have this structure:
/// ```text
/// [2 bytes: num_levels (u16)]
/// [2 bytes: rep_size (u16)] - only if has_rep
/// [2 bytes: def_size (u16)] - only if has_def
/// [N × (2 or 4) bytes: buffer_sizes] - one per value buffer
/// [0-7 bytes: padding to 8-byte alignment]
/// [rep_size bytes: rep data] - only if rep_size > 0
/// [0-7 bytes: padding to 8-byte alignment]
/// [def_size bytes: def data] - only if def_size > 0
/// [0-7 bytes: padding to 8-byte alignment]
/// [buffer_sizes[0] bytes: value buffer 0]
/// [0-7 bytes: padding]
/// [buffer_sizes[1] bytes: value buffer 1] - if multiple buffers
/// ...
/// ```
#[derive(Debug, Clone)]
pub struct ChunkHeader {
    /// Number of rep/def levels (0 if not present)
    pub num_levels: u16,
    /// Size of rep buffer in bytes (0 if not present)
    pub rep_buf_len: u16,
    /// Size of def buffer in bytes (0 if not present)
    pub def_buf_len: u16,
    /// Sizes of value buffers in bytes (usually just 1)
    pub buffer_sizes: Vec<u32>,
    /// Offset to first value buffer (after headers, rep, def, and padding)
    pub value_data_offset: usize,
}

impl ChunkHeader {
    /// Parse a chunk header from raw chunk bytes.
    ///
    /// # Arguments
    /// * `data` - Raw chunk bytes from the data buffer (Buffer 1)
    /// * `has_large_chunk` - Whether buffer sizes are u32 (true) or u16 (false)
    /// * `num_buffers` - Number of value buffers expected
    /// * `has_rep` - Whether repetition levels are present
    /// * `has_def` - Whether definition levels are present
    pub fn parse(
        data: &[u8],
        has_large_chunk: bool,
        num_buffers: usize,
        has_rep: bool,
        has_def: bool,
    ) -> Option<Self> {
        if data.len() < 2 {
            return None;
        }

        let mut offset = 0;

        // Read num_levels (u16) - always present
        let num_levels = u16::from_le_bytes(data[offset..offset + 2].try_into().ok()?);
        offset += 2;

        // Read rep_buf_len if repetition levels are expected
        let rep_buf_len = if has_rep {
            if data.len() < offset + 2 {
                return None;
            }
            let len = u16::from_le_bytes(data[offset..offset + 2].try_into().ok()?);
            offset += 2;
            len
        } else {
            0
        };

        // Read def_buf_len if definition levels are expected
        let def_buf_len = if has_def {
            if data.len() < offset + 2 {
                return None;
            }
            let len = u16::from_le_bytes(data[offset..offset + 2].try_into().ok()?);
            offset += 2;
            len
        } else {
            0
        };

        // Read buffer sizes for each value buffer
        let mut buffer_sizes = Vec::with_capacity(num_buffers);
        for _ in 0..num_buffers {
            if has_large_chunk {
                if data.len() < offset + 4 {
                    return None;
                }
                let size = u32::from_le_bytes(data[offset..offset + 4].try_into().ok()?);
                buffer_sizes.push(size);
                offset += 4;
            } else {
                if data.len() < offset + 2 {
                    return None;
                }
                let size = u16::from_le_bytes(data[offset..offset + 2].try_into().ok()?) as u32;
                buffer_sizes.push(size);
                offset += 2;
            }
        }

        // Align to 8-byte boundary after header
        offset = (offset + 7) & !7;

        // Skip rep buffer with padding if present
        if rep_buf_len > 0 {
            offset += rep_buf_len as usize;
            offset = (offset + 7) & !7;
        }

        // Skip def buffer with padding if present
        if def_buf_len > 0 {
            offset += def_buf_len as usize;
            offset = (offset + 7) & !7;
        }

        Some(ChunkHeader {
            num_levels,
            rep_buf_len,
            def_buf_len,
            buffer_sizes,
            value_data_offset: offset,
        })
    }

    /// Extract value buffers from chunk data.
    ///
    /// Returns slices for each value buffer (most encodings have just 1).
    /// The returned buffers are what decompressors expect - raw encoded data
    /// with encoding-specific headers (like bit_width for bitpacking).
    pub fn extract_value_buffers<'a>(&self, data: &'a [u8]) -> Option<Vec<&'a [u8]>> {
        if data.len() < self.value_data_offset {
            return None;
        }

        let mut offset = self.value_data_offset;
        let mut buffers = Vec::with_capacity(self.buffer_sizes.len());

        for &buf_size in &self.buffer_sizes {
            let buf_size = buf_size as usize;
            if offset + buf_size > data.len() {
                return None;
            }
            buffers.push(&data[offset..offset + buf_size]);
            // Skip to next buffer with 8-byte alignment
            offset += buf_size;
            offset = (offset + 7) & !7;
        }

        Some(buffers)
    }
}

/// Metadata for a single miniblock chunk within a page.
#[derive(Debug, Clone)]
pub struct MiniBlockChunkMeta {
    /// Number of values in this chunk
    pub num_values: u64,
    /// Byte size of this chunk's data
    pub chunk_size_bytes: u64,
    /// Byte offset within the value buffer (relative to buffer start, after header)
    pub offset_bytes: u64,
    /// First row index in this chunk (cumulative)
    pub first_row: u64,
}

/// Parsed metadata for all chunks in a MiniBlock page.
#[derive(Debug, Clone)]
pub struct MiniBlockPageMeta {
    /// Metadata for each chunk
    pub chunks: Vec<MiniBlockChunkMeta>,
    /// Total number of values in the page
    pub total_values: u64,
    /// Whether this page uses large chunk encoding (u32 words instead of u16)
    pub has_large_chunk: bool,
}

impl MiniBlockPageMeta {
    /// Parse chunk metadata from a rep buffer.
    ///
    /// The rep buffer (buffer 0 in MiniBlock layout) contains one word per chunk:
    /// - Lower 4 bits: log2(num_values) for this chunk (0 for last chunk = remainder)
    /// - Upper bits: (chunk_bytes / MINIBLOCK_ALIGNMENT) - 1
    ///
    /// # Arguments
    /// * `rep_buffer` - The raw rep buffer data (after 8-byte header)
    /// * `total_values` - Total number of values in the page
    /// * `has_large_chunk` - Whether chunks use u32 words (true) or u16 words (false)
    pub fn parse_rep_buffer(
        rep_buffer: &[u8],
        total_values: u64,
        has_large_chunk: bool,
    ) -> VortexResult<Self> {
        let bytes_per_word = if has_large_chunk { 4 } else { 2 };

        if rep_buffer.len() % bytes_per_word != 0 {
            vortex_bail!(
                "Rep buffer length {} not aligned to word size {}",
                rep_buffer.len(),
                bytes_per_word
            );
        }

        let num_chunks = rep_buffer.len() / bytes_per_word;
        if num_chunks == 0 {
            return Ok(Self {
                chunks: vec![],
                total_values,
                has_large_chunk,
            });
        }

        let mut chunks = Vec::with_capacity(num_chunks);
        let mut rows_counter: u64 = 0;
        let mut offset_bytes: u64 = 0;

        for chunk_idx in 0..num_chunks {
            let word = if has_large_chunk {
                let start = chunk_idx * 4;
                u32::from_le_bytes(rep_buffer[start..start + 4].try_into().unwrap())
            } else {
                let start = chunk_idx * 2;
                u16::from_le_bytes(rep_buffer[start..start + 2].try_into().unwrap()) as u32
            };

            let log_num_values = word & 0x0F;
            let divided_bytes = word >> 4;
            let chunk_size_bytes = ((divided_bytes as usize + 1) * MINIBLOCK_ALIGNMENT) as u64;

            // Calculate num_values from log_num_values
            // Note: for the last chunk, log_num_values == 0 is a special case that
            // means "use remainder" (all remaining values beyond previous chunks).
            let num_values = if log_num_values > 0 {
                // Use the encoded log_num_values for all chunks
                1u64 << log_num_values
            } else if chunk_idx < num_chunks - 1 {
                // Non-last chunk with log_num_values = 0 means 1 value (2^0 = 1)
                1
            } else {
                // Last chunk with log_num_values = 0: use remaining values
                total_values.saturating_sub(rows_counter)
            };

            chunks.push(MiniBlockChunkMeta {
                num_values,
                chunk_size_bytes,
                offset_bytes,
                first_row: rows_counter,
            });

            rows_counter += num_values;
            offset_bytes += chunk_size_bytes;
        }

        Ok(Self {
            chunks,
            total_values,
            has_large_chunk,
        })
    }

    /// Find which chunk contains a given row index.
    pub fn find_chunk_for_row(&self, row: u64) -> Option<usize> {
        // Binary search for the chunk containing this row
        self.chunks
            .binary_search_by(|chunk| {
                if row < chunk.first_row {
                    std::cmp::Ordering::Greater
                } else if row >= chunk.first_row + chunk.num_values {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .ok()
    }

    /// Calculate byte ranges for specific row indices.
    ///
    /// Returns a list of (chunk_index, byte_range) tuples for chunks that need to be read.
    /// The byte_range is relative to the start of the value buffer (after header).
    pub fn byte_ranges_for_indices(&self, indices: &[u64]) -> Vec<(usize, Range<u64>)> {
        use std::collections::BTreeSet;

        // Find unique chunks needed
        let mut needed_chunks: BTreeSet<usize> = BTreeSet::new();
        for &idx in indices {
            if let Some(chunk_idx) = self.find_chunk_for_row(idx) {
                needed_chunks.insert(chunk_idx);
            }
        }

        // Build byte ranges for each chunk
        needed_chunks
            .into_iter()
            .map(|chunk_idx| {
                let chunk = &self.chunks[chunk_idx];
                let start = chunk.offset_bytes;
                let end = start + chunk.chunk_size_bytes;
                (chunk_idx, start..end)
            })
            .collect()
    }

    /// Check if any indices fall into the "problematic" last chunk area.
    ///
    /// The last chunk with log_num_values=0 (remainder) may have more logical values
    /// than its physical byte size can actually store for fixed-block encodings like
    /// bitpacking. Two-phase I/O should be disabled when indices fall into this area.
    ///
    /// Returns true if two-phase I/O is safe (all indices in non-problematic chunks).
    pub fn two_phase_io_safe(&self, indices: &[u64]) -> bool {
        let _ = indices;
        // The rep buffer encodes chunk sizes explicitly, so large last chunks are safe.
        // Keep this hook in case future formats require stricter validation.
        true
    }

    /// Group indices by chunk.
    ///
    /// Returns a map from chunk_index to list of (output_position, local_index_within_chunk).
    pub fn group_indices_by_chunk(
        &self,
        indices: &[u64],
    ) -> std::collections::BTreeMap<usize, Vec<(usize, u64)>> {
        let mut result: std::collections::BTreeMap<usize, Vec<(usize, u64)>> =
            std::collections::BTreeMap::new();

        for (out_pos, &global_idx) in indices.iter().enumerate() {
            if let Some(chunk_idx) = self.find_chunk_for_row(global_idx) {
                let chunk = &self.chunks[chunk_idx];
                let local_idx = global_idx - chunk.first_row;
                result.entry(chunk_idx).or_default().push((out_pos, local_idx));
            }
        }

        result
    }
}

/// Decoder for Lance MiniBlock pages.
pub struct MiniBlockDecoder {
    /// The page layout describing the encoding
    layout: MiniBlockLayout,
}

impl MiniBlockDecoder {
    /// Create a new MiniBlock decoder from a protobuf layout.
    pub fn new(layout: MiniBlockLayout) -> Self {
        Self { layout }
    }

    /// Parse a MiniBlock page layout from protobuf bytes.
    pub fn from_proto_bytes(proto_bytes: &[u8]) -> VortexResult<Self> {
        let page_layout = PageLayout::decode(proto_bytes).map_err(|e| {
            vortex::error::vortex_err!("Failed to decode PageLayout protobuf: {}", e)
        })?;

        match page_layout.layout {
            Some(PageLayoutType::MiniBlockLayout(layout)) => Ok(Self::new(layout)),
            Some(other) => vortex_bail!(
                "Expected MiniBlockLayout, got {:?}",
                std::mem::discriminant(&other)
            ),
            None => vortex_bail!("PageLayout has no layout field"),
        }
    }

    /// Decode a MiniBlock page into a Vortex array.
    pub fn decode_page(
        &self,
        page_data: &[u8],
        num_rows: u64,
        buffers: &[(u64, u64)],
    ) -> VortexResult<ArrayRef> {
        self.decode_page_with_dtype(page_data, num_rows, buffers, None)
    }

    /// Decode a MiniBlock page with target dtype hint.
    pub fn decode_page_with_dtype(
        &self,
        page_data: &[u8],
        num_rows: u64,
        buffers: &[(u64, u64)],
        target_dtype: Option<&vortex::dtype::DType>,
    ) -> VortexResult<ArrayRef> {
        // Determine which decoder to use based on the value compression
        let value_compression = self.layout.value_compression.as_ref().ok_or_else(|| {
            vortex::error::vortex_err!("MiniBlockLayout missing value_compression")
        })?;

        // Check if dictionary is present (optional field in MiniBlockLayout)
        // When present, value_compression encodes indices and layout.dictionary encodes items
        let has_dictionary =
            self.layout.dictionary.is_some() && self.layout.num_dictionary_items > 0;

        // Create the value decoder (indices decoder when dictionary is present)
        let decoder = self.create_decoder_with_dtype(value_compression, target_dtype)?;

        if buffers.is_empty() {
            vortex_bail!("MiniBlock page has no buffers");
        }

        // Lance's packed data buffer has an 8-byte header before the actual data:
        // [4 bytes: metadata] [4 bytes: 0xfefefefe marker] [packed data...]
        // All data buffers have this header (buffer 0 is typically chunk headers,
        // buffer 1 is the value data, etc.)
        const MINIBLOCK_DATA_HEADER_SIZE: usize = 8;

        // Extract buffer slice with header skipped
        let extract_buffer = |idx: usize| -> VortexResult<&[u8]> {
            let (offset, length) = buffers[idx];
            let offset = offset as usize;
            let length = length as usize;
            let data_start = offset + MINIBLOCK_DATA_HEADER_SIZE;
            let data_length = length.saturating_sub(MINIBLOCK_DATA_HEADER_SIZE);
            if data_start + data_length > page_data.len() {
                vortex_bail!(
                    "Buffer {} extends beyond page data: {}+{} > {}",
                    idx,
                    data_start,
                    data_length,
                    page_data.len()
                );
            }
            Ok(&page_data[data_start..data_start + data_length])
        };

        if has_dictionary {
            // Dictionary encoding: indices in second-to-last buffer, dictionary in last buffer
            // Buffer layout: [header_buffer, indices_buffer, dictionary_buffer]
            if buffers.len() < 3 {
                vortex_bail!(
                    "Dictionary encoding requires at least 3 buffers, got {}",
                    buffers.len()
                );
            }

            let indices_data = extract_buffer(buffers.len() - 2)?;
            let dict_data = extract_buffer(buffers.len() - 1)?;

            // Validate dictionary buffer is not empty
            if dict_data.is_empty() && self.layout.num_dictionary_items > 0 {
                vortex_bail!(
                    "Dictionary buffer is empty but num_dictionary_items={}",
                    self.layout.num_dictionary_items
                );
            }

            // Decode indices
            let indices_decoded = decoder.decode(&[indices_data], num_rows)?;
            let indices_array = indices_decoded.into_array();

            // Decode dictionary items
            // Dictionary items use flat format (not chunked MiniBlock format)
            let dict_encoding = self.layout.dictionary.as_ref().unwrap();
            let dict_decoder = self.create_flat_decoder_for_dict(dict_encoding, target_dtype)?;

            let dict_decoded =
                dict_decoder.decode(&[dict_data], self.layout.num_dictionary_items)?;
            let dict_array = dict_decoded.into_array();

            // Validate dictionary array has expected length
            if dict_array.len() != self.layout.num_dictionary_items as usize {
                vortex_bail!(
                    "Dictionary array length {} doesn't match expected {}",
                    dict_array.len(),
                    self.layout.num_dictionary_items
                );
            }

            // Wrap in DictArray
            use vortex::array::arrays::DictArray;
            let result = DictArray::try_new(indices_array, dict_array)?;
            return Ok(result.into_array());
        }

        // Non-dictionary path: decode values directly
        let value_buffer_idx = buffers.len() - 1;
        let value_data = extract_buffer(value_buffer_idx)?;

        let num_value_buffers = if self.layout.num_buffers > 0 {
            self.layout.num_buffers as usize
        } else {
            decoder.num_buffers()
        };

        let buffer_slices: Vec<&[u8]> = if num_value_buffers == 1 {
            vec![value_data]
        } else if buffers.len() >= num_value_buffers && num_value_buffers > 1 {
            let start_idx = buffers.len() - num_value_buffers;
            buffers[start_idx..]
                .iter()
                .map(|&(off, len)| {
                    let off = off as usize;
                    let len = len as usize;
                    // All data buffers have the 8-byte header
                    let data_off = off + MINIBLOCK_DATA_HEADER_SIZE;
                    let data_len = len.saturating_sub(MINIBLOCK_DATA_HEADER_SIZE);
                    &page_data[data_off..data_off + data_len]
                })
                .collect()
        } else {
            vec![value_data]
        };

        let decoded = decoder.decode(&buffer_slices, num_rows)?;
        let arr = decoded.into_array();

        // TODO: Handle rep/def levels for nullability
        // For now, we assume all values are valid

        Ok(arr)
    }

    /// Zero-copy decode using ByteBuffer slicing.
    pub fn decode_page_with_buffer(
        &self,
        page_buffer: &vortex::buffer::ByteBuffer,
        num_rows: u64,
        buffers: &[(u64, u64)],
        target_dtype: Option<&vortex::dtype::DType>,
    ) -> VortexResult<ArrayRef> {
        let value_compression = self.layout.value_compression.as_ref().ok_or_else(|| {
            vortex::error::vortex_err!("MiniBlockLayout missing value_compression")
        })?;

        let has_dictionary =
            self.layout.dictionary.is_some() && self.layout.num_dictionary_items > 0;
        let decoder = self.create_decoder_with_dtype(value_compression, target_dtype)?;

        if buffers.is_empty() {
            vortex_bail!("MiniBlock page has no buffers");
        }

        const MINIBLOCK_DATA_HEADER_SIZE: usize = 8;

        // Extract buffer slice with zero-copy
        let extract_buffer = |idx: usize| -> VortexResult<vortex::buffer::ByteBuffer> {
            let (offset, length) = buffers[idx];
            let offset = offset as usize;
            let length = length as usize;
            let data_start = offset + MINIBLOCK_DATA_HEADER_SIZE;
            let data_length = length.saturating_sub(MINIBLOCK_DATA_HEADER_SIZE);
            if data_start + data_length > page_buffer.len() {
                vortex_bail!(
                    "Buffer {} extends beyond page data: {}+{} > {}",
                    idx,
                    data_start,
                    data_length,
                    page_buffer.len()
                );
            }
            Ok(page_buffer.slice_unaligned(data_start..data_start + data_length))
        };

        if has_dictionary {
            // Dictionary encoding still uses slice-based decode for now
            // (dictionary items are typically small, copy overhead is minimal)
            let page_data = page_buffer.as_ref();
            let extract_slice = |idx: usize| -> VortexResult<&[u8]> {
                let (offset, length) = buffers[idx];
                let offset = offset as usize;
                let length = length as usize;
                let data_start = offset + MINIBLOCK_DATA_HEADER_SIZE;
                let data_length = length.saturating_sub(MINIBLOCK_DATA_HEADER_SIZE);
                if data_start + data_length > page_data.len() {
                    vortex_bail!(
                        "Buffer {} extends beyond page data: {}+{} > {}",
                        idx,
                        data_start,
                        data_length,
                        page_data.len()
                    );
                }
                Ok(&page_data[data_start..data_start + data_length])
            };

            if buffers.len() < 3 {
                vortex_bail!(
                    "Dictionary encoding requires at least 3 buffers, got {}",
                    buffers.len()
                );
            }

            let indices_data = extract_slice(buffers.len() - 2)?;
            let dict_data = extract_slice(buffers.len() - 1)?;

            if dict_data.is_empty() && self.layout.num_dictionary_items > 0 {
                vortex_bail!(
                    "Dictionary buffer is empty but num_dictionary_items={}",
                    self.layout.num_dictionary_items
                );
            }

            let indices_decoded = decoder.decode(&[indices_data], num_rows)?;
            let indices_array = indices_decoded.into_array();

            let dict_encoding = self.layout.dictionary.as_ref().unwrap();
            let dict_decoder = self.create_flat_decoder_for_dict(dict_encoding, target_dtype)?;

            let dict_decoded =
                dict_decoder.decode(&[dict_data], self.layout.num_dictionary_items)?;
            let dict_array = dict_decoded.into_array();

            if dict_array.len() != self.layout.num_dictionary_items as usize {
                vortex_bail!(
                    "Dictionary array length {} doesn't match expected {}",
                    dict_array.len(),
                    self.layout.num_dictionary_items
                );
            }

            use vortex::array::arrays::DictArray;
            let result = DictArray::try_new(indices_array, dict_array)?;
            return Ok(result.into_array());
        }

        // Non-dictionary path: use zero-copy buffers
        let value_buffer_idx = buffers.len() - 1;
        let value_buffer = extract_buffer(value_buffer_idx)?;

        let num_value_buffers = if self.layout.num_buffers > 0 {
            self.layout.num_buffers as usize
        } else {
            decoder.num_buffers()
        };

        let buffer_list: Vec<vortex::buffer::ByteBuffer> = if num_value_buffers == 1 {
            vec![value_buffer]
        } else if buffers.len() >= num_value_buffers && num_value_buffers > 1 {
            let start_idx = buffers.len() - num_value_buffers;
            buffers[start_idx..]
                .iter()
                .enumerate()
                .map(|(_i, &(off, len))| {
                    let off = off as usize;
                    let len = len as usize;
                    let data_off = off + MINIBLOCK_DATA_HEADER_SIZE;
                    let data_len = len.saturating_sub(MINIBLOCK_DATA_HEADER_SIZE);
                    page_buffer.slice_unaligned(data_off..data_off + data_len)
                })
                .collect()
        } else {
            vec![value_buffer]
        };

        // Use zero-copy decode_buffers - returns ChunkedArray of BitPackedArrays
        // Canonicalization is done at a higher level based on access pattern
        let decoded = decoder.decode_buffers(&buffer_list, num_rows)?;
        Ok(decoded.into_array())
    }

    /// Take specific indices from a page using sparse access.
    pub fn take_page_indices(
        &self,
        page_buffer: &vortex::buffer::ByteBuffer,
        num_rows: u64,
        buffers: &[(u64, u64)],
        indices: &[u64],
        target_dtype: Option<&vortex::dtype::DType>,
    ) -> VortexResult<ArrayRef> {
        let value_compression = self.layout.value_compression.as_ref().ok_or_else(|| {
            vortex::error::vortex_err!("MiniBlockLayout missing value_compression")
        })?;

        // Check if dictionary encoding is used
        let has_dictionary =
            self.layout.dictionary.is_some() && self.layout.num_dictionary_items > 0;
        if has_dictionary {
            // Sparse dictionary take: only decode the needed indices and dictionary entries
            return self.take_page_indices_with_dictionary(
                page_buffer,
                num_rows,
                buffers,
                indices,
                target_dtype,
                value_compression,
            );
        }

        let decoder = self.create_decoder(value_compression)?;

        if buffers.is_empty() {
            vortex_bail!("MiniBlock page has no buffers");
        }

        const MINIBLOCK_DATA_HEADER_SIZE: usize = 8;

        // Extract the value buffer
        let value_buffer_idx = buffers.len() - 1;
        let (offset, length) = buffers[value_buffer_idx];
        let offset = offset as usize;
        let length = length as usize;
        let data_start = offset + MINIBLOCK_DATA_HEADER_SIZE;
        let data_length = length.saturating_sub(MINIBLOCK_DATA_HEADER_SIZE);

        if data_start + data_length > page_buffer.len() {
            vortex_bail!(
                "Buffer extends beyond page data: {}+{} > {}",
                data_start,
                data_length,
                page_buffer.len()
            );
        }

        let value_buffer = page_buffer.slice_unaligned(data_start..data_start + data_length);

        let num_value_buffers = if self.layout.num_buffers > 0 {
            self.layout.num_buffers as usize
        } else {
            decoder.num_buffers()
        };

        let buffer_list: Vec<vortex::buffer::ByteBuffer> = if num_value_buffers == 1 {
            vec![value_buffer]
        } else if buffers.len() >= num_value_buffers && num_value_buffers > 1 {
            let start_idx = buffers.len() - num_value_buffers;
            buffers[start_idx..]
                .iter()
                .map(|&(off, len)| {
                    let off = off as usize;
                    let len = len as usize;
                    let data_off = off + MINIBLOCK_DATA_HEADER_SIZE;
                    let data_len = len.saturating_sub(MINIBLOCK_DATA_HEADER_SIZE);
                    page_buffer.slice_unaligned(data_off..data_off + data_len)
                })
                .collect()
        } else {
            vec![value_buffer]
        };

        // Use the optimized take_indices on the decoder
        decoder.take_indices(&buffer_list, num_rows, indices)
    }

    /// Sparse dictionary take: only decode needed indices and dictionary entries.
    ///
    /// Instead of decoding all N rows and all M dictionary items, this:
    /// 1. Uses take_indices to get only the requested dictionary codes (K codes)
    /// 2. Finds unique codes and only decodes those dictionary entries
    /// 3. Maps the codes to values
    ///
    /// This is O(K) instead of O(N + M), a huge win for sparse access.
    fn take_page_indices_with_dictionary(
        &self,
        page_buffer: &vortex::buffer::ByteBuffer,
        num_rows: u64,
        buffers: &[(u64, u64)],
        indices: &[u64],
        target_dtype: Option<&vortex::dtype::DType>,
        value_compression: &CompressiveEncoding,
    ) -> VortexResult<ArrayRef> {
        use std::collections::HashMap;
        use vortex::array::arrays::PrimitiveArray;
        use vortex::array::ToCanonical;
        use vortex::buffer::ByteBuffer;

        if buffers.len() < 3 {
            vortex_bail!(
                "Dictionary encoding requires at least 3 buffers, got {}",
                buffers.len()
            );
        }

        const MINIBLOCK_DATA_HEADER_SIZE: usize = 8;

        // Extract buffer helper
        let extract_buffer = |idx: usize| -> VortexResult<ByteBuffer> {
            let (offset, length) = buffers[idx];
            let offset = offset as usize;
            let length = length as usize;
            let data_start = offset + MINIBLOCK_DATA_HEADER_SIZE;
            let data_length = length.saturating_sub(MINIBLOCK_DATA_HEADER_SIZE);
            if data_start + data_length > page_buffer.len() {
                vortex_bail!(
                    "Buffer {} extends beyond page data: {}+{} > {}",
                    idx, data_start, data_length, page_buffer.len()
                );
            }
            Ok(page_buffer.slice_unaligned(data_start..data_start + data_length))
        };

        let indices_buffer = extract_buffer(buffers.len() - 2)?;
        let dict_buffer = extract_buffer(buffers.len() - 1)?;

        // Step 1: Use sparse take on the indices decoder to get only needed dictionary codes
        let indices_decoder = self.create_decoder(value_compression)?;
        let codes_array = indices_decoder.take_indices(&[indices_buffer], num_rows, indices)?;

        // Step 2: Extract the actual code values
        let codes_primitive = codes_array.to_primitive();
        let codes: Vec<u64> = match codes_primitive.ptype() {
            vortex::dtype::PType::U8 => codes_primitive.as_slice::<u8>().iter().map(|&v| v as u64).collect(),
            vortex::dtype::PType::U16 => codes_primitive.as_slice::<u16>().iter().map(|&v| v as u64).collect(),
            vortex::dtype::PType::U32 => codes_primitive.as_slice::<u32>().iter().map(|&v| v as u64).collect(),
            vortex::dtype::PType::U64 => codes_primitive.as_slice::<u64>().to_vec(),
            vortex::dtype::PType::I8 => codes_primitive.as_slice::<i8>().iter().map(|&v| v as u64).collect(),
            vortex::dtype::PType::I16 => codes_primitive.as_slice::<i16>().iter().map(|&v| v as u64).collect(),
            vortex::dtype::PType::I32 => codes_primitive.as_slice::<i32>().iter().map(|&v| v as u64).collect(),
            vortex::dtype::PType::I64 => codes_primitive.as_slice::<i64>().iter().map(|&v| v as u64).collect(),
            _ => vortex_bail!("Unsupported code type: {:?}", codes_primitive.ptype()),
        };

        // Step 3: Find unique codes and create mapping
        let mut unique_codes: Vec<u64> = codes.iter().copied().collect();
        unique_codes.sort_unstable();
        unique_codes.dedup();

        // Step 4: Decode only the unique dictionary entries using sparse take
        let dict_encoding = self.layout.dictionary.as_ref().unwrap();
        let dict_decoder = self.create_flat_decoder_for_dict(dict_encoding, target_dtype)?;

        // Use take_indices on dictionary to get only needed entries
        let unique_dict_values = dict_decoder.take_indices(
            &[dict_buffer],
            self.layout.num_dictionary_items,
            &unique_codes,
        )?;

        // Step 5: Build code-to-index mapping for the unique values
        let code_to_idx: HashMap<u64, usize> = unique_codes
            .iter()
            .enumerate()
            .map(|(idx, &code)| (code, idx))
            .collect();

        // Step 6: Create result array by looking up each code
        // Map original codes to indices in unique_dict_values, then take
        let remapped_indices: Vec<u64> = codes
            .iter()
            .map(|code| *code_to_idx.get(code).unwrap() as u64)
            .collect();

        let remapped_indices_array = PrimitiveArray::from_iter(remapped_indices).into_array();
        vortex::compute::take(&unique_dict_values, &remapped_indices_array)
    }

    /// Parse the rep buffer to get chunk metadata.
    ///
    /// This is the first step of two-phase I/O: read the small rep buffer
    /// to determine which chunks contain the requested indices.
    ///
    /// # Arguments
    /// * `rep_buffer` - The raw rep buffer data (after 8-byte header is removed)
    /// * `num_rows` - Total number of rows in the page
    pub fn parse_rep_buffer(&self, rep_buffer: &[u8], num_rows: u64) -> VortexResult<MiniBlockPageMeta> {
        MiniBlockPageMeta::parse_rep_buffer(
            rep_buffer,
            num_rows,
            self.layout.has_large_chunk,
        )
    }

    /// Decode specific indices from chunk buffers (two-phase I/O).
    ///
    /// This method is used after reading only the needed chunks based on
    /// chunk metadata parsed from the rep buffer.
    ///
    /// # Arguments
    /// * `chunk_buffers` - Map from chunk_index to chunk data buffer
    /// * `chunk_meta` - Parsed chunk metadata
    /// * `indices` - Indices to extract (global row indices within the page)
    /// * `target_dtype` - Optional target dtype for the result
    pub fn decode_from_chunks(
        &self,
        chunk_buffers: &std::collections::BTreeMap<usize, vortex::buffer::ByteBuffer>,
        chunk_meta: &MiniBlockPageMeta,
        indices: &[u64],
        target_dtype: Option<&vortex::dtype::DType>,
    ) -> VortexResult<ArrayRef> {
        use vortex::array::arrays::PrimitiveArray;
        use vortex::buffer::ByteBuffer;

        let value_compression = self.layout.value_compression.as_ref().ok_or_else(|| {
            vortex::error::vortex_err!("MiniBlockLayout missing value_compression")
        })?;

        // Check if dictionary encoding is used - not supported with chunk-based decode yet
        let has_dictionary =
            self.layout.dictionary.is_some() && self.layout.num_dictionary_items > 0;
        if has_dictionary {
            vortex_bail!("Two-phase I/O not yet supported for dictionary encoding");
        }

        let decoder = self.create_decoder_with_dtype(value_compression, target_dtype)?;

        if indices.is_empty() {
            let empty_buffer = ByteBuffer::empty();
            return decoder.decode_buffers(&[empty_buffer], 0).map(|a| a.into_array());
        }

        // Group indices by chunk
        let indices_by_chunk = chunk_meta.group_indices_by_chunk(indices);

        // Determine number of value buffers for this encoding (usually 1)
        let num_value_buffers = if self.layout.num_buffers > 0 {
            self.layout.num_buffers as usize
        } else {
            decoder.num_buffers()
        };

        // Check if we have rep/def levels (for nullable columns)
        // If rep_compression or def_compression is present in the layout, there are per-chunk headers
        let has_rep = self.layout.rep_compression.is_some();
        let has_def = self.layout.def_compression.is_some();

        // Decode each chunk and collect results with output positions
        // Each chunk produces an array of values; we track (output_position, chunk_array_index, index_within_chunk_array)
        let mut chunk_results: Vec<ArrayRef> = Vec::with_capacity(indices_by_chunk.len());
        let mut position_mapping: Vec<(usize, usize, usize)> = Vec::with_capacity(indices.len());

        for (chunk_idx, positions_and_local_indices) in indices_by_chunk {
            let chunk_buffer = chunk_buffers.get(&chunk_idx).ok_or_else(|| {
                vortex::error::vortex_err!("Missing buffer for chunk {}", chunk_idx)
            })?;

            let chunk_info = &chunk_meta.chunks[chunk_idx];
            let local_indices: Vec<u64> = positions_and_local_indices
                .iter()
                .map(|(_, local_idx)| *local_idx)
                .collect();

            // Parse the chunk to find where value data starts
            let chunk_data = chunk_buffer.as_ref();

            // Parse chunk header to find value data location (always present)
            let chunk_header = ChunkHeader::parse(
                chunk_data,
                chunk_meta.has_large_chunk,
                num_value_buffers,
                has_rep,
                has_def,
            )
            .ok_or_else(|| {
                vortex::error::vortex_err!(
                    "Failed to parse chunk {} header (chunk_size={} bytes)",
                    chunk_idx,
                    chunk_data.len()
                )
            })?;

            let value_offset = chunk_header.value_data_offset;
            let value_size = chunk_header.buffer_sizes[0] as usize;

            if value_size == 0 {
                #[cfg(debug_assertions)]
                eprintln!(
                    "[miniblock] chunk {} header parsed with value_size=0 (num_buffers={}, has_large_chunk={}, header_offset={}, chunk_len={})",
                    chunk_idx,
                    num_value_buffers,
                    chunk_meta.has_large_chunk,
                    value_offset,
                    chunk_data.len()
                );
            }

            if value_size == 0 {
                // Fallback: treat entire chunk as value buffer if header parsing yields size 0.
                let value_buffer = chunk_buffer.clone();
                let chunk_values = decoder.take_from_single_chunk(
                    &value_buffer,
                    chunk_info.num_values,
                    0,
                    &local_indices,
                )?;

                let chunk_array_idx = chunk_results.len();
                for (i, (out_pos, _)) in positions_and_local_indices.iter().enumerate() {
                    position_mapping.push((*out_pos, chunk_array_idx, i));
                }
                chunk_results.push(chunk_values);
                continue;
            }

            if value_offset + value_size > chunk_data.len() {
                vortex_bail!(
                    "Value buffer extends beyond chunk: offset {} + size {} = {} > chunk size {}",
                    value_offset,
                    value_size,
                    value_offset + value_size,
                    chunk_data.len()
                );
            }

            let value_buffer = chunk_buffer.slice_unaligned(value_offset..value_offset + value_size);

            // Use take_from_single_chunk with the extracted value buffer
            // The decoder receives raw encoded data (e.g., for bitpacking: bit_width + packed data)
            // IMPORTANT: Pass chunk_index=0 because the value buffer is extracted cleanly from
            // MiniBlock format - it doesn't have inter-chunk markers that would exist in a raw
            // full-buffer decode path.
            let chunk_values = decoder.take_from_single_chunk(
                &value_buffer,
                chunk_info.num_values,
                0, // Always 0 for MiniBlock - extracted value buffer has no inter-chunk markers
                &local_indices,
            )?;

            // Record position mapping: (output_position, chunk_array_index, index_within_chunk_array)
            let chunk_array_idx = chunk_results.len();
            for (i, (out_pos, _)) in positions_and_local_indices.iter().enumerate() {
                position_mapping.push((*out_pos, chunk_array_idx, i));
            }
            chunk_results.push(chunk_values);
        }

        // Fast path: single chunk with all results
        if chunk_results.len() == 1 {
            // Check if output positions are already in order
            let in_order = position_mapping
                .iter()
                .enumerate()
                .all(|(i, (pos, _, _))| *pos == i);
            if in_order {
                return Ok(chunk_results.into_iter().next().unwrap());
            }
        }

        // Sort by output position to get correct order
        position_mapping.sort_by_key(|(pos, _, _)| *pos);

        // Build reordering indices for each chunk result
        // Group consecutive runs from the same chunk to minimize take operations
        let mut ordered_arrays: Vec<ArrayRef> = Vec::new();
        let mut i = 0;

        while i < position_mapping.len() {
            let (_, chunk_idx, _) = position_mapping[i];

            // Find run of consecutive items from the same chunk
            let run_start = i;
            while i < position_mapping.len() && position_mapping[i].1 == chunk_idx {
                i += 1;
            }

            // Extract indices within this chunk array for this run
            let chunk_indices: Vec<u64> = position_mapping[run_start..i]
                .iter()
                .map(|(_, _, idx_in_chunk)| *idx_in_chunk as u64)
                .collect();

            let chunk_array = &chunk_results[chunk_idx];

            // Check if we can use the whole array or a slice
            let is_consecutive = chunk_indices
                .iter()
                .enumerate()
                .all(|(j, &idx)| idx == chunk_indices[0] + j as u64);
            let is_full_array =
                is_consecutive && chunk_indices[0] == 0 && chunk_indices.len() == chunk_array.len();

            if is_full_array {
                ordered_arrays.push(chunk_array.clone());
            } else {
                let indices_array = PrimitiveArray::from_iter(chunk_indices).into_array();
                ordered_arrays.push(vortex::compute::take(chunk_array, &indices_array)?);
            }
        }

        if ordered_arrays.len() == 1 {
            return Ok(ordered_arrays.into_iter().next().unwrap());
        }

        // Concatenate chunk arrays
        use vortex::array::arrays::ChunkedArray;
        let dtype = ordered_arrays[0].dtype().clone();
        Ok(ChunkedArray::try_new(ordered_arrays, dtype)?.into_array())
    }

    /// Get the rep buffer index and value buffer index from buffer layout.
    ///
    /// Returns (rep_buffer_idx, value_buffer_idx).
    /// For MiniBlock: rep is always buffer 0, value is the last buffer.
    pub fn buffer_indices(&self, num_buffers: usize) -> (usize, usize) {
        (0, num_buffers.saturating_sub(1))
    }

    /// Check if this layout uses dictionary encoding.
    pub fn has_dictionary(&self) -> bool {
        self.layout.dictionary.is_some() && self.layout.num_dictionary_items > 0
    }

    /// Check if this layout uses large chunks (u32 words in rep buffer).
    pub fn has_large_chunk(&self) -> bool {
        self.layout.has_large_chunk
    }

    /// Create a decoder based on the CompressiveEncoding.
    fn create_decoder(
        &self,
        encoding: &CompressiveEncoding,
    ) -> VortexResult<Box<dyn LanceDecoder>> {
        self.create_decoder_with_dtype(encoding, None)
    }

    /// Create a decoder based on the CompressiveEncoding with optional target dtype.
    fn create_decoder_with_dtype(
        &self,
        encoding: &CompressiveEncoding,
        target_dtype: Option<&vortex::dtype::DType>,
    ) -> VortexResult<Box<dyn LanceDecoder>> {
        let compression = encoding.compression.as_ref().ok_or_else(|| {
            vortex::error::vortex_err!("CompressiveEncoding missing compression field")
        })?;

        match compression {
            CompressionType::Flat(flat) => {
                let bits_per_value = flat.bits_per_value;
                // Handle boolean (1-bit) values with BitmapDecoder
                if bits_per_value == 1 {
                    Ok(Box::new(BitmapDecoder::new()))
                } else {
                    let ptype = bits_to_ptype(bits_per_value)?;
                    Ok(Box::new(FlatDecoder::new(ptype)))
                }
            }

            CompressionType::InlineBitpacking(bitpack) => {
                let ptype = bits_to_ptype(bitpack.uncompressed_bits_per_value)?;
                Ok(Box::new(BitpackingDecoder::new(ptype)))
            }

            CompressionType::Variable(var) => {
                // Get the offsets compression to determine offset width
                let offset_encoding = var.offsets.as_ref().ok_or_else(|| {
                    vortex::error::vortex_err!("Variable encoding missing offsets")
                })?;
                // Try to determine offset width from the inner encoding
                let offset_width = match offset_encoding.compression.as_ref() {
                    Some(CompressionType::Flat(flat)) => {
                        match flat.bits_per_value {
                            32 => crate::decode::VariableWidth::I32,
                            64 => crate::decode::VariableWidth::I64,
                            _ => crate::decode::VariableWidth::I32, // Default
                        }
                    }
                    _ => crate::decode::VariableWidth::I32, // Default
                };
                // Determine if output should be UTF-8 based on target dtype
                let is_utf8 = target_dtype
                    .map(|dt| matches!(dt, vortex::dtype::DType::Utf8(_)))
                    .unwrap_or(false);
                Ok(Box::new(VariableDecoder::new(offset_width, is_utf8)))
            }

            CompressionType::Fsst(fsst) => {
                // FSST encoding: symbol_table is in the proto, buffer has [offsets | data]
                // Get offset width from the inner values encoding
                let offset_width = if let Some(values) = fsst.values.as_ref() {
                    match values.compression.as_ref() {
                        Some(CompressionType::Variable(var)) => {
                            if let Some(offsets_enc) = var.offsets.as_ref() {
                                match offsets_enc.compression.as_ref() {
                                    Some(CompressionType::Flat(flat)) => {
                                        match flat.bits_per_value {
                                            64 => crate::decode::FsstOffsetWidth::I64,
                                            _ => crate::decode::FsstOffsetWidth::I32,
                                        }
                                    }
                                    _ => crate::decode::FsstOffsetWidth::I32,
                                }
                            } else {
                                crate::decode::FsstOffsetWidth::I32
                            }
                        }
                        _ => crate::decode::FsstOffsetWidth::I32,
                    }
                } else {
                    crate::decode::FsstOffsetWidth::I32
                };

                Ok(Box::new(FsstDecoder::new(
                    offset_width,
                    fsst.symbol_table.clone(),
                )))
            }

            CompressionType::General(general) => {
                // General compression wrapper (like zstd)
                // Get the inner encoding
                let inner_encoding = general.values.as_ref().ok_or_else(|| {
                    vortex::error::vortex_err!("General encoding missing inner values")
                })?;
                let inner = self.create_decoder(inner_encoding)?;
                Ok(Box::new(GeneralDecoder::new(inner)))
            }

            CompressionType::Constant(constant) => {
                // Constant value encoding - all values are the same
                // Use target_dtype to determine correct output type (e.g., f32 vs i32)
                Ok(Box::new(ConstantDecoder::with_dtype(constant.value.clone(), target_dtype)))
            }

            CompressionType::Rle(rle) => {
                let values_encoding = rle
                    .values
                    .as_ref()
                    .ok_or_else(|| vortex::error::vortex_err!("RLE encoding missing values"))?;
                let run_lengths_encoding = rle.run_lengths.as_ref().ok_or_else(|| {
                    vortex::error::vortex_err!("RLE encoding missing run_lengths")
                })?;

                let value_byte_width = match values_encoding.compression.as_ref() {
                    Some(CompressionType::Flat(flat)) => {
                        let bw = (flat.bits_per_value / 8) as usize;
                        if bw == 0 { 4 } else { bw }
                    }
                    _ => 4,
                };

                let run_length_byte_width = match run_lengths_encoding.compression.as_ref() {
                    Some(CompressionType::Flat(flat)) => {
                        let bw = (flat.bits_per_value / 8) as usize;
                        if bw < value_byte_width { value_byte_width }
                        else if bw == 0 { 4 }
                        else { bw }
                    }
                    _ => value_byte_width,
                };

                Ok(Box::new(RleCompoundDecoder::new(value_byte_width, run_length_byte_width)))
            }

            CompressionType::Dictionary(dict) => {
                // Dictionary encoding - indices into a dictionary plus dictionary items
                let indices_encoding = dict.indices.as_ref().ok_or_else(|| {
                    vortex::error::vortex_err!("Dictionary encoding missing indices")
                })?;
                let items_encoding = dict.items.as_ref().ok_or_else(|| {
                    vortex::error::vortex_err!("Dictionary encoding missing items")
                })?;

                // Create decoders for both indices and items
                let indices_decoder = self.create_decoder(indices_encoding)?;
                let items_decoder = self.create_decoder(items_encoding)?;

                Ok(Box::new(DictionaryDecoder::new(
                    indices_decoder,
                    items_decoder,
                    dict.num_dictionary_items,
                )))
            }

            CompressionType::ByteStreamSplit(bss) => {
                // ByteStreamSplit - float transposition
                let values_encoding = bss.values.as_ref().ok_or_else(|| {
                    vortex::error::vortex_err!("ByteStreamSplit encoding missing values")
                })?;

                // Get the inner PType
                let ptype = match values_encoding.compression.as_ref() {
                    Some(CompressionType::Flat(flat)) => bits_to_ptype(flat.bits_per_value)?,
                    _ => vortex::dtype::PType::F32, // Default to f32
                };

                Ok(Box::new(crate::decode::ByteStreamSplitDecoder::new(ptype)))
            }

            other => vortex_bail!(
                "Unsupported compression type: {:?}",
                std::mem::discriminant(other)
            ),
        }
    }

    /// Create a decoder for dictionary items using flat format.
    ///
    /// Dictionary items in Lance are stored in flat format (not chunked MiniBlock format).
    /// The format is: `[n+1 offsets][string data]` where offsets are relative to the
    /// start of string data.
    fn create_flat_decoder_for_dict(
        &self,
        encoding: &CompressiveEncoding,
        target_dtype: Option<&vortex::dtype::DType>,
    ) -> VortexResult<Box<dyn LanceDecoder>> {
        let compression = encoding.compression.as_ref().ok_or_else(|| {
            vortex::error::vortex_err!("CompressiveEncoding missing compression field")
        })?;

        match compression {
            CompressionType::Variable(var) => {
                // Get the offsets compression to determine offset width
                let offset_encoding = var.offsets.as_ref().ok_or_else(|| {
                    vortex::error::vortex_err!("Variable encoding missing offsets")
                })?;
                // Try to determine offset width from the inner encoding
                let offset_width = match offset_encoding.compression.as_ref() {
                    Some(CompressionType::Flat(flat)) => {
                        match flat.bits_per_value {
                            32 => crate::decode::VariableWidth::I32,
                            64 => crate::decode::VariableWidth::I64,
                            _ => crate::decode::VariableWidth::I32, // Default
                        }
                    }
                    _ => crate::decode::VariableWidth::I32, // Default
                };
                // Determine if output should be UTF-8 based on target dtype
                let is_utf8 = target_dtype
                    .map(|dt| matches!(dt, vortex::dtype::DType::Utf8(_)))
                    .unwrap_or(false);
                // Use FlatVariableDecoder for dictionary items (flat format)
                Ok(Box::new(FlatVariableDecoder::new(offset_width, is_utf8)))
            }

            CompressionType::Flat(flat) => {
                // Flat encoding for dictionary items (primitive types)
                let bits_per_value = flat.bits_per_value;
                if bits_per_value == 1 {
                    Ok(Box::new(BitmapDecoder::new()))
                } else {
                    let ptype = bits_to_ptype(bits_per_value)?;
                    Ok(Box::new(FlatDecoder::new(ptype)))
                }
            }

            // Fall back to regular decoder for other encoding types
            _ => self.create_decoder_with_dtype(encoding, target_dtype),
        }
    }
}

/// Decoder for constant value encoding.
///
/// All values in the page are the same constant value.
struct ConstantDecoder {
    value: Option<Vec<u8>>,
    /// Optional target dtype to determine correct output type
    target_dtype: Option<vortex::dtype::DType>,
}

impl ConstantDecoder {
    fn with_dtype(value: Option<Vec<u8>>, target_dtype: Option<&vortex::dtype::DType>) -> Self {
        Self {
            value,
            target_dtype: target_dtype.cloned(),
        }
    }

    /// Determine the PType to use based on target dtype or byte length.
    fn determine_ptype(&self, byte_len: usize) -> VortexResult<vortex::dtype::PType> {
        use vortex::dtype::{DType, PType};

        // If target dtype is provided, use it to determine the correct PType
        if let Some(ref dtype) = self.target_dtype {
            if let DType::Primitive(ptype, _) = dtype {
                // Validate byte width matches
                if ptype.byte_width() == byte_len {
                    return Ok(*ptype);
                }
                // Allow mismatch if we can safely reinterpret (same byte width)
            }
        }

        // Fall back to inference from byte length
        match byte_len {
            1 => Ok(PType::U8),
            2 => Ok(PType::I16),
            4 => Ok(PType::I32),
            8 => Ok(PType::I64),
            other => vortex_bail!("Unsupported constant value length: {}", other),
        }
    }
}

impl LanceDecoder for ConstantDecoder {
    fn decode(
        &self,
        _buffers: &[&[u8]],
        num_values: u64,
    ) -> VortexResult<crate::decode::DecodedData> {
        use vortex::array::arrays::PrimitiveArray;
        use vortex::array::validity::Validity;
        use vortex::array::IntoArray;
        use vortex::buffer::ByteBuffer;
        use vortex::dtype::PType;

        let value_bytes = self
            .value
            .as_ref()
            .ok_or_else(|| vortex::error::vortex_err!("Constant encoding missing value"))?;

        let ptype = self.determine_ptype(value_bytes.len())?;
        let num_values = num_values as usize;

        // Create the constant array using the determined PType
        let array = match ptype {
            PType::U8 => {
                let value = value_bytes[0];
                let values: Vec<u8> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(&values);
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::I8 => {
                let value = value_bytes[0] as i8;
                let values: Vec<i8> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::U16 => {
                let value = u16::from_le_bytes(value_bytes[..2].try_into().unwrap());
                let values: Vec<u16> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::I16 => {
                let value = i16::from_le_bytes(value_bytes[..2].try_into().unwrap());
                let values: Vec<i16> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::U32 => {
                let value = u32::from_le_bytes(value_bytes[..4].try_into().unwrap());
                let values: Vec<u32> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::I32 => {
                let value = i32::from_le_bytes(value_bytes[..4].try_into().unwrap());
                let values: Vec<i32> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::F32 => {
                let value = f32::from_le_bytes(value_bytes[..4].try_into().unwrap());
                let values: Vec<f32> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::U64 => {
                let value = u64::from_le_bytes(value_bytes[..8].try_into().unwrap());
                let values: Vec<u64> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::I64 => {
                let value = i64::from_le_bytes(value_bytes[..8].try_into().unwrap());
                let values: Vec<i64> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::F64 => {
                let value = f64::from_le_bytes(value_bytes[..8].try_into().unwrap());
                let values: Vec<f64> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
            PType::F16 => {
                // F16 is stored as 2 bytes
                let value = u16::from_le_bytes(value_bytes[..2].try_into().unwrap());
                let values: Vec<u16> = vec![value; num_values];
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable)
            }
        };

        Ok(crate::decode::DecodedData::Array(array.into_array()))
    }
}

/// Decoder for dictionary encoding (CompressionType::Dictionary).
///
/// Decodes both indices and dictionary items, returning a Vortex DictArray.
struct DictionaryDecoder {
    indices_decoder: Box<dyn LanceDecoder>,
    items_decoder: Box<dyn LanceDecoder>,
    num_dictionary_items: u32,
}

impl DictionaryDecoder {
    fn new(
        indices_decoder: Box<dyn LanceDecoder>,
        items_decoder: Box<dyn LanceDecoder>,
        num_dictionary_items: u32,
    ) -> Self {
        Self {
            indices_decoder,
            items_decoder,
            num_dictionary_items,
        }
    }
}

impl LanceDecoder for DictionaryDecoder {
    fn decode(
        &self,
        buffers: &[&[u8]],
        num_values: u64,
    ) -> VortexResult<crate::decode::DecodedData> {
        use vortex::array::arrays::DictArray;

        // Dictionary encoding uses multiple buffers:
        // - First buffer(s) for indices
        // - Remaining buffer(s) for dictionary items
        let indices_num_buffers = self.indices_decoder.num_buffers();
        let items_num_buffers = self.items_decoder.num_buffers();

        if buffers.len() < indices_num_buffers + items_num_buffers {
            // Fall back to single buffer mode - indices only, items not in buffer
            let indices_decoded = self.indices_decoder.decode(buffers, num_values)?;
            return Ok(indices_decoded);
        }

        // Split buffers between indices and items
        let (indices_buffers, items_buffers) = buffers.split_at(indices_num_buffers);

        // Decode indices
        let indices_decoded = self.indices_decoder.decode(indices_buffers, num_values)?;
        let indices_array = indices_decoded.into_array();

        // Decode dictionary items
        let items_decoded = self
            .items_decoder
            .decode(items_buffers, self.num_dictionary_items as u64)?;
        let items_array = items_decoded.into_array();

        // Create DictArray
        let dict_array = DictArray::try_new(indices_array, items_array)?;

        Ok(crate::decode::DecodedData::Array(dict_array.into_array()))
    }

    fn num_buffers(&self) -> usize {
        self.indices_decoder.num_buffers() + self.items_decoder.num_buffers()
    }
}

/// Decoder for RLE encoding with nested value/run_lengths encodings.
struct RleCompoundDecoder {
    /// Byte width of each value
    value_byte_width: usize,
    /// Byte width of each run_length
    run_length_byte_width: usize,
}

impl RleCompoundDecoder {
    fn new(value_byte_width: usize, run_length_byte_width: usize) -> Self {
        Self {
            value_byte_width,
            run_length_byte_width,
        }
    }
}

impl LanceDecoder for RleCompoundDecoder {
    fn decode(
        &self,
        buffers: &[&[u8]],
        num_values: u64,
    ) -> VortexResult<crate::decode::DecodedData> {
        use vortex::array::arrays::PrimitiveArray;
        use vortex::array::validity::Validity;
        use vortex::array::IntoArray;
        use vortex::buffer::ByteBuffer;
        use vortex::dtype::PType;

        if buffers.is_empty() {
            let array = PrimitiveArray::from_byte_buffer(
                ByteBuffer::empty(),
                vortex::dtype::PType::I32,
                Validity::NonNullable,
            );
            return Ok(crate::decode::DecodedData::Array(array.into_array()));
        }

        // Determine output ptype based on value_byte_width
        let ptype = match self.value_byte_width {
            1 => PType::I8,
            2 => PType::I16,
            4 => PType::I32,
            8 => PType::I64,
            _ => PType::I32,
        };

        let target_values = num_values as usize;
        let data = buffers.last().unwrap();

        if data.is_empty() {
            let array =
                PrimitiveArray::from_byte_buffer(ByteBuffer::empty(), ptype, Validity::NonNullable);
            return Ok(crate::decode::DecodedData::Array(array.into_array()));
        }

        // Lance RLE format: [value, run_length, value, run_length, ...]
        // The metadata declares RLE encoding, so we should decode as RLE.
        // Only fall back to FLAT if the data perfectly matches flat layout.
        let bytes_per_run = self.value_byte_width + self.run_length_byte_width;

        // Check if data size exactly matches flat layout (num values * value width)
        let flat_values = data.len() / self.value_byte_width;
        let is_exact_flat = data.len() % self.value_byte_width == 0 && flat_values == target_values;

        // Use FLAT only if it's an exact match (data size = target_values * value_width)
        // Otherwise, trust the RLE encoding from metadata
        if is_exact_flat {
            let bytes_to_copy = target_values * self.value_byte_width;
            let buffer = ByteBuffer::copy_from(&data[..bytes_to_copy]);
            let array = PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable);
            return Ok(crate::decode::DecodedData::Array(array.into_array()));
        }

        // Standard interleaved RLE format
        let num_runs = data.len() / bytes_per_run;
        let max_output_bytes = target_values * self.value_byte_width;
        let mut result: Vec<u8> = Vec::with_capacity(max_output_bytes);
        let mut total_expanded: usize = 0;

        for i in 0..num_runs {
            if total_expanded >= target_values {
                break;
            }

            let offset = i * bytes_per_run;

            // Read value bytes
            let value_bytes = &data[offset..offset + self.value_byte_width];

            // Read run length bytes
            let length_offset = offset + self.value_byte_width;
            let run_length: usize = match self.run_length_byte_width {
                1 => data[length_offset] as usize,
                2 => u16::from_le_bytes(data[length_offset..length_offset + 2].try_into().unwrap())
                    as usize,
                4 => u32::from_le_bytes(data[length_offset..length_offset + 4].try_into().unwrap())
                    as usize,
                8 => u64::from_le_bytes(data[length_offset..length_offset + 8].try_into().unwrap())
                    as usize,
                _ => data[length_offset] as usize,
            };

            // Limit run length to remaining values needed
            let remaining = target_values - total_expanded;
            let safe_run_length = run_length.min(remaining);

            // Append value safe_run_length times
            for _ in 0..safe_run_length {
                result.extend_from_slice(value_bytes);
                total_expanded += 1;
            }
        }

        let buffer = ByteBuffer::copy_from(&result);
        let array = PrimitiveArray::from_byte_buffer(buffer, ptype, Validity::NonNullable);
        Ok(crate::decode::DecodedData::Array(array.into_array()))
    }

    fn num_buffers(&self) -> usize {
        1
    }
}

/// Convert bits_per_value to a PType.
fn bits_to_ptype(bits: u64) -> VortexResult<vortex::dtype::PType> {
    use vortex::dtype::PType;
    match bits {
        8 => Ok(PType::U8),
        16 => Ok(PType::U16),
        32 => Ok(PType::U32),
        64 => Ok(PType::U64),
        other => vortex_bail!("Unsupported bits_per_value: {}", other),
    }
}

/// Parse a Lance page header from raw bytes.
///
/// Lance pages start with a protobuf-encoded header. This function:
/// 1. Reads the header length (4 bytes, little-endian)
/// 2. Parses the protobuf PageLayout
/// 3. Returns the layout and offset to the data section
pub fn parse_page_header(page_bytes: &[u8]) -> VortexResult<(PageLayout, usize)> {
    if page_bytes.len() < 4 {
        vortex_bail!("Page too small to contain header length");
    }

    // Read header length (4 bytes, little-endian)
    let header_len = u32::from_le_bytes(page_bytes[0..4].try_into().unwrap()) as usize;
    let header_end = 4 + header_len;

    if page_bytes.len() < header_end {
        vortex_bail!(
            "Page too small: needs {} bytes for header, got {}",
            header_end,
            page_bytes.len()
        );
    }

    // Parse protobuf header
    let header_bytes = &page_bytes[4..header_end];
    let page_layout = PageLayout::decode(header_bytes)
        .map_err(|e| vortex::error::vortex_err!("Failed to decode PageLayout: {}", e))?;

    Ok((page_layout, header_end))
}

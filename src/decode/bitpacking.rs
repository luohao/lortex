//! Bitpacking decoder for Lance's InlineBitpacking encoding.
//!
//! Lance's InlineBitpacking stores integers with variable bit widths per chunk.
//! Each chunk has a header containing the bit width (stored as the same type
//! as the data), followed by the bitpacked data.
//!
//! # Encoding Layout
//!
//! For u32 data:
//! ```text
//! [chunk0_bit_width: 4 bytes (u32)][chunk0_data: (1024 * bit_width / 32) * 4 bytes]
//! [chunk1_bit_width: 4 bytes (u32)][chunk1_data: ...]
//! ...
//! ```
//!
//! The header width matches the data type width:
//! - U8: 1-byte header
//! - U16: 2-byte header
//! - U32: 4-byte header
//! - U64: 8-byte header
//!
//! # Important Constraints
//!
//! - Block size is ALWAYS 1024 values (hardcoded in vortex-fastlanes)
//! - The last chunk may have fewer than 1024 values (but data is still padded to 1024)
//!
//! # Decoding Strategy
//!
//! This decoder unpacks bitpacked data directly into a flat PrimitiveArray,
//! avoiding the overhead of ChunkedArray with many small chunks.

use vortex::array::arrays::ChunkedArray;
use vortex::array::validity::Validity;
use vortex::array::{ArrayRef, IntoArray};
use vortex::buffer::ByteBuffer;
use vortex::dtype::{DType, Nullability, PType};
use vortex::encodings::fastlanes::BitPackedArray;
use vortex::error::{vortex_bail, VortexResult};

use crate::decode::{DecodedData, LanceDecoder};

/// The block size for bitpacking (hardcoded in vortex-fastlanes).
pub const BITPACK_BLOCK_SIZE: usize = 1024;

/// Threshold for using direct value extraction vs full decode.
/// For fewer indices than this, we extract values directly from compressed data.
const DIRECT_TAKE_THRESHOLD: usize = 64;

/// Metadata about a single chunk within bitpacked data.
#[derive(Debug, Clone, Copy)]
struct ChunkMeta {
    /// Byte offset of the packed data (after header)
    data_offset: usize,
    /// Size of packed data in bytes
    packed_bytes: usize,
    /// Bit width for this chunk
    bit_width: u8,
    /// Number of logical values in this chunk
    num_values: usize,
}

/// Decoder for Lance's InlineBitpacking encoding.
///
/// This decoder produces a `ChunkedArray` containing `BitPackedArray` chunks,
/// enabling zero-copy access to the compressed data.
///
/// # Example
///
/// ```ignore
/// let decoder = BitpackingDecoder::new(PType::U32);
/// let decoded = decoder.decode(&encoded_bytes, 2048)?;
/// // Returns ChunkedArray with 2 BitPackedArray children
/// ```
pub struct BitpackingDecoder {
    /// The primitive type of the values.
    ptype: PType,
}

impl BitpackingDecoder {
    /// Create a new bitpacking decoder for the given primitive type.
    ///
    /// # Arguments
    ///
    /// * `ptype` - The primitive type (must be unsigned integer: U8, U16, U32, U64)
    pub fn new(ptype: PType) -> Self {
        Self { ptype }
    }

    /// Get the maximum bit width for this type.
    #[inline]
    pub fn max_bit_width(&self) -> u8 {
        (self.ptype.byte_width() * 8) as u8
    }

    /// Get the number of bytes for the bit_width header.
    /// Lance stores the header as the same type as the data.
    #[inline]
    pub fn header_byte_width(&self) -> usize {
        self.ptype.byte_width()
    }

    /// Read the bit_width from the header based on the data type.
    fn read_bit_width(&self, data: &[u8], offset: usize) -> Option<u8> {
        let width = self.header_byte_width();
        if offset + width > data.len() {
            return None;
        }

        let bw = match width {
            1 => data[offset] as u64,
            2 => u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap()) as u64,
            4 => u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as u64,
            8 => u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap()),
            _ => return None,
        };

        Some(bw as u8)
    }

    /// Calculate the packed data size in bytes for a chunk.
    /// Lance stores packed data as T-sized elements, so the size is:
    /// (1024 * bit_width / bits_per_element) * bytes_per_element
    fn packed_bytes(&self, bit_width: u8) -> usize {
        let bits_per_element = self.max_bit_width() as usize;
        let packed_elements =
            (BITPACK_BLOCK_SIZE * bit_width as usize + bits_per_element - 1) / bits_per_element;
        packed_elements * self.ptype.byte_width()
    }

    /// Parse chunk metadata without creating arrays.
    /// Returns metadata for each chunk including byte offsets and bit widths.
    fn parse_chunk_metadata(&self, data: &[u8], num_values: usize) -> VortexResult<Vec<ChunkMeta>> {
        if num_values == 0 {
            return Ok(vec![]);
        }

        let num_full_chunks = num_values / BITPACK_BLOCK_SIZE;
        let remainder = num_values % BITPACK_BLOCK_SIZE;
        let num_chunks = num_full_chunks + if remainder > 0 { 1 } else { 0 };
        let header_width = self.header_byte_width();

        let mut chunks = Vec::with_capacity(num_chunks);
        let mut offset = 0;

        for chunk_idx in 0..num_chunks {
            let logical_chunk_size = if chunk_idx < num_full_chunks {
                BITPACK_BLOCK_SIZE
            } else {
                remainder
            };

            // Skip inter-chunk header if present
            if chunk_idx > 0 && offset + 12 <= data.len() {
                let word1 = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
                let word2 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());

                if word1 == 0xfefefefe {
                    let word3 =
                        u32::from_le_bytes(data[offset + 8..offset + 12].try_into().unwrap());
                    if word3 == 0xfefefefe {
                        offset += 12;
                    } else {
                        offset += 4;
                    }
                } else if word2 == 0xfefefefe {
                    offset += 8;
                }
            }

            let bit_width = self.read_bit_width(data, offset).ok_or_else(|| {
                vortex::error::vortex_err!(
                    "Bitpacking decoder: unexpected end of data at chunk {}",
                    chunk_idx
                )
            })?;
            offset += header_width;

            let packed_bytes = self.packed_bytes(bit_width);

            chunks.push(ChunkMeta {
                data_offset: offset,
                packed_bytes,
                bit_width,
                num_values: logical_chunk_size,
            });

            offset += packed_bytes;
        }

        Ok(chunks)
    }

    /// Take specific indices from bitpacked data (internal implementation).
    ///
    /// For small numbers of indices, this only decodes the chunks containing
    /// the requested values, avoiding full page decode.
    fn take_indices_direct(
        &self,
        buffer: &ByteBuffer,
        num_values: u64,
        indices: &[u64],
    ) -> VortexResult<ArrayRef> {
        use vortex::array::arrays::PrimitiveArray;
        use vortex_fastlanes::bitpack_decompress::unpack_single_primitive;

        let data = buffer.as_ref();
        let num_values = num_values as usize;

        if indices.is_empty() {
            // Return empty array
            let empty_buffer = ByteBuffer::empty();
            return Ok(PrimitiveArray::from_byte_buffer(
                empty_buffer,
                self.ptype,
                Validity::NonNullable,
            )
            .into_array());
        }

        // Parse chunk metadata
        let chunks = self.parse_chunk_metadata(data, num_values)?;

        // Find which chunks we need
        let mut needed_chunks: std::collections::BTreeSet<usize> =
            std::collections::BTreeSet::new();
        for &idx in indices {
            let chunk_idx = (idx as usize) / BITPACK_BLOCK_SIZE;
            if chunk_idx < chunks.len() {
                needed_chunks.insert(chunk_idx);
            }
        }

        // Decode only the needed chunks into BitPackedArray (zero-copy)
        let mut chunk_arrays: std::collections::BTreeMap<usize, BitPackedArray> =
            std::collections::BTreeMap::new();
        for &chunk_idx in &needed_chunks {
            let meta = &chunks[chunk_idx];
            let chunk_buffer =
                buffer.slice_unaligned(meta.data_offset..meta.data_offset + meta.packed_bytes);

            let array = BitPackedArray::try_new(
                chunk_buffer,
                self.ptype,
                Validity::NonNullable,
                None,
                meta.bit_width,
                meta.num_values,
                0,
            )?;

            chunk_arrays.insert(chunk_idx, array);
        }

        // Directly extract values in input order (avoid intermediate take)
        macro_rules! decode_values {
            ($packed:ty, $out:ty, $cast:expr) => {{
                let mut values: Vec<$out> = Vec::with_capacity(indices.len());
                for &idx in indices {
                    let idx = idx as usize;
                    if idx >= num_values {
                        values.push($cast(0 as $packed));
                        continue;
                    }
                    let chunk_idx = idx / BITPACK_BLOCK_SIZE;
                    let idx_in_chunk = idx % BITPACK_BLOCK_SIZE;
                    let chunk = chunk_arrays.get(&chunk_idx).ok_or_else(|| {
                        vortex::error::vortex_err!("Missing chunk {}", chunk_idx)
                    })?;
                    let bit_width = chunk.bit_width() as usize;
                    let index_in_encoded = idx_in_chunk + chunk.offset() as usize;
                    let packed = chunk.packed_slice::<$packed>();
                    let value =
                        unsafe { unpack_single_primitive::<$packed>(packed, bit_width, index_in_encoded) };
                    values.push($cast(value));
                }
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                Ok(PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable)
                    .into_array())
            }};
        }

        match self.ptype {
            PType::U8 => decode_values!(u8, u8, |v| v),
            PType::U16 => decode_values!(u16, u16, |v| v),
            PType::U32 => decode_values!(u32, u32, |v| v),
            PType::U64 => decode_values!(u64, u64, |v| v),
            PType::I8 => decode_values!(u8, i8, |v| v as i8),
            PType::I16 => decode_values!(u16, i16, |v| v as i16),
            PType::I32 => decode_values!(u32, i32, |v| v as i32),
            PType::I64 => decode_values!(u64, i64, |v| v as i64),
            _ => {
                // Fallback to previous approach for unsupported types
                let decoded = self.decode_buffers(&[buffer.clone()], num_values as u64)?;
                let array = decoded.into_array();
                let indices_array =
                    vortex::array::arrays::PrimitiveArray::from_iter(indices.iter().copied());
                vortex::compute::take(&array, &indices_array.into_array())
            }
        }
    }
}

impl LanceDecoder for BitpackingDecoder {
    fn decode(&self, buffers: &[&[u8]], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("Bitpacking decoder: expected 1 buffer, got 0");
        }
        let data = buffers[0];

        let num_values = num_values as usize;
        if num_values == 0 {
            // Return empty ChunkedArray
            let dtype = DType::Primitive(self.ptype, Nullability::NonNullable);
            let empty = ChunkedArray::try_new(vec![], dtype)?;
            return Ok(DecodedData::Array(empty.into_array()));
        }

        let num_full_chunks = num_values / BITPACK_BLOCK_SIZE;
        let remainder = num_values % BITPACK_BLOCK_SIZE;
        let num_chunks = num_full_chunks + if remainder > 0 { 1 } else { 0 };

        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(num_chunks);
        let mut offset = 0;

        for chunk_idx in 0..num_chunks {
            // Determine logical chunk size (actual values to return)
            let logical_chunk_size = if chunk_idx < num_full_chunks {
                BITPACK_BLOCK_SIZE
            } else {
                remainder
            };

            // Read bit_width header (same width as data type)
            let header_width = self.header_byte_width();

            // Skip inter-chunk header if present
            // Lance uses different inter-chunk header formats based on data type width:
            // - U32: [0xfefefefe][4 bytes metadata][0xfefefefe] = 12 bytes
            // - U64: [4 bytes metadata][0xfefefefe] = 8 bytes
            if chunk_idx > 0 && offset + 12 <= data.len() {
                let word1 = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
                let word2 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());

                if word1 == 0xfefefefe {
                    // U32 format: [sentinel][metadata][sentinel]
                    let word3 =
                        u32::from_le_bytes(data[offset + 8..offset + 12].try_into().unwrap());
                    if word3 == 0xfefefefe {
                        offset += 12;
                    } else {
                        offset += 4;
                    }
                } else if word2 == 0xfefefefe {
                    // U64 format: [metadata][sentinel]
                    offset += 8;
                }
            }

            let bit_width = self.read_bit_width(data, offset).ok_or_else(|| {
                vortex::error::vortex_err!(
                    "Bitpacking decoder: unexpected end of data at chunk {}",
                    chunk_idx
                )
            })?;
            offset += header_width;

            // Validate bit_width
            if bit_width > self.max_bit_width() {
                vortex_bail!(
                    "Bitpacking decoder: bit_width {} exceeds max {} for {:?}",
                    bit_width,
                    self.max_bit_width(),
                    self.ptype
                );
            }

            // Calculate packed data size (stored as T-sized elements)
            let packed_bytes = self.packed_bytes(bit_width);

            if offset + packed_bytes > data.len() {
                vortex_bail!(
                    "Bitpacking decoder: expected {} bytes for chunk {}, only {} available",
                    packed_bytes,
                    chunk_idx,
                    data.len() - offset
                );
            }

            // Create buffer for this chunk (copy the slice)
            let chunk_data = &data[offset..offset + packed_bytes];
            let buffer = ByteBuffer::copy_from(chunk_data);
            offset += packed_bytes;

            // Create BitPackedArray
            // Note: BitPackedArray expects the data in a specific format
            // We pass logical_chunk_size so it only reports the actual values (not padding)
            let array = BitPackedArray::try_new(
                buffer,
                self.ptype,
                Validity::NonNullable,
                None, // no patches
                bit_width,
                logical_chunk_size,
                0, // offset into the bitpacked data
            )?;

            arrays.push(array.into_array());
        }

        // Create ChunkedArray from all chunks
        let dtype = DType::Primitive(self.ptype, Nullability::NonNullable);
        let chunked = ChunkedArray::try_new(arrays, dtype)?;

        Ok(DecodedData::Array(chunked.into_array()))
    }

    /// Zero-copy decode using ByteBuffer slicing.
    ///
    /// Returns ChunkedArray of BitPackedArrays, one per 1024-value chunk.
    fn decode_buffers(&self, buffers: &[ByteBuffer], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("Bitpacking decoder: expected 1 buffer, got 0");
        }
        let buffer = &buffers[0];
        let data = buffer.as_ref();

        let num_values = num_values as usize;
        if num_values == 0 {
            let dtype = DType::Primitive(self.ptype, Nullability::NonNullable);
            let empty = ChunkedArray::try_new(vec![], dtype)?;
            return Ok(DecodedData::Array(empty.into_array()));
        }

        let num_full_chunks = num_values / BITPACK_BLOCK_SIZE;
        let remainder = num_values % BITPACK_BLOCK_SIZE;
        let num_chunks = num_full_chunks + if remainder > 0 { 1 } else { 0 };

        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(num_chunks);
        let mut offset = 0;
        let header_width = self.header_byte_width();

        for chunk_idx in 0..num_chunks {
            let logical_chunk_size = if chunk_idx < num_full_chunks {
                BITPACK_BLOCK_SIZE
            } else {
                remainder
            };

            // Skip inter-chunk header if present
            if chunk_idx > 0 && offset + 12 <= data.len() {
                let word1 = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
                let word2 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());

                if word1 == 0xfefefefe {
                    let word3 =
                        u32::from_le_bytes(data[offset + 8..offset + 12].try_into().unwrap());
                    if word3 == 0xfefefefe {
                        offset += 12;
                    } else {
                        offset += 4;
                    }
                } else if word2 == 0xfefefefe {
                    offset += 8;
                }
            }

            let bit_width = self.read_bit_width(data, offset).ok_or_else(|| {
                vortex::error::vortex_err!(
                    "Bitpacking decoder: unexpected end of data at chunk {}",
                    chunk_idx
                )
            })?;
            offset += header_width;

            if bit_width > self.max_bit_width() {
                vortex_bail!(
                    "Bitpacking decoder: bit_width {} exceeds max {} for {:?}",
                    bit_width,
                    self.max_bit_width(),
                    self.ptype
                );
            }

            let packed_bytes = self.packed_bytes(bit_width);

            if offset + packed_bytes > data.len() {
                vortex_bail!(
                    "Bitpacking decoder: expected {} bytes for chunk {}, only {} available",
                    packed_bytes,
                    chunk_idx,
                    data.len() - offset
                );
            }

            // Zero-copy: slice the buffer without copying
            let chunk_buffer = buffer.slice_unaligned(offset..offset + packed_bytes);
            offset += packed_bytes;

            let array = BitPackedArray::try_new(
                chunk_buffer,
                self.ptype,
                Validity::NonNullable,
                None,
                bit_width,
                logical_chunk_size,
                0,
            )?;

            arrays.push(array.into_array());
        }

        // Return single BitPackedArray if only one chunk, otherwise ChunkedArray
        if arrays.len() == 1 {
            return Ok(DecodedData::Array(arrays.into_iter().next().unwrap()));
        }

        let dtype = DType::Primitive(self.ptype, Nullability::NonNullable);
        let chunked = ChunkedArray::try_new(arrays, dtype)?;

        Ok(DecodedData::Array(chunked.into_array()))
    }

    /// Optimized take for sparse random access.
    ///
    /// Only decodes the chunks containing the requested indices,
    /// avoiding full page decode for random access patterns.
    fn take_indices(
        &self,
        buffers: &[ByteBuffer],
        num_values: u64,
        indices: &[u64],
    ) -> VortexResult<ArrayRef> {
        if buffers.is_empty() {
            vortex_bail!("Bitpacking decoder: expected 1 buffer, got 0");
        }

        // For larger takes, fall back to default (full decode + take)
        if indices.len() > DIRECT_TAKE_THRESHOLD {
            let decoded = self.decode_buffers(buffers, num_values)?;
            let array = decoded.into_array();
            let indices_array =
                vortex::array::arrays::PrimitiveArray::from_iter(indices.iter().copied());
            return vortex::compute::take(&array, &indices_array.into_array());
        }

        // Use optimized direct extraction for small takes
        self.take_indices_direct(&buffers[0], num_values, indices)
    }

    /// Decode a single chunk from bitpacked data.
    ///
    /// For chunks after the first (chunk_index > 0), this handles inter-chunk
    /// markers that may appear at the start of the buffer.
    fn decode_single_chunk(
        &self,
        buffer: &ByteBuffer,
        num_values: u64,
        chunk_index: usize,
    ) -> VortexResult<DecodedData> {
        let data = buffer.as_ref();
        let num_values = num_values as usize;

        if num_values == 0 {
            let dtype = DType::Primitive(self.ptype, Nullability::NonNullable);
            let empty = ChunkedArray::try_new(vec![], dtype)?;
            return Ok(DecodedData::Array(empty.into_array()));
        }

        let mut offset = 0;
        let header_width = self.header_byte_width();

        // For non-first chunks, skip any inter-chunk markers at the start
        if chunk_index > 0 && data.len() >= 12 {
            let word1 = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
            let word2 = u32::from_le_bytes(data[offset + 4..offset + 8].try_into().unwrap());

            if word1 == 0xfefefefe {
                // U32 format: [sentinel][metadata][sentinel]
                let word3 = u32::from_le_bytes(data[offset + 8..offset + 12].try_into().unwrap());
                if word3 == 0xfefefefe {
                    offset += 12;
                } else {
                    offset += 4;
                }
            } else if word2 == 0xfefefefe {
                // U64 format: [metadata][sentinel]
                offset += 8;
            }
        }

        // Read bit_width header
        let bit_width = self.read_bit_width(data, offset).ok_or_else(|| {
            vortex::error::vortex_err!(
                "Bitpacking decoder: unexpected end of data in single chunk decode"
            )
        })?;
        offset += header_width;

        if bit_width > self.max_bit_width() {
            vortex_bail!(
                "Bitpacking decoder: bit_width {} exceeds max {} for {:?}",
                bit_width,
                self.max_bit_width(),
                self.ptype
            );
        }

        let packed_bytes = self.packed_bytes(bit_width);

        if offset + packed_bytes > data.len() {
            vortex_bail!(
                "Bitpacking decoder: expected {} bytes for single chunk, only {} available",
                packed_bytes,
                data.len() - offset
            );
        }

        // Zero-copy slice for the packed data
        let chunk_buffer = buffer.slice_unaligned(offset..offset + packed_bytes);

        let array = BitPackedArray::try_new(
            chunk_buffer,
            self.ptype,
            Validity::NonNullable,
            None,
            bit_width,
            num_values,
            0,
        )?;

        Ok(DecodedData::Array(array.into_array()))
    }

    /// Take indices from a single chunk of bitpacked data.
    fn take_from_single_chunk(
        &self,
        buffer: &ByteBuffer,
        num_values: u64,
        chunk_index: usize,
        indices: &[u64],
    ) -> VortexResult<ArrayRef> {
        use vortex::array::arrays::PrimitiveArray;
        use vortex_fastlanes::bitpack_decompress::unpack_single_primitive;

        if indices.is_empty() {
            let empty_buffer = ByteBuffer::empty();
            return Ok(PrimitiveArray::from_byte_buffer(
                empty_buffer,
                self.ptype,
                Validity::NonNullable,
            )
            .into_array());
        }

        // If the chunk spans multiple bitpack blocks, fall back to the generic
        // direct take which handles multi-block buffers correctly.
        if num_values as usize > BITPACK_BLOCK_SIZE {
            return self.take_indices_direct(buffer, num_values, indices);
        }

        // Fast path: directly unpack only requested indices from this chunk buffer.
        // The buffer is expected to be a single chunk: [bit_width_header][packed_bytes].
        let data = buffer.as_ref();
        let header_width = self.header_byte_width();

        if data.len() < header_width {
            vortex_bail!("Bitpacking decoder: chunk buffer too small for header");
        }

        let bit_width = self.read_bit_width(data, 0).ok_or_else(|| {
            vortex::error::vortex_err!("Bitpacking decoder: unexpected end of data in chunk")
        })?;

        if bit_width > self.max_bit_width() {
            vortex_bail!(
                "Bitpacking decoder: bit_width {} exceeds max {} for {:?}",
                bit_width,
                self.max_bit_width(),
                self.ptype
            );
        }

        let packed_bytes = self.packed_bytes(bit_width);
        if header_width + packed_bytes > data.len() {
            vortex_bail!(
                "Bitpacking decoder: expected {} packed bytes, only {} available",
                packed_bytes,
                data.len().saturating_sub(header_width)
            );
        }

        let packed_buffer = buffer.slice_unaligned(header_width..header_width + packed_bytes);
        let chunk_array = BitPackedArray::try_new(
            packed_buffer,
            self.ptype,
            Validity::NonNullable,
            None,
            bit_width,
            num_values as usize,
            0,
        )?;

        macro_rules! decode_values {
            ($packed:ty, $out:ty, $cast:expr) => {{
                let mut values: Vec<$out> = Vec::with_capacity(indices.len());
                for &idx in indices {
                    let idx = idx as usize;
                    if idx >= num_values as usize {
                        values.push($cast(0 as $packed));
                        continue;
                    }
                    let index_in_encoded = idx + chunk_array.offset() as usize;
                    let packed = chunk_array.packed_slice::<$packed>();
                    let value =
                        unsafe { unpack_single_primitive::<$packed>(packed, bit_width as usize, index_in_encoded) };
                    values.push($cast(value));
                }
                let buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&values));
                Ok(PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable)
                    .into_array())
            }};
        }

        match self.ptype {
            PType::U8 => decode_values!(u8, u8, |v| v),
            PType::U16 => decode_values!(u16, u16, |v| v),
            PType::U32 => decode_values!(u32, u32, |v| v),
            PType::U64 => decode_values!(u64, u64, |v| v),
            PType::I8 => decode_values!(u8, i8, |v| v as i8),
            PType::I16 => decode_values!(u16, i16, |v| v as i16),
            PType::I32 => decode_values!(u32, i32, |v| v as i32),
            PType::I64 => decode_values!(u64, i64, |v| v as i64),
            _ => {
                // Fallback: decode full chunk then take
                let decoded = self.decode_single_chunk(buffer, num_values, chunk_index)?;
                let array = decoded.into_array();
                let indices_array = PrimitiveArray::from_iter(indices.iter().copied());
                vortex::compute::take(&array, &indices_array.into_array())
            }
        }
    }
}

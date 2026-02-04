//! ByteStreamSplit decoder for float transposition.
//!
//! ByteStreamSplit is a Parquet/Lance encoding that improves compression ratios
//! for floating-point data by transposing the byte streams. Instead of storing
//! values contiguously, it groups all first bytes together, then all second bytes,
//! etc. This clusters similar bytes (like exponent bytes) for better compression.
//!
//! # Encoding Layout
//!
//! For N float32 values (4 bytes each):
//! ```text
//! Original: [v0_b0, v0_b1, v0_b2, v0_b3, v1_b0, v1_b1, v1_b2, v1_b3, ...]
//! Encoded:  [v0_b0, v1_b0, v2_b0, ..., v0_b1, v1_b1, v2_b1, ..., v0_b2, ...]
//! ```
//!
//! # Mini-Block Structure
//!
//! Lance organizes data into mini-blocks of 1024 values. For ByteStreamSplit,
//! each mini-block is transposed independently:
//! ```text
//! [chunk0: transposed 1024 values]
//! [0xfefefefe][4 bytes metadata][0xfefefefe]  <- inter-chunk header
//! [chunk1: transposed 1024 values]
//! ...
//! ```
//!
//! # Performance Note
//!
//! ByteStreamSplit decoding is CPU-intensive due to the byte transposition.
//! Consider using `spawn_blocking` when decoding large buffers.

use vortex::array::arrays::PrimitiveArray;
use vortex::array::validity::Validity;
use vortex::array::IntoArray;
use vortex::buffer::ByteBuffer;
use vortex::dtype::PType;
use vortex::error::{vortex_bail, VortexResult};

use crate::decode::{DecodedData, LanceDecoder};

/// The mini-block size for Lance (1024 values per chunk).
const MINIBLOCK_SIZE: usize = 1024;

/// Decoder for Lance's ByteStreamSplit encoding.
///
/// This decoder reverses the byte transposition applied during encoding,
/// reconstructing the original float values. It handles multi-chunk data
/// with inter-chunk headers.
///
/// # Supported Types
///
/// - `PType::F32` (4 bytes per value)
/// - `PType::F64` (8 bytes per value)
///
/// # Example
///
/// ```ignore
/// let decoder = ByteStreamSplitDecoder::new(PType::F32);
/// let encoded = encode_bytestreamsplit(&[1.0f32, 2.5, 3.14]);
/// let decoded = decoder.decode(&encoded, 3)?;
/// ```
pub struct ByteStreamSplitDecoder {
    /// The primitive type of the float values.
    ptype: PType,
}

impl ByteStreamSplitDecoder {
    /// Create a new ByteStreamSplit decoder for the given float type.
    ///
    /// # Arguments
    ///
    /// * `ptype` - The primitive type (must be `F32` or `F64`)
    ///
    /// # Panics
    ///
    /// Panics if `ptype` is not a float type.
    pub fn new(ptype: PType) -> Self {
        assert!(
            ptype == PType::F32 || ptype == PType::F64,
            "ByteStreamSplitDecoder only supports float types, got {:?}",
            ptype
        );
        Self { ptype }
    }

    /// Get the number of bytes per element for this decoder's type.
    #[inline]
    pub fn byte_width(&self) -> usize {
        self.ptype.byte_width()
    }

    /// Decode a single chunk of ByteStreamSplit data.
    ///
    /// # Arguments
    /// * `chunk_data` - The transposed chunk data
    /// * `chunk_values` - Number of values to output (may be < MINIBLOCK_SIZE for last chunk)
    /// * `padded_size` - The size used for transposition (MINIBLOCK_SIZE, even for partial chunks)
    /// * `output` - Output buffer for decoded values
    ///
    /// # Performance
    ///
    /// This function is heavily optimized since it's called for every float chunk:
    /// - Bounds checks are hoisted out of inner loops
    /// - Type-specific implementations avoid dynamic dispatch
    /// - Cache-friendly access patterns where possible
    #[inline]
    fn decode_chunk(
        &self,
        chunk_data: &[u8],
        chunk_values: usize,
        padded_size: usize,
        output: &mut [u8],
    ) {
        let byte_width = self.byte_width();
        let expected_input = byte_width * padded_size;
        let expected_output = chunk_values * byte_width;

        // Early validation to enable unchecked indexing in hot loop
        if chunk_data.len() < expected_input || output.len() < expected_output {
            // Fallback to safe version
            self.decode_chunk_safe(chunk_data, chunk_values, padded_size, output);
            return;
        }

        // Use type-specific optimized paths
        match byte_width {
            4 => self.decode_chunk_f32(chunk_data, chunk_values, padded_size, output),
            8 => self.decode_chunk_f64(chunk_data, chunk_values, padded_size, output),
            _ => {
                self.decode_chunk_generic(chunk_data, chunk_values, padded_size, output, byte_width)
            }
        }
    }

    /// Optimized F32 decoding (4-byte values).
    #[inline]
    fn decode_chunk_f32(
        &self,
        chunk_data: &[u8],
        chunk_values: usize,
        padded_size: usize,
        output: &mut [u8],
    ) {
        // Process 4 values at a time when possible for better instruction-level parallelism
        let chunks_of_4 = chunk_values / 4;
        let remainder = chunk_values % 4;

        let stream0 = &chunk_data[0..padded_size];
        let stream1 = &chunk_data[padded_size..2 * padded_size];
        let stream2 = &chunk_data[2 * padded_size..3 * padded_size];
        let stream3 = &chunk_data[3 * padded_size..4 * padded_size];

        // Process 4 values at a time
        for i in 0..chunks_of_4 {
            let base_in = i * 4;
            let base_out = i * 16;

            // Unroll 4 values
            output[base_out] = stream0[base_in];
            output[base_out + 1] = stream1[base_in];
            output[base_out + 2] = stream2[base_in];
            output[base_out + 3] = stream3[base_in];

            output[base_out + 4] = stream0[base_in + 1];
            output[base_out + 5] = stream1[base_in + 1];
            output[base_out + 6] = stream2[base_in + 1];
            output[base_out + 7] = stream3[base_in + 1];

            output[base_out + 8] = stream0[base_in + 2];
            output[base_out + 9] = stream1[base_in + 2];
            output[base_out + 10] = stream2[base_in + 2];
            output[base_out + 11] = stream3[base_in + 2];

            output[base_out + 12] = stream0[base_in + 3];
            output[base_out + 13] = stream1[base_in + 3];
            output[base_out + 14] = stream2[base_in + 3];
            output[base_out + 15] = stream3[base_in + 3];
        }

        // Handle remainder
        let base_in = chunks_of_4 * 4;
        let base_out = chunks_of_4 * 16;
        for i in 0..remainder {
            output[base_out + i * 4] = stream0[base_in + i];
            output[base_out + i * 4 + 1] = stream1[base_in + i];
            output[base_out + i * 4 + 2] = stream2[base_in + i];
            output[base_out + i * 4 + 3] = stream3[base_in + i];
        }
    }

    /// Optimized F64 decoding (8-byte values).
    #[inline]
    fn decode_chunk_f64(
        &self,
        chunk_data: &[u8],
        chunk_values: usize,
        padded_size: usize,
        output: &mut [u8],
    ) {
        // Process 2 values at a time
        let chunks_of_2 = chunk_values / 2;
        let remainder = chunk_values % 2;

        // Pre-compute stream offsets
        let streams: [&[u8]; 8] = [
            &chunk_data[0..padded_size],
            &chunk_data[padded_size..2 * padded_size],
            &chunk_data[2 * padded_size..3 * padded_size],
            &chunk_data[3 * padded_size..4 * padded_size],
            &chunk_data[4 * padded_size..5 * padded_size],
            &chunk_data[5 * padded_size..6 * padded_size],
            &chunk_data[6 * padded_size..7 * padded_size],
            &chunk_data[7 * padded_size..8 * padded_size],
        ];

        // Process 2 values at a time
        for i in 0..chunks_of_2 {
            let base_in = i * 2;
            let base_out = i * 16;

            // First value
            output[base_out] = streams[0][base_in];
            output[base_out + 1] = streams[1][base_in];
            output[base_out + 2] = streams[2][base_in];
            output[base_out + 3] = streams[3][base_in];
            output[base_out + 4] = streams[4][base_in];
            output[base_out + 5] = streams[5][base_in];
            output[base_out + 6] = streams[6][base_in];
            output[base_out + 7] = streams[7][base_in];

            // Second value
            output[base_out + 8] = streams[0][base_in + 1];
            output[base_out + 9] = streams[1][base_in + 1];
            output[base_out + 10] = streams[2][base_in + 1];
            output[base_out + 11] = streams[3][base_in + 1];
            output[base_out + 12] = streams[4][base_in + 1];
            output[base_out + 13] = streams[5][base_in + 1];
            output[base_out + 14] = streams[6][base_in + 1];
            output[base_out + 15] = streams[7][base_in + 1];
        }

        // Handle remainder
        if remainder > 0 {
            let base_in = chunks_of_2 * 2;
            let base_out = chunks_of_2 * 16;
            for b in 0..8 {
                output[base_out + b] = streams[b][base_in];
            }
        }
    }

    /// Generic decode for other byte widths.
    #[inline]
    fn decode_chunk_generic(
        &self,
        chunk_data: &[u8],
        chunk_values: usize,
        padded_size: usize,
        output: &mut [u8],
        byte_width: usize,
    ) {
        for value_idx in 0..chunk_values {
            let output_base = value_idx * byte_width;
            for byte_idx in 0..byte_width {
                let input_offset = byte_idx * padded_size + value_idx;
                output[output_base + byte_idx] = chunk_data[input_offset];
            }
        }
    }

    /// Safe fallback when bounds checks cannot be hoisted.
    fn decode_chunk_safe(
        &self,
        chunk_data: &[u8],
        chunk_values: usize,
        padded_size: usize,
        output: &mut [u8],
    ) {
        let byte_width = self.byte_width();
        for byte_idx in 0..byte_width {
            let input_offset = byte_idx * padded_size;
            for value_idx in 0..chunk_values {
                let output_offset = value_idx * byte_width + byte_idx;
                if input_offset + value_idx < chunk_data.len() && output_offset < output.len() {
                    output[output_offset] = chunk_data[input_offset + value_idx];
                }
            }
        }
    }

    /// Extract a single value from transposed chunk data.
    ///
    /// For ByteStreamSplit, each value's bytes are scattered across byte streams:
    /// - Byte 0 of all values, then byte 1 of all values, etc.
    #[inline]
    fn extract_value(
        &self,
        chunk_data: &[u8],
        value_idx: usize,
        padded_size: usize,
        output: &mut [u8],
    ) {
        let byte_width = self.byte_width();
        for byte_idx in 0..byte_width {
            let input_offset = byte_idx * padded_size + value_idx;
            if input_offset < chunk_data.len() {
                output[byte_idx] = chunk_data[input_offset];
            }
        }
    }
}

impl LanceDecoder for ByteStreamSplitDecoder {
    fn decode_single_chunk(
        &self,
        buffer: &ByteBuffer,
        num_values: u64,
        _chunk_index: usize,
    ) -> VortexResult<DecodedData> {
        let data = buffer.as_ref();
        let byte_width = self.byte_width();
        let num_values = num_values as usize;

        if num_values == 0 {
            let buffer = ByteBuffer::from(Vec::new());
            let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);
            return Ok(DecodedData::Array(array.into_array()));
        }

        // Allocate output buffer
        let output_len = num_values * byte_width;
        let mut output = vec![0u8; output_len];

        // For single chunk decode, the buffer IS the chunk data
        // ByteStreamSplit uses MINIBLOCK_SIZE as the transposition padding size
        let padded_size = MINIBLOCK_SIZE;
        self.decode_chunk(data, num_values, padded_size, &mut output);

        let buffer = ByteBuffer::from(output);
        let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);

        Ok(DecodedData::Array(array.into_array()))
    }

    fn take_from_single_chunk(
        &self,
        buffer: &ByteBuffer,
        num_values: u64,
        _chunk_index: usize,
        indices: &[u64],
    ) -> VortexResult<vortex::array::ArrayRef> {
        let data = buffer.as_ref();
        let byte_width = self.byte_width();
        let num_values = num_values as usize;

        if indices.is_empty() {
            let buffer = ByteBuffer::from(Vec::new());
            let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);
            return Ok(array.into_array());
        }

        // For single chunk, indices are local to this chunk
        // ByteStreamSplit uses MINIBLOCK_SIZE as the transposition padding size
        let padded_size = MINIBLOCK_SIZE;

        // Threshold for switching from individual extraction to full chunk decode
        const CHUNK_DECODE_THRESHOLD: usize = 8;

        let mut output = vec![0u8; indices.len() * byte_width];

        if indices.len() <= CHUNK_DECODE_THRESHOLD {
            // Individual extraction for sparse access
            for (out_idx, &idx) in indices.iter().enumerate() {
                let idx = idx as usize;
                if idx >= num_values {
                    continue;
                }
                let out_slice = &mut output[out_idx * byte_width..(out_idx + 1) * byte_width];
                self.extract_value(data, idx, padded_size, out_slice);
            }
        } else {
            // Full chunk decode for dense access
            let decoded_size = num_values * byte_width;
            let mut decoded_chunk = vec![0u8; decoded_size];
            self.decode_chunk(data, num_values, padded_size, &mut decoded_chunk);

            // Extract needed values from decoded chunk
            for (out_idx, &idx) in indices.iter().enumerate() {
                let idx = idx as usize;
                if idx >= num_values {
                    continue;
                }
                let src_start = idx * byte_width;
                let src_end = src_start + byte_width;
                if src_end <= decoded_chunk.len() {
                    let out_slice = &mut output[out_idx * byte_width..(out_idx + 1) * byte_width];
                    out_slice.copy_from_slice(&decoded_chunk[src_start..src_end]);
                }
            }
        }

        let buffer = ByteBuffer::from(output);
        let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);
        Ok(array.into_array())
    }

    fn decode(&self, buffers: &[&[u8]], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("ByteStreamSplit decoder: expected 1 buffer, got 0");
        }
        let data = buffers[0];

        let byte_width = self.byte_width();
        let num_values = num_values as usize;

        if num_values == 0 {
            let buffer = ByteBuffer::from(Vec::new());
            let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);
            return Ok(DecodedData::Array(array.into_array()));
        }

        // Allocate output buffer
        let output_len = num_values * byte_width;
        let mut output = vec![0u8; output_len];

        // Calculate number of chunks
        let num_full_chunks = num_values / MINIBLOCK_SIZE;
        let remainder = num_values % MINIBLOCK_SIZE;
        let num_chunks = num_full_chunks + if remainder > 0 { 1 } else { 0 };

        let mut input_offset = 0usize;
        let mut output_offset = 0usize;

        for chunk_idx in 0..num_chunks {
            // Determine logical chunk size (actual values in this chunk)
            let logical_chunk_size = if chunk_idx < num_full_chunks {
                MINIBLOCK_SIZE
            } else {
                remainder
            };

            // Calculate chunk data size (transposed bytes for MINIBLOCK_SIZE values)
            // Even partial chunks have data padded to MINIBLOCK_SIZE for transposition
            let chunk_data_size = MINIBLOCK_SIZE * byte_width;

            if input_offset + chunk_data_size > data.len() {
                // For the last chunk, use whatever data is available
                let available = data.len().saturating_sub(input_offset);
                if available == 0 {
                    break;
                }

                let chunk_data = &data[input_offset..];
                let output_slice =
                    &mut output[output_offset..output_offset + logical_chunk_size * byte_width];
                self.decode_chunk(chunk_data, logical_chunk_size, MINIBLOCK_SIZE, output_slice);
            } else {
                let chunk_data = &data[input_offset..input_offset + chunk_data_size];
                let output_slice =
                    &mut output[output_offset..output_offset + logical_chunk_size * byte_width];
                self.decode_chunk(chunk_data, logical_chunk_size, MINIBLOCK_SIZE, output_slice);
                input_offset += chunk_data_size;
            }

            output_offset += logical_chunk_size * byte_width;
        }

        let buffer = ByteBuffer::from(output);
        let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);

        Ok(DecodedData::Array(array.into_array()))
    }

    /// Optimized take for sparse random access.
    ///
    /// For ByteStreamSplit, we use an adaptive approach:
    /// - For chunks with few values (<=8), extract individually
    /// - For chunks with many values, decode the entire chunk
    ///
    /// This balances cache efficiency with decode overhead.
    fn take_indices(
        &self,
        buffers: &[ByteBuffer],
        num_values: u64,
        indices: &[u64],
    ) -> VortexResult<vortex::array::ArrayRef> {
        if buffers.is_empty() {
            vortex_bail!("ByteStreamSplit decoder: expected 1 buffer, got 0");
        }

        let data = buffers[0].as_ref();
        let byte_width = self.byte_width();
        let num_values = num_values as usize;

        if indices.is_empty() {
            let buffer = ByteBuffer::from(Vec::new());
            let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);
            return Ok(array.into_array());
        }

        // Chunk data size (transposed bytes for MINIBLOCK_SIZE values)
        let chunk_data_size = MINIBLOCK_SIZE * byte_width;

        // Fast path for very sparse access (1-8 indices) - avoid BTreeMap allocation
        if indices.len() <= 8 {
            let mut output = vec![0u8; indices.len() * byte_width];

            for (out_idx, &idx) in indices.iter().enumerate() {
                let idx = idx as usize;
                if idx >= num_values {
                    continue;
                }
                let chunk_idx = idx / MINIBLOCK_SIZE;
                let pos_in_chunk = idx % MINIBLOCK_SIZE;
                let chunk_offset = chunk_idx * chunk_data_size;

                if chunk_offset >= data.len() {
                    continue;
                }

                let chunk_end = (chunk_offset + chunk_data_size).min(data.len());
                let chunk_data = &data[chunk_offset..chunk_end];
                let out_slice = &mut output[out_idx * byte_width..(out_idx + 1) * byte_width];
                self.extract_value(chunk_data, pos_in_chunk, MINIBLOCK_SIZE, out_slice);
            }

            let buffer = ByteBuffer::from(output);
            let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);
            return Ok(array.into_array());
        }

        // Threshold for switching from individual extraction to full chunk decode
        // Individual extraction causes 8 cache misses per value (F64) due to transposition.
        // Full chunk decode is sequential but processes all 1024 values.
        // Crossover is around 8 values per chunk.
        const CHUNK_DECODE_THRESHOLD: usize = 8;

        // Group indices by chunk
        let mut chunk_indices: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();

        for (out_idx, &idx) in indices.iter().enumerate() {
            let idx = idx as usize;
            if idx >= num_values {
                continue;
            }
            let chunk_idx = idx / MINIBLOCK_SIZE;
            let pos_in_chunk = idx % MINIBLOCK_SIZE;
            chunk_indices
                .entry(chunk_idx)
                .or_default()
                .push((out_idx, pos_in_chunk));
        }

        // Allocate output buffer for just the requested values
        let mut output = vec![0u8; indices.len() * byte_width];

        // Calculate number of full chunks
        let num_full_chunks = num_values / MINIBLOCK_SIZE;
        let remainder = num_values % MINIBLOCK_SIZE;

        for (chunk_idx, idx_list) in chunk_indices {
            let chunk_offset = chunk_idx * chunk_data_size;

            // Determine the number of values in this chunk
            let chunk_values = if chunk_idx < num_full_chunks {
                MINIBLOCK_SIZE
            } else {
                remainder
            };

            if chunk_offset >= data.len() {
                continue;
            }

            let chunk_end = (chunk_offset + chunk_data_size).min(data.len());
            let chunk_data = &data[chunk_offset..chunk_end];

            if idx_list.len() <= CHUNK_DECODE_THRESHOLD {
                // Individual extraction for sparse access
                for (out_idx, pos_in_chunk) in idx_list {
                    let out_slice = &mut output[out_idx * byte_width..(out_idx + 1) * byte_width];
                    self.extract_value(chunk_data, pos_in_chunk, MINIBLOCK_SIZE, out_slice);
                }
            } else {
                // Full chunk decode for dense access
                let decoded_size = chunk_values * byte_width;
                let mut decoded_chunk = vec![0u8; decoded_size];
                self.decode_chunk(chunk_data, chunk_values, MINIBLOCK_SIZE, &mut decoded_chunk);

                // Extract needed values from decoded chunk
                for (out_idx, pos_in_chunk) in idx_list {
                    let src_start = pos_in_chunk * byte_width;
                    let src_end = src_start + byte_width;
                    if src_end <= decoded_chunk.len() {
                        let out_slice =
                            &mut output[out_idx * byte_width..(out_idx + 1) * byte_width];
                        out_slice.copy_from_slice(&decoded_chunk[src_start..src_end]);
                    }
                }
            }
        }

        let buffer = ByteBuffer::from(output);
        let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);
        Ok(array.into_array())
    }
}

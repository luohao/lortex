//! Variable-width decoder for strings and binary data.
//!
//! The Variable encoding in Lance stores variable-length values using
//! an offsets array plus a contiguous data buffer.
//!
//! # Encoding Layout
//!
//! ```text
//! [offsets: (num_values + 1) * offset_width bytes]
//! [data: total_bytes bytes]
//! ```
//!
//! Where offsets are either i32 (4 bytes) or i64 (8 bytes) depending on
//! the total data size.

use vortex::array::arrays::{PrimitiveArray, VarBinArray};
use vortex::array::validity::Validity;
use vortex::array::IntoArray;
use vortex::buffer::ByteBuffer;
use vortex::dtype::{DType, Nullability, PType};
use vortex::error::{vortex_bail, VortexResult};

use crate::decode::{DecodedData, LanceDecoder};

/// Decoder for Lance's Variable encoding.
///
/// Variable encoding stores strings or binary data as:
/// - An offsets array (i32 or i64)
/// - A contiguous data buffer
///
/// This decoder produces a Vortex `VarBinArray`.
///
/// # Example
///
/// ```ignore
/// let decoder = VariableDecoder::new(VariableWidth::I32, true);
/// let decoded = decoder.decode(&encoded_bytes, 3)?;
/// // Returns VarBinArray with 3 strings
/// ```
pub struct VariableDecoder {
    /// Width of offset values (32 or 64 bits).
    offset_width: VariableWidth,
    /// Whether the data is UTF-8 strings (true) or binary (false).
    is_utf8: bool,
}

/// Width of offset values in Variable encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VariableWidth {
    /// 32-bit offsets (i32)
    I32,
    /// 64-bit offsets (i64)
    I64,
}

impl VariableWidth {
    /// Get the number of bytes per offset.
    #[inline]
    pub fn byte_width(self) -> usize {
        match self {
            VariableWidth::I32 => 4,
            VariableWidth::I64 => 8,
        }
    }
}

impl VariableDecoder {
    /// Create a new variable decoder.
    ///
    /// # Arguments
    ///
    /// * `offset_width` - The width of offset values (I32 or I64)
    /// * `is_utf8` - True for UTF-8 strings, false for binary data
    pub fn new(offset_width: VariableWidth, is_utf8: bool) -> Self {
        Self {
            offset_width,
            is_utf8,
        }
    }

    /// Create a decoder for UTF-8 strings with 32-bit offsets.
    pub fn utf8_32() -> Self {
        Self::new(VariableWidth::I32, true)
    }

    /// Create a decoder for UTF-8 strings with 64-bit offsets.
    pub fn utf8_64() -> Self {
        Self::new(VariableWidth::I64, true)
    }

    /// Create a decoder for binary data with 32-bit offsets.
    pub fn binary_32() -> Self {
        Self::new(VariableWidth::I32, false)
    }

    /// Create a decoder for binary data with 64-bit offsets.
    pub fn binary_64() -> Self {
        Self::new(VariableWidth::I64, false)
    }
}

impl LanceDecoder for VariableDecoder {
    fn decode(&self, buffers: &[&[u8]], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("Variable decoder: expected at least 1 buffer, got 0");
        }

        let total_num_values = num_values as usize;

        if total_num_values == 0 {
            // Return empty VarBinArray
            let offsets = PrimitiveArray::from_byte_buffer(
                ByteBuffer::copy_from(&0i32.to_le_bytes()),
                PType::I32,
                Validity::NonNullable,
            );
            let dtype = if self.is_utf8 {
                DType::Utf8(Nullability::NonNullable)
            } else {
                DType::Binary(Nullability::NonNullable)
            };
            let array = VarBinArray::try_new(
                offsets.into_array(),
                ByteBuffer::empty(),
                dtype,
                Validity::NonNullable,
            )?;
            return Ok(DecodedData::Array(array.into_array()));
        }

        // MiniBlock format: buffer contains multiple chunks, each with:
        // [offsets (chunk_values+1 * offset_width bytes)][string_data]
        // The first offset tells us where string data starts within each chunk.
        // Lance uses 1024 values per chunk.
        let data = buffers[0];
        let offset_width = self.offset_width.byte_width();

        // Pre-estimate total string data size for better allocation.
        let num_chunks = (total_num_values + 1023) / 1024;
        let offset_overhead = num_chunks * 1025 * offset_width;
        let estimated_string_size = data.len().saturating_sub(offset_overhead);

        // Pre-allocate output buffers
        let mut all_strings: Vec<u8> = Vec::with_capacity(estimated_string_size);
        let mut all_offsets: Vec<i32> = Vec::with_capacity(total_num_values + 1);
        all_offsets.push(0);

        let mut values_decoded = 0;
        let mut pos = 0;

        // Process chunks - Lance uses fixed 1024 values per chunk
        while values_decoded < total_num_values && pos < data.len() {
            // Read the first offset to get chunk metadata
            if pos + offset_width > data.len() {
                break;
            }

            let first_offset_value = match self.offset_width {
                VariableWidth::I32 => {
                    i32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize
                }
                VariableWidth::I64 => {
                    i64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize
                }
            };

            // Skip zero/invalid chunks
            if first_offset_value == 0 || first_offset_value > data.len() - pos {
                pos += offset_width;
                continue;
            }

            // Number of values in this chunk
            let chunk_num_offsets = first_offset_value / offset_width;
            let chunk_num_values = chunk_num_offsets.saturating_sub(1);
            if chunk_num_values == 0 {
                pos += offset_width;
                continue;
            }

            let values_from_chunk = chunk_num_values.min(total_num_values - values_decoded);
            let offsets_end = pos + first_offset_value;

            if offsets_end > data.len() {
                break;
            }

            // Parse offsets using bytemuck for efficiency
            let offsets_bytes = &data[pos..offsets_end];
            let (base_offset, string_data_len) = match self.offset_width {
                VariableWidth::I32 => {
                    let raw: &[i32] = bytemuck::cast_slice(offsets_bytes);
                    let base = raw[0] as usize;
                    let last = raw.get(values_from_chunk).copied().unwrap_or(raw[0]) as usize;
                    (base, last - base)
                }
                VariableWidth::I64 => {
                    let raw: &[i64] = bytemuck::cast_slice(offsets_bytes);
                    let base = raw[0] as usize;
                    let last = raw.get(values_from_chunk).copied().unwrap_or(raw[0]) as usize;
                    (base, last - base)
                }
            };

            let string_data_start = offsets_end;
            let string_data_end = string_data_start + string_data_len;

            if string_data_end > data.len() {
                break;
            }

            let string_data = &data[string_data_start..string_data_end];

            // Extract strings efficiently using offset slices
            match self.offset_width {
                VariableWidth::I32 => {
                    let raw: &[i32] = bytemuck::cast_slice(offsets_bytes);
                    for i in 0..values_from_chunk {
                        let start = (raw[i] as usize).saturating_sub(base_offset);
                        let end = (raw[i + 1] as usize).saturating_sub(base_offset);
                        if end <= string_data.len() {
                            all_strings.extend_from_slice(&string_data[start..end]);
                        }
                        all_offsets.push(all_strings.len() as i32);
                    }
                }
                VariableWidth::I64 => {
                    let raw: &[i64] = bytemuck::cast_slice(offsets_bytes);
                    for i in 0..values_from_chunk {
                        let start = (raw[i] as usize).saturating_sub(base_offset);
                        let end = (raw[i + 1] as usize).saturating_sub(base_offset);
                        if end <= string_data.len() {
                            all_strings.extend_from_slice(&string_data[start..end]);
                        }
                        all_offsets.push(all_strings.len() as i32);
                    }
                }
            }

            values_decoded += values_from_chunk;
            pos = string_data_end;
        }

        // Fill remaining with empty strings if needed
        while all_offsets.len() <= total_num_values {
            all_offsets.push(all_strings.len() as i32);
        }

        // Create output VarBinArray
        let offsets_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&all_offsets));
        let offsets_array =
            PrimitiveArray::from_byte_buffer(offsets_buffer, PType::I32, Validity::NonNullable);

        let data_buffer = ByteBuffer::from(all_strings);

        let dtype = if self.is_utf8 {
            DType::Utf8(Nullability::NonNullable)
        } else {
            DType::Binary(Nullability::NonNullable)
        };

        let array = VarBinArray::try_new(
            offsets_array.into_array(),
            data_buffer,
            dtype,
            Validity::NonNullable,
        )?;

        Ok(DecodedData::Array(array.into_array()))
    }

    fn num_buffers(&self) -> usize {
        // In MiniBlock format, Variable encoding uses a single combined buffer
        // with [offsets | data] concatenated. The single-buffer mode in decode()
        // handles this format correctly.
        1
    }
}

/// Decoder for variable-length data in flat format (for dictionary items).
///
/// Unlike `VariableDecoder` which handles chunked MiniBlock format, this decoder
/// handles flat variable-width format: `[n+1 offsets][string data]`
/// where offsets are relative to the start of string data.
///
/// This format is used for dictionary items in Lance's dictionary encoding.
pub struct FlatVariableDecoder {
    offset_width: VariableWidth,
    is_utf8: bool,
}

impl FlatVariableDecoder {
    /// Create a new flat variable decoder.
    pub fn new(offset_width: VariableWidth, is_utf8: bool) -> Self {
        Self {
            offset_width,
            is_utf8,
        }
    }
}

impl LanceDecoder for FlatVariableDecoder {
    fn decode(&self, buffers: &[&[u8]], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("FlatVariable decoder: expected at least 1 buffer, got 0");
        }

        let total_num_values = num_values as usize;

        if total_num_values == 0 {
            let offsets = PrimitiveArray::from_byte_buffer(
                ByteBuffer::copy_from(&0i32.to_le_bytes()),
                PType::I32,
                Validity::NonNullable,
            );
            let dtype = if self.is_utf8 {
                DType::Utf8(Nullability::NonNullable)
            } else {
                DType::Binary(Nullability::NonNullable)
            };
            let array = VarBinArray::try_new(
                offsets.into_array(),
                ByteBuffer::empty(),
                dtype,
                Validity::NonNullable,
            )?;
            return Ok(DecodedData::Array(array.into_array()));
        }

        let data = buffers[0];
        let offset_width = self.offset_width.byte_width();
        let num_offsets = total_num_values + 1;
        let offsets_size = num_offsets * offset_width;

        if data.len() < offsets_size {
            vortex_bail!(
                "FlatVariable: buffer too small for {} offsets (need {}, got {})",
                num_offsets,
                offsets_size,
                data.len()
            );
        }

        // Read offsets and string data
        let offsets_bytes = &data[..offsets_size];
        let string_data = &data[offsets_size..];

        let dtype = if self.is_utf8 {
            DType::Utf8(Nullability::NonNullable)
        } else {
            DType::Binary(Nullability::NonNullable)
        };

        // Optimized path for i32 offsets: use zero-copy when possible
        match self.offset_width {
            VariableWidth::I32 => {
                // Copy offsets as a single block (faster than element-by-element)
                let offsets_buffer = ByteBuffer::copy_from(offsets_bytes);
                let offsets_array = PrimitiveArray::from_byte_buffer(
                    offsets_buffer,
                    PType::I32,
                    Validity::NonNullable,
                );
                let array = VarBinArray::try_new(
                    offsets_array.into_array(),
                    ByteBuffer::copy_from(string_data),
                    dtype,
                    Validity::NonNullable,
                )?;
                Ok(DecodedData::Array(array.into_array()))
            }
            VariableWidth::I64 => {
                // Convert i64 offsets to i32 using chunks for better performance
                let raw_offsets: &[i64] = bytemuck::cast_slice(offsets_bytes);
                let all_offsets: Vec<i32> = raw_offsets.iter().map(|&o| o as i32).collect();

                let offsets_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&all_offsets));
                let offsets_array = PrimitiveArray::from_byte_buffer(
                    offsets_buffer,
                    PType::I32,
                    Validity::NonNullable,
                );
                let array = VarBinArray::try_new(
                    offsets_array.into_array(),
                    ByteBuffer::copy_from(string_data),
                    dtype,
                    Validity::NonNullable,
                )?;
                Ok(DecodedData::Array(array.into_array()))
            }
        }
    }

    fn num_buffers(&self) -> usize {
        1
    }

    /// Optimized sparse take that only reads the offsets and strings at requested indices.
    ///
    /// Instead of decoding all N dictionary entries and then taking K values,
    /// this only reads:
    /// 1. The offsets at indices [i, i+1] for each requested index
    /// 2. The string bytes for those specific entries
    ///
    /// This is O(K) instead of O(N) - critical for high-cardinality dictionaries.
    fn take_indices(
        &self,
        buffers: &[ByteBuffer],
        num_values: u64,
        indices: &[u64],
    ) -> VortexResult<vortex::array::ArrayRef> {
        use vortex::array::arrays::VarBinArray;
        use vortex::array::IntoArray;

        if buffers.is_empty() {
            vortex_bail!("FlatVariable decoder: expected at least 1 buffer, got 0");
        }

        if indices.is_empty() {
            let offsets = PrimitiveArray::from_byte_buffer(
                ByteBuffer::copy_from(&0i32.to_le_bytes()),
                PType::I32,
                Validity::NonNullable,
            );
            let dtype = if self.is_utf8 {
                DType::Utf8(Nullability::NonNullable)
            } else {
                DType::Binary(Nullability::NonNullable)
            };
            let array = VarBinArray::try_new(
                offsets.into_array(),
                ByteBuffer::empty(),
                dtype,
                Validity::NonNullable,
            )?;
            return Ok(array.into_array());
        }

        let data = buffers[0].as_ref();
        let num_values = num_values as usize;
        let offset_width = self.offset_width.byte_width();
        let offsets_size = (num_values + 1) * offset_width;

        if data.len() < offsets_size {
            vortex_bail!(
                "FlatVariable: buffer too small for {} offsets (need {}, got {})",
                num_values + 1,
                offsets_size,
                data.len()
            );
        }

        let offsets_bytes = &data[..offsets_size];
        let string_data_start = offsets_size;

        // Helper to read offset at position
        let read_offset = |idx: usize| -> usize {
            let byte_offset = idx * offset_width;
            match self.offset_width {
                VariableWidth::I32 => {
                    let bytes: [u8; 4] = offsets_bytes[byte_offset..byte_offset + 4]
                        .try_into()
                        .unwrap();
                    i32::from_le_bytes(bytes) as usize
                }
                VariableWidth::I64 => {
                    let bytes: [u8; 8] = offsets_bytes[byte_offset..byte_offset + 8]
                        .try_into()
                        .unwrap();
                    i64::from_le_bytes(bytes) as usize
                }
            }
        };

        // Build new offsets and concatenated string data for only the requested indices
        let mut new_offsets: Vec<i32> = Vec::with_capacity(indices.len() + 1);
        let mut new_strings: Vec<u8> = Vec::new();
        let mut current_offset: i32 = 0;
        new_offsets.push(current_offset);

        for &idx in indices {
            let idx = idx as usize;
            if idx >= num_values {
                vortex_bail!(
                    "FlatVariable take_indices: index {} out of range (max {})",
                    idx,
                    num_values - 1
                );
            }

            // Read the start and end offsets for this string
            let str_start = read_offset(idx);
            let str_end = read_offset(idx + 1);
            let str_len = str_end - str_start;

            // Copy the string bytes
            let abs_start = string_data_start + str_start;
            let abs_end = string_data_start + str_end;
            if abs_end > data.len() {
                vortex_bail!(
                    "FlatVariable: string data out of bounds for index {} ({}..{} > {})",
                    idx,
                    abs_start,
                    abs_end,
                    data.len()
                );
            }
            new_strings.extend_from_slice(&data[abs_start..abs_end]);

            current_offset += str_len as i32;
            new_offsets.push(current_offset);
        }

        // Build the result VarBinArray
        let offsets_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&new_offsets));
        let offsets_array = PrimitiveArray::from_byte_buffer(
            offsets_buffer,
            PType::I32,
            Validity::NonNullable,
        );

        let dtype = if self.is_utf8 {
            DType::Utf8(Nullability::NonNullable)
        } else {
            DType::Binary(Nullability::NonNullable)
        };

        let array = VarBinArray::try_new(
            offsets_array.into_array(),
            ByteBuffer::from(new_strings),
            dtype,
            Validity::NonNullable,
        )?;

        Ok(array.into_array())
    }
}

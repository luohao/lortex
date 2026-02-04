//! FSST decoder for compressed strings.
//!
//! FSST (Fast Static Symbol Table) is a compression algorithm optimized for
//! string data. It replaces common byte sequences with single-byte codes
//! using a learned symbol table.
//!
//! # Encoding Layout (Lance v2.1)
//!
//! In Lance v2.1 MiniBlock format:
//! - The symbol_table is stored in the protobuf message, NOT in the buffer
//! - The buffer contains: `[offsets | compressed_data]` (Variable-like format)
//!
//! Symbol table format (2312 bytes):
//! ```text
//! [header: 8 bytes]
//! [symbols: 255 * 8 bytes = 2040 bytes] (codes 0-254)
//! [lengths: 256 bytes]
//! [padding: 8 bytes]
//! ```
//!
//! # Decision: Full Decompression
//!
//! This decoder fully decompresses FSST data to produce a `VarBinArray`.
//! We don't preserve FSST compression in Vortex because:
//!
//! 1. Vortex `FSSTArray` requires `uncompressed_lengths` which Lance doesn't store
//! 2. Computing `uncompressed_lengths` requires full decompression anyway
//! 3. Lance's native reader also fully decompresses FSST
//!
//! This matches Lance's behavior exactly with no performance penalty.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use once_cell::sync::Lazy;

use vortex::array::arrays::{PrimitiveArray, VarBinArray};
use vortex::array::validity::Validity;
use vortex::array::IntoArray;
use vortex::buffer::ByteBuffer;
use vortex::dtype::{DType, Nullability, PType};
use vortex::error::{vortex_bail, VortexResult};

use crate::decode::{DecodedData, LanceDecoder};

/// Size of the FSST symbol table (maximum).
/// Format: 8 bytes header + up to 256 symbols * 8 bytes + up to 256 bytes lengths = 2312 bytes max.
/// Note: Actual size depends on n_symbols in header; symbols and lengths are packed.
#[allow(dead_code)]
pub const FSST_SYMBOL_TABLE_SIZE: usize = 8 + 256 * 8 + 256; // = 2312

/// Decoder for Lance's FSST encoding.
///
/// FSST encoding compresses strings using a learned symbol table.
/// This decoder fully decompresses the data to produce a `VarBinArray`.
///
/// The symbol_table is passed separately (from protobuf) and the buffer
/// contains `[offsets | compressed_data]` in Variable-like format.
///
/// # Example
///
/// ```ignore
/// let decoder = FsstDecoder::new(FsstOffsetWidth::I32, symbol_table_bytes);
/// let decoded = decoder.decode(&buffer, 100)?;
/// // Returns VarBinArray with fully decompressed strings
/// ```
pub struct FsstDecoder {
    /// Width of offset values (32 or 64 bits).
    offset_width: FsstOffsetWidth,
    /// Raw symbol table bytes (for fast FSST decode).
    symbol_table: Arc<Vec<u8>>,
    /// Pre-parsed symbol table for fast decompression.
    parsed_table: Arc<ParsedSymbolTable>,
}

/// Pre-parsed FSST symbol table for efficient decompression.
struct ParsedSymbolTable {
    /// Symbols as u64 values (256 entries for codes 0-255).
    symbols: [u64; 256],
    /// Symbol lengths (256 entries for codes 0-255).
    lengths: [u8; 256],
    /// Whether the symbol table is empty (no compression).
    is_empty: bool,
}

impl ParsedSymbolTable {
    fn from_bytes(symbol_table: &[u8]) -> Self {
        if symbol_table.len() < 8 {
            return Self {
                symbols: [0; 256],
                lengths: [0; 256],
                is_empty: true,
            };
        }

        // Parse header (first 8 bytes as u64)
        // Format: FSST_MAGIC (32 bits) | encoder_switch (8) | suffix_lim (8) | terminator (8) | n_symbols (8)
        let header = u64::from_ne_bytes(symbol_table[..8].try_into().unwrap());

        // Check for FSST magic
        const FSST_MAGIC: u64 = 0x46535354 << 32; // "FSST"
        if header & FSST_MAGIC != FSST_MAGIC {
            // Not valid FSST data
            return Self {
                symbols: [0; 256],
                lengths: [0; 256],
                is_empty: true,
            };
        }

        // Check decoder_switch bit (bit 24)
        let decoder_switch_on = (header & (1 << 24)) != 0;
        if !decoder_switch_on {
            // Compression was not applied, data is uncompressed
            return Self {
                symbols: [0; 256],
                lengths: [0; 256],
                is_empty: true,
            };
        }

        // Get number of symbols from lower 8 bits
        let n_symbols = (header & 0xFF) as usize;

        // Parse symbols (n_symbols * 8 bytes starting at offset 8)
        let mut symbols = [0u64; 256];
        let mut pos = 8;
        for i in 0..n_symbols {
            if pos + 8 <= symbol_table.len() {
                symbols[i] = u64::from_ne_bytes(symbol_table[pos..pos + 8].try_into().unwrap());
                pos += 8;
            }
        }

        // Parse lengths (n_symbols bytes immediately after symbols)
        let mut lengths = [0u8; 256];
        for i in 0..n_symbols {
            if pos < symbol_table.len() {
                lengths[i] = symbol_table[pos];
                pos += 1;
            }
        }

        Self {
            symbols,
            lengths,
            is_empty: false,
        }
    }
}

/// Width of offset values in FSST encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsstOffsetWidth {
    /// 32-bit offsets
    I32,
    /// 64-bit offsets
    I64,
}

impl FsstOffsetWidth {
    /// Get the number of bytes per offset.
    #[inline]
    pub fn byte_width(self) -> usize {
        match self {
            FsstOffsetWidth::I32 => 4,
            FsstOffsetWidth::I64 => 8,
        }
    }
}

impl FsstDecoder {
    /// Create a new FSST decoder.
    ///
    /// # Arguments
    ///
    /// * `offset_width` - The width of offset values in the compressed data
    /// * `symbol_table` - The FSST symbol table bytes (from protobuf)
    pub fn new(offset_width: FsstOffsetWidth, symbol_table: Vec<u8>) -> Self {
        // Cache parsed symbol tables across decoders to avoid repeated parsing cost.
        static TABLE_CACHE: Lazy<Mutex<std::collections::HashMap<u64, Arc<ParsedSymbolTable>>>> =
            Lazy::new(|| Mutex::new(std::collections::HashMap::new()));

        let mut hasher = DefaultHasher::new();
        symbol_table.hash(&mut hasher);
        let hash = hasher.finish();

        let parsed_table = {
            let mut cache = TABLE_CACHE.lock().expect("fsst table cache poisoned");
            cache
                .entry(hash)
                .or_insert_with(|| Arc::new(ParsedSymbolTable::from_bytes(&symbol_table)))
                .clone()
        };
        Self {
            offset_width,
            symbol_table: Arc::new(symbol_table),
            parsed_table,
        }
    }

    /// Create a decoder with 32-bit offsets.
    pub fn with_i32_offsets(symbol_table: Vec<u8>) -> Self {
        Self::new(FsstOffsetWidth::I32, symbol_table)
    }

    /// Create a decoder with 64-bit offsets.
    pub fn with_i64_offsets(symbol_table: Vec<u8>) -> Self {
        Self::new(FsstOffsetWidth::I64, symbol_table)
    }
}

/// FSST escape code - indicates the next byte is a literal.
const ESCAPE_CODE: u8 = 255;

impl LanceDecoder for FsstDecoder {
    fn decode(&self, buffers: &[&[u8]], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("FSST decoder: expected at least 1 buffer, got 0");
        }
        let total_num_values = num_values as usize;

        if total_num_values == 0 {
            // Return empty VarBinArray
            let offsets = PrimitiveArray::from_byte_buffer(
                ByteBuffer::copy_from(&0i32.to_le_bytes()),
                PType::I32,
                Validity::NonNullable,
            );
            let array = VarBinArray::try_new(
                offsets.into_array(),
                ByteBuffer::empty(),
                DType::Utf8(Nullability::NonNullable),
                Validity::NonNullable,
            )?;
            return Ok(DecodedData::Array(array.into_array()));
        }

        // MiniBlock FSST format: buffer contains multiple chunks, each with:
        // [offsets (chunk_values+1 * offset_width bytes)][FSST compressed data]
        // Chunks are 16-byte aligned with 12-byte headers between them.
        // Lance FSST uses 512 values per chunk.
        let data = buffers[0];
        let offset_width = self.offset_width.byte_width();

        // Pre-estimate decompressed size (FSST typically expands ~2-4x)
        let estimated_decompressed_size = data.len() * 4;

        // Pre-allocate output buffers
        let mut decompressed_data: Vec<u8> = Vec::with_capacity(estimated_decompressed_size);
        let mut decompressed_offsets: Vec<i32> = Vec::with_capacity(total_num_values + 1);
        decompressed_offsets.push(0);

        let mut values_decoded = 0;
        let mut pos = 0;

        // Helper to read i32 offset at byte position
        let read_i32_at = |byte_pos: usize| -> usize {
            i32::from_le_bytes(data[byte_pos..byte_pos + 4].try_into().unwrap()) as usize
        };
        // Helper to read i64 offset at byte position
        let read_i64_at = |byte_pos: usize| -> usize {
            i64::from_le_bytes(data[byte_pos..byte_pos + 8].try_into().unwrap()) as usize
        };

        // Process chunks - similar to Variable decoder but with FSST decompression
        // MiniBlock format has an 8-byte header at each chunk boundary (except the first chunk):
        // [4 bytes: metadata] [4 bytes: 0xFEFEFEFE marker] [offsets...] [compressed_data...]
        const CHUNK_HEADER_SIZE: usize = 8;

        while values_decoded < total_num_values && pos < data.len() {
            // Check for chunk header (0xFEFEFEFE marker at offset 4)
            // The first chunk at pos=0 has no header (buffer-level header already stripped)
            if pos > 0 && pos + 8 <= data.len() {
                let marker = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap());
                if marker == 0xFEFEFEFE {
                    // Skip the 8-byte chunk header
                    pos += CHUNK_HEADER_SIZE;
                }
            }

            // Read the first offset to get chunk metadata
            if pos + offset_width > data.len() {
                break;
            }

            let first_offset_value = match self.offset_width {
                FsstOffsetWidth::I32 => read_i32_at(pos),
                FsstOffsetWidth::I64 => read_i64_at(pos),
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

            // Determine compressed data range from offsets
            let base_offset = match self.offset_width {
                FsstOffsetWidth::I32 => read_i32_at(pos),
                FsstOffsetWidth::I64 => read_i64_at(pos),
            };
            let last_offset = match self.offset_width {
                FsstOffsetWidth::I32 => {
                    if values_from_chunk < chunk_num_offsets {
                        read_i32_at(pos + values_from_chunk * 4)
                    } else {
                        base_offset
                    }
                }
                FsstOffsetWidth::I64 => {
                    if values_from_chunk < chunk_num_offsets {
                        read_i64_at(pos + values_from_chunk * 8)
                    } else {
                        base_offset
                    }
                }
            };
            let compressed_data_len = last_offset - base_offset;

            let compressed_data_start = offsets_end;
            let compressed_data_end = compressed_data_start + compressed_data_len;

            if compressed_data_end > data.len() {
                break;
            }

            let chunk_compressed_data = &data[compressed_data_start..compressed_data_end];

            // Build offsets for this chunk and decompress in bulk (faster).
            let mut chunk_offsets: Vec<i32> = Vec::with_capacity(values_from_chunk + 1);
            chunk_offsets.push(0);
            for i in 0..values_from_chunk {
                let end = match self.offset_width {
                    FsstOffsetWidth::I32 => {
                        read_i32_at(pos + (i + 1) * 4).saturating_sub(base_offset)
                    }
                    FsstOffsetWidth::I64 => {
                        read_i64_at(pos + (i + 1) * 8).saturating_sub(base_offset)
                    }
                };
                chunk_offsets.push(end as i32);
            }

            decompress_fsst_buffers(
                self.symbol_table.as_ref(),
                chunk_compressed_data,
                &chunk_offsets,
                &mut decompressed_data,
                &mut decompressed_offsets,
            );

            values_decoded += values_from_chunk;
            // Align to next 16-byte boundary for next chunk
            pos = (compressed_data_end + 15) & !15;
        }

        // Fill remaining with empty strings if needed
        while decompressed_offsets.len() <= total_num_values {
            decompressed_offsets.push(decompressed_data.len() as i32);
        }

        // Create output VarBinArray
        let offsets_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&decompressed_offsets));
        let offsets_array =
            PrimitiveArray::from_byte_buffer(offsets_buffer, PType::I32, Validity::NonNullable);

        let data_buffer = ByteBuffer::from(decompressed_data);

        let array = VarBinArray::try_new(
            offsets_array.into_array(),
            data_buffer,
            DType::Utf8(Nullability::NonNullable),
            Validity::NonNullable,
        )?;

        Ok(DecodedData::Array(array.into_array()))
    }

    fn num_buffers(&self) -> usize {
        1 // [offsets | data] in single buffer (symbol_table is in proto)
    }

    /// Take values at specific indices.
    ///
    /// Optimized sparse access: only decodes the chunks containing the requested indices,
    /// avoiding full page decompression.
    fn take_indices(
        &self,
        buffers: &[ByteBuffer],
        num_values: u64,
        indices: &[u64],
    ) -> VortexResult<vortex::array::ArrayRef> {
        if indices.is_empty() {
            // Return empty VarBinArray
            let offsets = PrimitiveArray::from_byte_buffer(
                ByteBuffer::copy_from(&0i32.to_le_bytes()),
                PType::I32,
                Validity::NonNullable,
            );
            let array = VarBinArray::try_new(
                offsets.into_array(),
                ByteBuffer::empty(),
                DType::Utf8(Nullability::NonNullable),
                Validity::NonNullable,
            )?;
            return Ok(array.into_array());
        }

        if buffers.is_empty() {
            vortex_bail!("FSST decoder: expected at least 1 buffer, got 0");
        }

        let data = buffers[0].as_ref();
        let offset_width = self.offset_width.byte_width();
        let total_num_values = num_values as usize;

        // Helper to read offsets
        let read_offset = |pos: usize| -> usize {
            match self.offset_width {
                FsstOffsetWidth::I32 => {
                    i32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize
                }
                FsstOffsetWidth::I64 => {
                    i64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize
                }
            }
        };

        const CHUNK_HEADER_SIZE: usize = 8;

        // First pass: scan chunks to find their boundaries
        // Each chunk entry: (chunk_start_pos, first_value_idx, num_values, offsets_end_pos)
        let mut chunk_info: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut values_counted = 0usize;
        let mut pos = 0;

        while values_counted < total_num_values && pos < data.len() {
            // Check for chunk header
            if pos > 0 && pos + 8 <= data.len() {
                let marker = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap());
                if marker == 0xFEFEFEFE {
                    pos += CHUNK_HEADER_SIZE;
                }
            }

            if pos + offset_width > data.len() {
                break;
            }

            let first_offset_value = read_offset(pos);
            if first_offset_value == 0 || first_offset_value > data.len() - pos {
                pos += offset_width;
                continue;
            }

            let chunk_num_offsets = first_offset_value / offset_width;
            let chunk_num_values = chunk_num_offsets.saturating_sub(1);
            if chunk_num_values == 0 {
                pos += offset_width;
                continue;
            }

            let values_from_chunk = chunk_num_values.min(total_num_values - values_counted);
            let offsets_end = pos + first_offset_value;

            if offsets_end > data.len() {
                break;
            }

            chunk_info.push((pos, values_counted, values_from_chunk, offsets_end));
            values_counted += values_from_chunk;

            // Move to next chunk
            let last_offset = read_offset(pos + chunk_num_values * offset_width);
            let data_end = offsets_end + last_offset;
            pos = (data_end + 15) & !15; // 16-byte alignment
        }

        if chunk_info.is_empty() {
            // Return empty
            let offsets = PrimitiveArray::from_byte_buffer(
                ByteBuffer::copy_from(&0i32.to_le_bytes()),
                PType::I32,
                Validity::NonNullable,
            );
            let array = VarBinArray::try_new(
                offsets.into_array(),
                ByteBuffer::empty(),
                DType::Utf8(Nullability::NonNullable),
                Validity::NonNullable,
            )?;
            return Ok(array.into_array());
        }

        // Sort indices and track original positions
        let mut sorted_indices: Vec<(usize, u64)> = indices
            .iter()
            .enumerate()
            .map(|(pos, &idx)| (pos, idx))
            .collect();
        sorted_indices.sort_by_key(|(_, idx)| *idx);

        // Group indices by chunk
        // chunk_idx -> Vec<(result_pos, local_idx_in_chunk)>
        let mut chunk_to_indices: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
            std::collections::BTreeMap::new();

        for (result_pos, global_idx) in sorted_indices {
            let global_idx = global_idx as usize;
            // Binary search to find which chunk contains this index
            let chunk_idx = chunk_info
                .iter()
                .enumerate()
                .find(|(_, (_, first_val, num_vals, _))| {
                    global_idx >= *first_val && global_idx < *first_val + *num_vals
                })
                .map(|(idx, _)| idx);

            if let Some(chunk_idx) = chunk_idx {
                let (_, first_val, _, _) = chunk_info[chunk_idx];
                let local_idx = global_idx - first_val;
                chunk_to_indices
                    .entry(chunk_idx)
                    .or_default()
                    .push((result_pos, local_idx));
            }
        }

        // Decode only the needed chunks and extract value ranges
        let mut results: Vec<(usize, std::ops::Range<usize>)> =
            Vec::with_capacity(indices.len());

        for (chunk_idx, indices_in_chunk) in chunk_to_indices {
            let (chunk_start, _, chunk_num_values, offsets_end) = chunk_info[chunk_idx];

            // Read offsets for this chunk
            let mut chunk_offsets: Vec<usize> = Vec::with_capacity(chunk_num_values + 1);
            for i in 0..=chunk_num_values {
                chunk_offsets.push(read_offset(chunk_start + i * offset_width));
            }

            // Get the compressed data region
            let last_offset = chunk_offsets[chunk_num_values];
            let compressed_data_start = offsets_end;
            let compressed_data_end = compressed_data_start + last_offset;

            if compressed_data_end > data.len() {
                vortex_bail!(
                    "FSST sparse take: compressed data extends beyond buffer: {} > {}",
                    compressed_data_end,
                    data.len()
                );
            }

            // Extract and decompress only the requested strings from this chunk
            for (result_pos, local_idx) in indices_in_chunk {
                let base_offset = chunk_offsets[0];
                let str_start = compressed_data_start + chunk_offsets[local_idx] - base_offset;
                let str_end = compressed_data_start + chunk_offsets[local_idx + 1] - base_offset;

                if str_end > data.len() {
                    vortex_bail!(
                        "FSST sparse take: string data extends beyond buffer at idx {}: {}..{} > {}",
                        local_idx, str_start, str_end, data.len()
                    );
                }

                results.push((result_pos, str_start..str_end));
            }
        }

        // Sort by original position
        results.sort_by_key(|(pos, _)| *pos);

        // Batch decompress all requested strings in one pass.
        let mut compressed_offsets: Vec<i32> = Vec::with_capacity(results.len() + 1);
        let mut compressed_data: Vec<u8> = Vec::new();
        compressed_offsets.push(0);

        for (_, range) in &results {
            compressed_data.extend_from_slice(&data[range.clone()]);
            if compressed_data.len() > i32::MAX as usize {
                vortex_bail!(
                    "FSST sparse take: compressed data size {} exceeds i32::MAX",
                    compressed_data.len()
                );
            }
            compressed_offsets.push(compressed_data.len() as i32);
        }

        let mut decompressed_data: Vec<u8> = Vec::new();
        let mut decompressed_offsets: Vec<i32> = Vec::with_capacity(results.len() + 1);
        decompress_fsst_buffers(
            self.symbol_table.as_ref(),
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
            DType::Utf8(Nullability::NonNullable),
            Validity::NonNullable,
        )?;

        Ok(array.into_array())
    }

    fn take_from_single_chunk(
        &self,
        buffer: &ByteBuffer,
        num_values: u64,
        _chunk_index: usize,
        indices: &[u64],
    ) -> VortexResult<vortex::array::ArrayRef> {
        use vortex::array::arrays::PrimitiveArray;

        if indices.is_empty() {
            let offsets = PrimitiveArray::from_byte_buffer(
                ByteBuffer::copy_from(&0i32.to_le_bytes()),
                PType::I32,
                Validity::NonNullable,
            );
            let array = VarBinArray::try_new(
                offsets.into_array(),
                ByteBuffer::empty(),
                DType::Utf8(Nullability::NonNullable),
                Validity::NonNullable,
            )?;
            return Ok(array.into_array());
        }

        let data = buffer.as_ref();
        let offset_width = self.offset_width.byte_width();
        let total_num_values = num_values as usize;

        if data.len() < (total_num_values + 1) * offset_width {
            vortex_bail!(
                "FSST sparse take: buffer too small for {} offsets (len {})",
                total_num_values + 1,
                data.len()
            );
        }

        let read_offset = |pos: usize| -> usize {
            match self.offset_width {
                FsstOffsetWidth::I32 => {
                    i32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize
                }
                FsstOffsetWidth::I64 => {
                    i64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize
                }
            }
        };

        let mut offsets: Vec<usize> = Vec::with_capacity(total_num_values + 1);
        for i in 0..=total_num_values {
            offsets.push(read_offset(i * offset_width));
        }

        let base_offset = offsets[0];
        let compressed_data_start = base_offset;
        let compressed_data_end = offsets[total_num_values];
        if compressed_data_end > data.len() {
            vortex_bail!(
                "FSST sparse take: compressed data extends beyond buffer: {} > {}",
                compressed_data_end,
                data.len()
            );
        }

        let mut results: Vec<(usize, std::ops::Range<usize>)> =
            Vec::with_capacity(indices.len());
        for (result_pos, &idx) in indices.iter().enumerate() {
            let idx = idx as usize;
            if idx >= total_num_values {
                vortex_bail!(
                    "FSST sparse take: index {} out of bounds for {} values",
                    idx,
                    total_num_values
                );
            }
            let str_start = compressed_data_start + offsets[idx] - base_offset;
            let str_end = compressed_data_start + offsets[idx + 1] - base_offset;

            if str_end > data.len() {
                vortex_bail!(
                    "FSST sparse take: string data extends beyond buffer at idx {}: {}..{} > {}",
                    idx,
                    str_start,
                    str_end,
                    data.len()
                );
            }

            results.push((result_pos, str_start..str_end));
        }

        // Sort by original position
        results.sort_by_key(|(pos, _)| *pos);

        // Batch decompress all requested strings in one pass.
        let mut compressed_offsets: Vec<i32> = Vec::with_capacity(results.len() + 1);
        let mut compressed_data: Vec<u8> = Vec::new();
        compressed_offsets.push(0);

        for (_, range) in &results {
            compressed_data.extend_from_slice(&data[range.clone()]);
            if compressed_data.len() > i32::MAX as usize {
                vortex_bail!(
                    "FSST sparse take: compressed data size {} exceeds i32::MAX",
                    compressed_data.len()
                );
            }
            compressed_offsets.push(compressed_data.len() as i32);
        }

        let mut decompressed_data: Vec<u8> = Vec::new();
        let mut decompressed_offsets: Vec<i32> = Vec::with_capacity(results.len() + 1);
        decompress_fsst_buffers(
            self.symbol_table.as_ref(),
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
            DType::Utf8(Nullability::NonNullable),
            Validity::NonNullable,
        )?;

        Ok(array.into_array())
    }
}

impl FsstDecoder {
    /// Decompress FSST-compressed data inline without allocation.
    #[inline]
    fn decompress_fsst_inline(&self, compressed: &[u8], output: &mut Vec<u8>) {
        let table = &self.parsed_table;

        // Handle empty symbol table (no compression was applied)
        if table.is_empty {
            output.extend_from_slice(compressed);
            return;
        }

        let mut i = 0;
        while i < compressed.len() {
            let code = compressed[i];

            if code == ESCAPE_CODE {
                // Next byte is a literal
                i += 1;
                if i < compressed.len() {
                    output.push(compressed[i]);
                }
                i += 1;
            } else {
                // Look up symbol (codes 0-254 are valid, 255 is escape handled above)
                let len = table.lengths[code as usize] as usize;
                if len > 0 {
                    let symbol = table.symbols[code as usize];
                    let symbol_bytes = symbol.to_le_bytes();
                    output.extend_from_slice(&symbol_bytes[..len.min(8)]);
                }
                i += 1;
            }
        }
    }
}

/// Public FSST decompression helper for use in FullZip decoder.
///
/// Decompresses FSST-compressed bytes using the provided symbol table.
/// The input/output offsets arrays define the boundaries of each string.
///
/// # Arguments
/// * `symbol_table` - The FSST symbol table bytes (2312 bytes)
/// * `compressed_data` - Concatenated compressed string data
/// * `compressed_offsets` - Offsets into compressed_data for each string
/// * `decompressed_data` - Output buffer for decompressed data
/// * `decompressed_offsets` - Output offsets for decompressed strings
pub fn decompress_fsst_buffers(
    symbol_table: &[u8],
    compressed_data: &[u8],
    compressed_offsets: &[i32],
    decompressed_data: &mut Vec<u8>,
    decompressed_offsets: &mut Vec<i32>,
) {
    // Fast path: use the fsst crate's decoder when the symbol table is the
    // standard FSST size. This is the same implementation used by Lance.
    if symbol_table.len() == fsst::fsst::FSST_SYMBOL_TABLE_SIZE {
        // Ensure output buffers are large enough (fsst requires size checks).
        let mut out_data = vec![0u8; compressed_data.len() * 4];
        let mut out_offsets = vec![0i32; compressed_offsets.len()];

        if fsst::fsst::decompress(
            symbol_table,
            compressed_data,
            compressed_offsets,
            &mut out_data,
            &mut out_offsets,
        )
        .is_ok()
        {
            // Adjust offsets if we are appending to an existing buffer.
            let base = decompressed_data.len() as i32;
            let final_len = out_offsets.last().copied().unwrap_or(0) as usize;
            decompressed_data.extend_from_slice(&out_data[..final_len]);
            if base == 0 {
                decompressed_offsets.extend_from_slice(&out_offsets);
            } else {
                decompressed_offsets
                    .extend(out_offsets.into_iter().map(|o| o + base));
            }
            return;
        }
        // If fsst decode fails, fall back to the pure-Rust implementation below.
    }

    let table = ParsedSymbolTable::from_bytes(symbol_table);

    // Handle empty symbol table (no compression was applied)
    if table.is_empty {
        decompressed_data.extend_from_slice(compressed_data);
        decompressed_offsets.extend_from_slice(compressed_offsets);
        return;
    }

    decompressed_offsets.push(0);

    // Decompress each string
    for window in compressed_offsets.windows(2) {
        let start = window[0] as usize;
        let end = window[1] as usize;
        let compressed = &compressed_data[start..end];

        // Decompress this string
        let mut i = 0;
        while i < compressed.len() {
            let code = compressed[i];

            if code == ESCAPE_CODE {
                // Next byte is a literal
                i += 1;
                if i < compressed.len() {
                    decompressed_data.push(compressed[i]);
                }
                i += 1;
            } else {
                // Look up symbol
                let len = table.lengths[code as usize] as usize;
                if len > 0 {
                    let symbol = table.symbols[code as usize];
                    let symbol_bytes = symbol.to_le_bytes();
                    decompressed_data.extend_from_slice(&symbol_bytes[..len.min(8)]);
                }
                i += 1;
            }
        }

        decompressed_offsets.push(decompressed_data.len() as i32);
    }
}

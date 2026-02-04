//! General decoder for Zstd-compressed data.
//!
//! Lance's "General" encoding wraps another encoding with Zstd compression.
//! This decoder decompresses the data first, then delegates to an inner decoder.
//!
//! # Common Use Cases
//!
//! - `General(Flat)` - Zstd-compressed integers
//! - `General(ByteStreamSplit)` - Zstd-compressed floats (most common for floats)
//! - `General(Variable)` - Zstd-compressed strings
//!
//! # Performance Note
//!
//! Zstd decompression is CPU-intensive. Consider using `spawn_blocking`
//! when decoding large buffers to avoid blocking the async runtime.

use std::io::Read;

use vortex::error::{vortex_bail, vortex_err, VortexResult};

use crate::decode::{DecodedData, LanceDecoder};

/// Decoder for Lance's General (Zstd) encoding.
///
/// This decoder decompresses Zstd-compressed data and delegates to an
/// inner decoder for the actual data interpretation.
///
/// # Example
///
/// ```ignore
/// // Decode Zstd-compressed floats
/// let inner = ByteStreamSplitDecoder::new(PType::F32);
/// let decoder = GeneralDecoder::new(Box::new(inner));
/// let decoded = decoder.decode(&zstd_compressed_bytes, 100)?;
/// ```
pub struct GeneralDecoder {
    /// The inner decoder to delegate to after decompression.
    inner: Box<dyn LanceDecoder>,
}

impl GeneralDecoder {
    /// Create a new General decoder with the specified inner decoder.
    ///
    /// # Arguments
    ///
    /// * `inner` - The decoder to use after Zstd decompression
    pub fn new(inner: Box<dyn LanceDecoder>) -> Self {
        Self { inner }
    }

    /// Create a General decoder wrapping a FlatDecoder.
    pub fn flat(ptype: vortex::dtype::PType) -> Self {
        Self::new(Box::new(crate::decode::FlatDecoder::new(ptype)))
    }

    /// Create a General decoder wrapping a ByteStreamSplitDecoder.
    pub fn bytestreamsplit(ptype: vortex::dtype::PType) -> Self {
        Self::new(Box::new(crate::decode::ByteStreamSplitDecoder::new(ptype)))
    }

    /// Create a General decoder wrapping a VariableDecoder.
    pub fn variable(offset_width: crate::decode::variable::VariableWidth, is_utf8: bool) -> Self {
        Self::new(Box::new(crate::decode::VariableDecoder::new(
            offset_width,
            is_utf8,
        )))
    }
}

impl LanceDecoder for GeneralDecoder {
    fn decode(&self, buffers: &[&[u8]], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("General decoder: expected at least 1 buffer, got 0");
        }

        let data = buffers[0];
        if data.is_empty() {
            // Empty data decompresses to empty
            let empty: &[u8] = &[];
            return self.inner.decode(&[empty], num_values);
        }

        // Decompress using Zstd
        let decompressed = decompress_zstd(data)?;

        // Delegate to inner decoder
        self.inner.decode(&[&decompressed[..]], num_values)
    }
}

/// Zstd magic number (RFC 8878, section 3.1.1)
const ZSTD_MAGIC_NUMBER: u32 = 0xFD2FB528;

/// Check if data is in raw Zstd stream format (vs length-prefixed).
///
/// Lance's Zstd format has two variants:
/// 1. Raw stream format - starts with Zstd magic number
/// 2. Length-prefixed format - 8 bytes uncompressed length, then compressed data
fn is_raw_zstd_stream(data: &[u8]) -> bool {
    if data.len() < 8 {
        return true; // Can't be length-prefixed if less than 8 bytes
    }

    // Read first 4 bytes as potential magic number
    let magic = u32::from_le_bytes(data[..4].try_into().unwrap());

    if magic == ZSTD_MAGIC_NUMBER {
        // Looks like a Zstd frame - verify by checking reserved bit in FHD
        // Per RFC 8878, the reserved bit (bit 3) in FHD must be 0
        const FHD_BYTE_INDEX: usize = 4;
        const FHD_RESERVED_BIT_MASK: u8 = 0b0001_0000;
        let fhd_byte = data[FHD_BYTE_INDEX];
        let reserved_bit = fhd_byte & FHD_RESERVED_BIT_MASK;

        if reserved_bit != 0 {
            // Reserved bit is 1 - not a valid Zstd frame
            // Must be length-prefixed where length coincidentally matches magic
            false
        } else {
            // Valid Zstd frame header
            true
        }
    } else {
        // Doesn't start with magic number - must be length-prefixed
        false
    }
}

/// Maximum allowed uncompressed size for Zstd decompression (1GB).
/// This prevents OOM attacks from corrupted or malicious input.
const MAX_ZSTD_UNCOMPRESSED_SIZE: usize = 1024 * 1024 * 1024;

/// Decompress Zstd-compressed data.
///
/// Handles both Lance's length-prefixed format and raw Zstd streams.
///
/// # Safety
///
/// This function limits the maximum uncompressed size to prevent OOM attacks
/// from corrupted or malicious input data.
fn decompress_zstd(data: &[u8]) -> VortexResult<Vec<u8>> {
    if data.is_empty() {
        return Ok(Vec::new());
    }

    if is_raw_zstd_stream(data) {
        // Raw Zstd stream
        let mut decoder = zstd::Decoder::new(data)
            .map_err(|e| vortex_err!("Failed to create Zstd decoder: {}", e))?;

        let mut decompressed = Vec::new();
        decoder
            .read_to_end(&mut decompressed)
            .map_err(|e| vortex_err!("Zstd decompression failed: {}", e))?;

        // Check size after decompression for raw streams
        if decompressed.len() > MAX_ZSTD_UNCOMPRESSED_SIZE {
            vortex_bail!(
                "Zstd decompressed size {} exceeds maximum allowed size {}",
                decompressed.len(),
                MAX_ZSTD_UNCOMPRESSED_SIZE
            );
        }

        Ok(decompressed)
    } else {
        // Length-prefixed format: 8 bytes uncompressed length + compressed data
        if data.len() < 8 {
            vortex_bail!("Zstd length-prefixed format requires at least 8 bytes");
        }

        let uncompressed_len = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        let compressed_data = &data[8..];

        // Validate uncompressed size before allocation to prevent OOM
        if uncompressed_len > MAX_ZSTD_UNCOMPRESSED_SIZE {
            vortex_bail!(
                "Zstd uncompressed size {} exceeds maximum allowed size {}",
                uncompressed_len,
                MAX_ZSTD_UNCOMPRESSED_SIZE
            );
        }

        let mut decompressed = vec![0u8; uncompressed_len];
        zstd::bulk::decompress_to_buffer(compressed_data, &mut decompressed)
            .map_err(|e| vortex_err!("Zstd decompression failed: {}", e))?;

        Ok(decompressed)
    }
}

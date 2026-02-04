//! Bitmap decoder for boolean values.
//!
//! Boolean values in Lance are stored as packed bits (1 bit per value).
//! This decoder converts those packed bits into a Vortex `BoolArray`.

use vortex::array::arrays::BoolArray;
use vortex::array::validity::Validity;
use vortex::array::IntoArray;
use vortex::buffer::{BitBuffer, ByteBuffer};
use vortex::error::{vortex_bail, VortexResult};

use crate::decode::{DecodedData, LanceDecoder};

/// Decoder for Lance's boolean/bitmap encoding.
///
/// Booleans are stored as packed bits (8 values per byte).
/// This decoder creates a Vortex `BoolArray` from those bits.
///
/// # Example
///
/// ```ignore
/// let decoder = BitmapDecoder::new();
/// // 8 boolean values packed into 1 byte: 0b10101010 = [false, true, false, true, ...]
/// let bytes = &[0b10101010u8];
/// let decoded = decoder.decode(&[bytes], 8)?;
/// ```
pub struct BitmapDecoder;

impl BitmapDecoder {
    /// Create a new bitmap decoder.
    pub fn new() -> Self {
        Self
    }
}

impl Default for BitmapDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl LanceDecoder for BitmapDecoder {
    fn decode(&self, buffers: &[&[u8]], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("Bitmap decoder: expected 1 buffer, got 0");
        }
        let data = buffers[0];

        // Calculate expected bytes (ceil division for packed bits)
        let expected_bytes = (num_values as usize + 7) / 8;
        if data.len() < expected_bytes {
            vortex_bail!(
                "Bitmap decoder: expected at least {} bytes for {} values, got {}",
                expected_bytes,
                num_values,
                data.len()
            );
        }

        // Create a ByteBuffer from the data slice
        let byte_buffer = ByteBuffer::copy_from(&data[..expected_bytes]);

        // Create a BitBuffer from the ByteBuffer
        let bit_buffer = BitBuffer::new(byte_buffer, num_values as usize);

        // Create a BoolArray from the buffer
        let array = BoolArray::new(bit_buffer, Validity::NonNullable);

        Ok(DecodedData::Array(array.into_array()))
    }
}

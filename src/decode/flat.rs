//! Flat decoder for uncompressed primitive values.
//!
//! The Flat encoding in Lance stores raw bytes without any compression.
//! This decoder wraps those bytes in a Vortex `PrimitiveArray`.

use vortex::array::arrays::PrimitiveArray;
use vortex::array::validity::Validity;
use vortex::array::IntoArray;
use vortex::buffer::ByteBuffer;
use vortex::dtype::PType;
use vortex::error::{vortex_bail, VortexResult};

use crate::decode::{DecodedData, LanceDecoder};

/// Decoder for Lance's Flat encoding.
///
/// Flat encoding stores raw bytes in native byte order (little-endian).
/// This decoder wraps those bytes in a Vortex `PrimitiveArray` with
/// zero-copy when possible.
///
/// # Supported Types
///
/// - Integers: i8, i16, i32, i64, u8, u16, u32, u64
/// - Floats: f32, f64
///
/// # Example
///
/// ```ignore
/// let decoder = FlatDecoder::new(PType::I32);
/// let data = vec![1i32, 2, 3, 4, 5];
/// let bytes: &[u8] = bytemuck::cast_slice(&data);
/// let decoded = decoder.decode(bytes, 5)?;
/// ```
pub struct FlatDecoder {
    /// The primitive type of the values.
    ptype: PType,
}

impl FlatDecoder {
    /// Create a new flat decoder for the given primitive type.
    ///
    /// # Arguments
    ///
    /// * `ptype` - The primitive type of values to decode (e.g., `PType::I32`)
    pub fn new(ptype: PType) -> Self {
        Self { ptype }
    }

    /// Get the number of bytes per element for this decoder's type.
    #[inline]
    pub fn bytes_per_element(&self) -> usize {
        self.ptype.byte_width()
    }
}

impl LanceDecoder for FlatDecoder {
    fn decode(&self, buffers: &[&[u8]], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("Flat decoder: expected 1 buffer, got 0");
        }
        let data = buffers[0];

        let expected_len = num_values as usize * self.bytes_per_element();
        if data.len() < expected_len {
            vortex_bail!(
                "Flat decoder: expected {} bytes for {} values of {:?}, got {}",
                expected_len,
                num_values,
                self.ptype,
                data.len()
            );
        }

        // Create a ByteBuffer from the data slice
        // This will copy the data since we're creating from a slice
        let buffer = ByteBuffer::copy_from(&data[..expected_len]);

        // Create a PrimitiveArray wrapping the buffer
        let array = PrimitiveArray::from_byte_buffer(buffer, self.ptype, Validity::NonNullable);

        Ok(DecodedData::Array(array.into_array()))
    }

    /// Zero-copy decode using ByteBuffer slicing.
    ///
    /// This avoids copying the buffer data by using `slice_unaligned()` to
    /// create a view into the original buffer.
    fn decode_buffers(&self, buffers: &[ByteBuffer], num_values: u64) -> VortexResult<DecodedData> {
        if buffers.is_empty() {
            vortex_bail!("Flat decoder: expected 1 buffer, got 0");
        }
        let buffer = &buffers[0];

        let expected_len = num_values as usize * self.bytes_per_element();
        if buffer.len() < expected_len {
            vortex_bail!(
                "Flat decoder: expected {} bytes for {} values of {:?}, got {}",
                expected_len,
                num_values,
                self.ptype,
                buffer.len()
            );
        }

        // Zero-copy: slice the buffer without copying
        let sliced = buffer.slice_unaligned(..expected_len);

        // Create a PrimitiveArray wrapping the sliced buffer (no copy)
        let array = PrimitiveArray::from_byte_buffer(sliced, self.ptype, Validity::NonNullable);

        Ok(DecodedData::Array(array.into_array()))
    }
}

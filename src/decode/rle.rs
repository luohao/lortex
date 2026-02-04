//! RLE (Run-Length Encoding) decoder.
//!
//! Lance's RLE encoding stores runs of repeated values efficiently by storing
//! each unique value once along with its run length.
//!
//! # Encoding Layout
//!
//! Lance stores RLE as two buffers:
//! ```text
//! [values: num_runs * value_size bytes]
//! [lengths: num_runs bytes (u8)]
//! ```
//!
//! Long runs (> 255) are split into multiple runs of at most 255.
//!
//! # Transformation
//!
//! Vortex `RunEndArray` uses cumulative ends instead of lengths:
//! - Lance: lengths = [3, 2, 4]
//! - Vortex: ends = [3, 5, 9]
//!
//! This decoder performs that transformation.

use vortex::array::arrays::PrimitiveArray;
use vortex::array::validity::Validity;
use vortex::array::IntoArray;
use vortex::buffer::ByteBuffer;
use vortex::dtype::PType;
use vortex::encodings::runend::RunEndArray;
use vortex::error::{vortex_bail, VortexResult};

use crate::decode::{DecodedData, LanceDecoder};

/// Decoder for Lance's RLE encoding.
///
/// This decoder converts Lance's (values, lengths) representation into
/// Vortex's `RunEndArray` (values, cumulative_ends) representation.
///
/// # Example
///
/// ```ignore
/// let decoder = RleDecoder::new(PType::I32);
/// let decoded = decoder.decode(&encoded_bytes, num_runs)?;
/// // Returns RunEndArray
/// ```
pub struct RleDecoder {
    /// The primitive type of the values.
    value_ptype: PType,
}

impl RleDecoder {
    /// Create a new RLE decoder for the given value type.
    ///
    /// # Arguments
    ///
    /// * `value_ptype` - The primitive type of the run values
    pub fn new(value_ptype: PType) -> Self {
        Self { value_ptype }
    }

    /// Get the byte width of values.
    #[inline]
    pub fn value_byte_width(&self) -> usize {
        self.value_ptype.byte_width()
    }
}

impl LanceDecoder for RleDecoder {
    fn decode(&self, buffers: &[&[u8]], _num_values: u64) -> VortexResult<DecodedData> {
        // Note: _num_values is the number of OUTPUT values after RLE expansion.
        // We compute num_runs from the buffer sizes instead, like Lance does.

        if buffers.is_empty() {
            vortex_bail!("RLE decoder: expected at least 1 buffer, got 0");
        }

        // Support two modes:
        // 1. Two buffers: [values], [lengths]
        // 2. One buffer: [values | lengths_with_padding] (combined format)
        let (values_data, lengths_data): (&[u8], &[u8]) = if buffers.len() >= 2 {
            // Multi-buffer mode
            (buffers[0], buffers[1])
        } else {
            // Single combined buffer mode
            // RLE format: [values (num_runs * value_bytes)] [lengths (with possible padding)]
            // Lance may pad the lengths portion to alignment.
            // To find the split point, we solve for num_runs where:
            //   values_bytes = num_runs * value_byte_width
            //   values_bytes + lengths_portion <= total
            //   lengths_portion >= num_runs (at least 1 byte per run)
            // This gives: num_runs * (value_byte_width + 1) <= total
            //            num_runs <= total / (value_byte_width + 1)
            let data = buffers[0];
            if data.is_empty() {
                (&[] as &[u8], &[] as &[u8])
            } else {
                let bytes_per_run_min = self.value_byte_width() + 1;
                let num_runs = data.len() / bytes_per_run_min;
                if num_runs == 0 {
                    vortex_bail!(
                        "RLE decoder: buffer too small for even 1 run: {} bytes, need at least {}",
                        data.len(),
                        bytes_per_run_min
                    );
                }
                let value_bytes = num_runs * self.value_byte_width();
                // Lengths portion is whatever's left (may include padding)
                data.split_at(value_bytes)
            }
        };

        if values_data.is_empty() && lengths_data.is_empty() {
            // Return empty RunEndArray
            let ends = PrimitiveArray::from_byte_buffer(
                ByteBuffer::empty(),
                PType::U64,
                Validity::NonNullable,
            );
            let values = PrimitiveArray::from_byte_buffer(
                ByteBuffer::empty(),
                self.value_ptype,
                Validity::NonNullable,
            );
            let array = RunEndArray::try_new(ends.into_array(), values.into_array())?;
            return Ok(DecodedData::Array(array.into_array()));
        }

        // Compute num_runs from buffer sizes (like Lance does)
        let num_runs = values_data.len() / self.value_byte_width();

        if lengths_data.len() < num_runs {
            vortex_bail!(
                "RLE decoder: lengths buffer too small: expected {}, got {}",
                num_runs,
                lengths_data.len()
            );
        }

        // Create values array
        let values_buffer = ByteBuffer::copy_from(values_data);
        let values_array = PrimitiveArray::from_byte_buffer(
            values_buffer,
            self.value_ptype,
            Validity::NonNullable,
        );

        // Convert lengths (u8) to cumulative ends (u64)
        let mut ends: Vec<u64> = Vec::with_capacity(num_runs);
        let mut cumulative: u64 = 0;

        for &length in &lengths_data[..num_runs] {
            cumulative += length as u64;
            ends.push(cumulative);
        }

        // Validate that the total expanded length matches expected num_values
        // (when num_values is non-zero, since it represents the output count)
        if _num_values > 0 && cumulative != _num_values {
            vortex_bail!(
                "RLE decoder: expanded length {} doesn't match expected num_values {}, data may be corrupted or truncated",
                cumulative,
                _num_values
            );
        }

        // Create ends array
        let ends_buffer = ByteBuffer::copy_from(bytemuck::cast_slice(&ends));
        let ends_array =
            PrimitiveArray::from_byte_buffer(ends_buffer, PType::U64, Validity::NonNullable);

        // Create RunEndArray
        let array = RunEndArray::try_new(ends_array.into_array(), values_array.into_array())?;

        Ok(DecodedData::Array(array.into_array()))
    }

    fn num_buffers(&self) -> usize {
        2 // values + lengths (though we also support combined single-buffer mode)
    }
}

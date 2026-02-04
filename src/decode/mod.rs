//! Lance decoders that convert Lance-encoded pages into Vortex arrays.

mod bitmap;
mod bitpacking;
mod bytestreamsplit;
mod data;
mod flat;
mod fsst;
mod general;
mod miniblock;
mod rle;
mod variable;

pub use bitmap::BitmapDecoder;
pub use bitpacking::BitpackingDecoder;
pub use bytestreamsplit::ByteStreamSplitDecoder;
pub use data::DecodedData;
pub use flat::FlatDecoder;
pub use fsst::{decompress_fsst_buffers, FsstDecoder, FsstOffsetWidth};
pub use general::GeneralDecoder;
pub use miniblock::{parse_page_header, MiniBlockChunkMeta, MiniBlockDecoder, MiniBlockPageMeta};
pub use rle::RleDecoder;
pub use variable::{FlatVariableDecoder, VariableDecoder, VariableWidth};

use vortex::buffer::ByteBuffer;
use vortex::error::VortexResult;

/// Trait for Lance page decoders.
pub trait LanceDecoder: Send + Sync {
    /// Decode page buffers into a Vortex array.
    fn decode(&self, buffers: &[&[u8]], num_values: u64) -> VortexResult<DecodedData>;

    /// Decode with zero-copy ByteBuffer support.
    fn decode_buffers(&self, buffers: &[ByteBuffer], num_values: u64) -> VortexResult<DecodedData> {
        // Default: convert to slices and use the regular decode
        let slices: Vec<&[u8]> = buffers.iter().map(|b| b.as_ref()).collect();
        self.decode(&slices, num_values)
    }

    /// Number of buffers this decoder expects.
    fn num_buffers(&self) -> usize {
        1 // Default for single-buffer encodings
    }

    /// Take specific indices from the encoded data.
    fn take_indices(
        &self,
        buffers: &[ByteBuffer],
        num_values: u64,
        indices: &[u64],
    ) -> VortexResult<vortex::array::ArrayRef> {
        // Default: full decode then take
        let decoded = self.decode_buffers(buffers, num_values)?;
        let array = decoded.into_array();

        // Use Vortex's take operation
        use vortex::array::IntoArray;
        let indices_array =
            vortex::array::arrays::PrimitiveArray::from_iter(indices.iter().copied());
        vortex::compute::take(&array, &indices_array.into_array())
    }

    /// Decode a single chunk from the encoded data.
    ///
    /// This is used for two-phase I/O where individual chunks are read separately.
    /// The chunk_index is needed because some encodings (like bitpacking) have
    /// inter-chunk markers that need to be skipped for non-first chunks.
    ///
    /// # Arguments
    /// * `buffer` - The chunk's data buffer
    /// * `num_values` - Number of values in this chunk
    /// * `chunk_index` - The index of this chunk within the page (0-based)
    fn decode_single_chunk(
        &self,
        buffer: &ByteBuffer,
        num_values: u64,
        _chunk_index: usize,
    ) -> VortexResult<DecodedData> {
        // Default: just decode as a single buffer (works for encodings without inter-chunk markers)
        self.decode_buffers(&[buffer.clone()], num_values)
    }

    /// Take indices from a single chunk.
    ///
    /// This combines decode_single_chunk with take for efficiency.
    fn take_from_single_chunk(
        &self,
        buffer: &ByteBuffer,
        num_values: u64,
        _chunk_index: usize,
        indices: &[u64],
    ) -> VortexResult<vortex::array::ArrayRef> {
        // Default: decode chunk then take (uses decode_buffers which ignores chunk_index)
        let decoded = self.decode_buffers(&[buffer.clone()], num_values)?;
        let array = decoded.into_array();

        use vortex::array::IntoArray;
        let indices_array =
            vortex::array::arrays::PrimitiveArray::from_iter(indices.iter().copied());
        vortex::compute::take(&array, &indices_array.into_array())
    }
}

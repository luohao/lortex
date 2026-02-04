//! Decoded data types returned by Lance decoders.

use vortex::array::ArrayRef;
use vortex::buffer::ByteBuffer;

/// The result of decoding a Lance page.
///
/// Decoders can return either a complete array or intermediate data
/// that will be further processed by a structural decoder.
#[derive(Debug)]
pub enum DecodedData {
    /// A complete Vortex array (for leaf decoders).
    ///
    /// Examples:
    /// - `FlatDecoder` returns `PrimitiveArray`
    /// - `BitpackingDecoder` returns `ChunkedArray` of `BitPackedArray`
    /// - `VariableDecoder` returns `VarBinArray`
    Array(ArrayRef),

    /// Raw bytes for intermediate processing.
    ///
    /// Used when a decoder needs to pass data to another decoder
    /// without fully materializing an array.
    Buffer(ByteBuffer),

    /// Typed buffer of u32 values (e.g., offsets).
    ///
    /// Used for intermediate offset data that will be combined
    /// with a values buffer to form a VarBinArray.
    Offsets32(Vec<u32>),

    /// Typed buffer of u64 values (e.g., large offsets).
    Offsets64(Vec<u64>),
}

impl DecodedData {
    /// Unwrap this as an array, panicking if it's not an array.
    #[inline]
    pub fn into_array(self) -> ArrayRef {
        match self {
            DecodedData::Array(arr) => arr,
            _ => panic!("Expected DecodedData::Array, got {:?}", self.variant_name()),
        }
    }

    /// Try to get this as an array, returning None if it's not.
    #[inline]
    pub fn as_array(&self) -> Option<&ArrayRef> {
        match self {
            DecodedData::Array(arr) => Some(arr),
            _ => None,
        }
    }

    /// Unwrap this as a buffer, panicking if it's not a buffer.
    #[inline]
    pub fn into_buffer(self) -> ByteBuffer {
        match self {
            DecodedData::Buffer(buf) => buf,
            _ => panic!(
                "Expected DecodedData::Buffer, got {:?}",
                self.variant_name()
            ),
        }
    }

    /// Try to get this as a buffer, returning None if it's not.
    #[inline]
    pub fn as_buffer(&self) -> Option<&ByteBuffer> {
        match self {
            DecodedData::Buffer(buf) => Some(buf),
            _ => None,
        }
    }

    /// Get the variant name for debug purposes.
    fn variant_name(&self) -> &'static str {
        match self {
            DecodedData::Array(_) => "Array",
            DecodedData::Buffer(_) => "Buffer",
            DecodedData::Offsets32(_) => "Offsets32",
            DecodedData::Offsets64(_) => "Offsets64",
        }
    }
}

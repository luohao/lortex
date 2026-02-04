//! File-level roundtrip tests for Lance files.
//!
//! These tests verify that data written to Lance V2.1 files using Lance's FileWriter
//! can be correctly read back using Lortex, matching the original data exactly.
//!
//! This exercises the full pipeline including:
//! - File format parsing (footer, CMO table, GBO table, schema)
//! - Column metadata decoding
//! - Page decoding with various Lance encodings
//!
//! # Encoding Coverage by Data Type
//!
//! | Data Type  | Expected Lance Encoding      | Notes                                |
//! |------------|------------------------------|--------------------------------------|
//! | Int32      | Bitpacking or Flat           | Small values → bitpacking            |
//! | Int64      | Bitpacking or Flat           | Similar to Int32                     |
//! | Float32    | ByteStreamSplit              | Best for floating point              |
//! | Float64    | ByteStreamSplit              | Best for floating point              |
//! | Utf8       | Variable (BinaryMiniBlock)   | May use FSST for repetitive strings  |
//! | Boolean    | Flat (bitmap)                | Packed bits                          |
//! | Timestamp  | Bitpacking or Flat           | Stored as Int64                      |

use arrow_array::{
    BinaryArray, BooleanArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array,
    Int8Array, RecordBatch, StringArray, TimestampMicrosecondArray, UInt16Array, UInt32Array,
    UInt64Array, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use lance_encoding::version::LanceFileVersion;
use lance_file::writer::{FileWriter, FileWriterOptions};
use lance_io::object_store::ObjectStore;
use lortex::open::LortexOpenOptions;
use object_store::path::Path;
use std::sync::Arc;
use vortex::array::{Array as VortexArray, Canonical};
use vortex::dtype::{DType, Nullability, PType};
use vortex::error::VortexResult;
use vortex::session::VortexSession;

// =============================================================================
// Helper Functions for Writing Lance Files
// =============================================================================

/// Write a RecordBatch to a Lance V2.1 file.
async fn write_lance_file(path: &std::path::Path, batch: &RecordBatch) -> anyhow::Result<()> {
    let object_store = ObjectStore::local();
    let lance_path = Path::from(path.to_str().unwrap());
    let writer = object_store.create(&lance_path).await?;

    let lance_schema = lance_core::datatypes::Schema::try_from(batch.schema().as_ref())?;
    let options = FileWriterOptions {
        format_version: Some(LanceFileVersion::V2_1),
        ..Default::default()
    };

    let mut file_writer = FileWriter::try_new(writer, lance_schema, options)?;
    file_writer.write_batch(batch).await?;
    file_writer.finish().await?;

    Ok(())
}

// =============================================================================
// Helper Functions for Extracting Values from Vortex Arrays
// =============================================================================

fn extract_i32_values(array: &vortex::array::ArrayRef) -> Vec<i32> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            // The decoder returns U32, but we need to reinterpret as I32
            // Since they have the same bit representation, this is safe
            let bytes = prim.byte_buffer();
            bytemuck::cast_slice(bytes.as_ref()).to_vec()
        }
        other => panic!(
            "Expected Primitive for i32, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_i64_values(array: &vortex::array::ArrayRef) -> Vec<i64> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            // The decoder returns U64, but we need to reinterpret as I64
            let bytes = prim.byte_buffer();
            bytemuck::cast_slice(bytes.as_ref()).to_vec()
        }
        other => panic!(
            "Expected Primitive for i64, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_f32_values(array: &vortex::array::ArrayRef) -> Vec<f32> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            let bytes = prim.byte_buffer();
            bytemuck::cast_slice(bytes.as_ref()).to_vec()
        }
        other => panic!(
            "Expected Primitive for f32, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_f64_values(array: &vortex::array::ArrayRef) -> Vec<f64> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            let bytes = prim.byte_buffer();
            bytemuck::cast_slice(bytes.as_ref()).to_vec()
        }
        other => panic!(
            "Expected Primitive for f64, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_bool_values(array: &vortex::array::ArrayRef) -> Vec<bool> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Bool(bool_arr) => {
            let mut result = Vec::with_capacity(bool_arr.len());
            for i in 0..bool_arr.len() {
                result.push(bool_arr.bit_buffer().value(i));
            }
            result
        }
        other => panic!(
            "Expected Bool for boolean, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_strings(array: &vortex::array::ArrayRef) -> Vec<String> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::VarBinView(view) => {
            let mut result = Vec::new();
            for i in 0..view.len() {
                let bytes = view.bytes_at(i);
                let s = String::from_utf8(bytes.to_vec()).expect("Invalid UTF-8");
                result.push(s);
            }
            result
        }
        other => panic!(
            "Expected VarBinView for strings, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_binary(array: &vortex::array::ArrayRef) -> Vec<Vec<u8>> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::VarBinView(view) => {
            let mut result = Vec::new();
            for i in 0..view.len() {
                result.push(view.bytes_at(i).to_vec());
            }
            result
        }
        other => panic!(
            "Expected VarBinView for binary, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_i8_values(array: &vortex::array::ArrayRef) -> Vec<i8> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            let bytes = prim.byte_buffer();
            bytemuck::cast_slice(bytes.as_ref()).to_vec()
        }
        other => panic!(
            "Expected Primitive for i8, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_i16_values(array: &vortex::array::ArrayRef) -> Vec<i16> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            let bytes = prim.byte_buffer();
            bytemuck::cast_slice(bytes.as_ref()).to_vec()
        }
        other => panic!(
            "Expected Primitive for i16, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_u8_values(array: &vortex::array::ArrayRef) -> Vec<u8> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => prim.byte_buffer().as_ref().to_vec(),
        other => panic!(
            "Expected Primitive for u8, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_u16_values(array: &vortex::array::ArrayRef) -> Vec<u16> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            let bytes = prim.byte_buffer();
            bytemuck::cast_slice(bytes.as_ref()).to_vec()
        }
        other => panic!(
            "Expected Primitive for u16, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_u32_values(array: &vortex::array::ArrayRef) -> Vec<u32> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            let bytes = prim.byte_buffer();
            bytemuck::cast_slice(bytes.as_ref()).to_vec()
        }
        other => panic!(
            "Expected Primitive for u32, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

fn extract_u64_values(array: &vortex::array::ArrayRef) -> Vec<u64> {
    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            let bytes = prim.byte_buffer();
            bytemuck::cast_slice(bytes.as_ref()).to_vec()
        }
        other => panic!(
            "Expected Primitive for u64, got {:?}",
            other.as_ref().encoding_id()
        ),
    }
}

// =============================================================================
// Int32 Roundtrip Tests (exercises Bitpacking encoding)
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_int32_small_values() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("int32_small.lance");

    // Small values that should use minimal bits in bitpacking
    let original: Vec<i32> = (0..1000).map(|i| (i % 16) as i32).collect();
    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    // Read back with Lortex
    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    assert_eq!(file.num_columns(), 1);
    assert_eq!(file.num_rows(), 1000);

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), 1000);
    let decoded = extract_i32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_int32_full_range() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("int32_full.lance");

    // Full range values including negatives, min, max
    let original: Vec<i32> = (0..500)
        .map(|i| match i % 5 {
            0 => i as i32 * 1000,
            1 => -(i as i32) * 1000,
            2 => i32::MAX - i as i32,
            3 => i32::MIN + i as i32,
            _ => 0,
        })
        .collect();

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_i32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Int64 Roundtrip Tests
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_int64() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("int64.lance");

    let original: Vec<i64> = (0..500)
        .map(|i| match i % 4 {
            0 => i as i64 * 1_000_000_000,
            1 => -(i as i64) * 1_000_000_000,
            2 => i64::MAX / 2 - i as i64,
            _ => i as i64,
        })
        .collect();

    let array = Int64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int64,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_i64_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Other Integer Types (Int8, Int16, UInt8, UInt16, UInt32, UInt64)
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_int8() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("int8.lance");

    let original: Vec<i8> = (0..256).map(|i| (i as i16 - 128) as i8).collect();

    let array = Int8Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I8, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_i8_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_int16() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("int16.lance");

    let original: Vec<i16> = (0..500)
        .map(|i| match i % 4 {
            0 => (i % 100) as i16 * 100,
            1 => -((i % 100) as i16) * 100,
            2 => i16::MAX - (i % 100) as i16,
            _ => i16::MIN + (i % 100) as i16,
        })
        .collect();

    let array = Int16Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int16,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I16, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_i16_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_uint8() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("uint8.lance");

    let original: Vec<u8> = (0..=255).collect();

    let array = UInt8Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::UInt8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_u8_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_uint16() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("uint16.lance");

    let original: Vec<u16> = (0..500)
        .map(|i| match i % 3 {
            0 => i as u16 * 100,
            1 => u16::MAX - i as u16,
            _ => i as u16,
        })
        .collect();

    let array = UInt16Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::UInt16,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::U16, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_u16_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_uint32() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("uint32.lance");

    let original: Vec<u32> = (0..500)
        .map(|i| match i % 3 {
            0 => i as u32 * 1000,
            1 => u32::MAX - i as u32,
            _ => i as u32,
        })
        .collect();

    let array = UInt32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::UInt32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::U32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_u32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_uint64() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("uint64.lance");

    let original: Vec<u64> = (0..500)
        .map(|i| match i % 3 {
            0 => i as u64 * 1_000_000_000,
            1 => u64::MAX - i as u64,
            _ => i as u64,
        })
        .collect();

    let array = UInt64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::UInt64,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_u64_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Float32 Roundtrip Tests (exercises ByteStreamSplit encoding)
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_float32() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("float32.lance");

    let original: Vec<f32> = (0..500)
        .map(|i| match i % 6 {
            0 => i as f32 * 1.5,
            1 => -(i as f32) * 0.25,
            2 => std::f32::consts::PI * i as f32,
            3 => 0.0,
            4 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        })
        .collect();

    let array = Float32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Float32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::F32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_f32_values(&result);
    assert_eq!(decoded.len(), original.len());
    for (a, b) in decoded.iter().zip(original.iter()) {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        assert_eq!(a, b, "Mismatch at float32 value");
    }

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_float32_sequential() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("float32_seq.lance");

    // Sequential values that benefit from ByteStreamSplit encoding
    let original: Vec<f32> = (0..1000).map(|i| i as f32 * 0.001).collect();

    let array = Float32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Float32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::F32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_f32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Float64 Roundtrip Tests (exercises ByteStreamSplit encoding)
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_float64() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("float64.lance");

    let original: Vec<f64> = (0..500)
        .map(|i| match i % 5 {
            0 => i as f64 * std::f64::consts::E,
            1 => -(i as f64) * std::f64::consts::PI,
            2 => 1e100 / (i as f64 + 1.0),
            3 => 1e-100 * i as f64,
            _ => 0.0,
        })
        .collect();

    let array = Float64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Float64,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_f64_values(&result);
    assert_eq!(decoded.len(), original.len());
    for (a, b) in decoded.iter().zip(original.iter()) {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        assert_eq!(a, b, "Mismatch at float64 value");
    }

    Ok(())
}

// =============================================================================
// String/Utf8 Roundtrip Tests (exercises Variable/BinaryMiniBlock encoding)
// String tests for Variable encoding (UTF-8 strings).
// Most tests pass; some edge cases (dictionary encoding, FSST with large data)
// are still being worked on.
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_strings() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings.lance");

    let original: Vec<&str> = vec![
        "hello",
        "world",
        "test",
        "lance",
        "vortex",
        "roundtrip",
        "encoding",
        "file",
    ];

    let array = StringArray::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_strings(&result);
    let expected: Vec<String> = original.iter().map(|s| s.to_string()).collect();
    assert_eq!(decoded, expected);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_repetitive() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_rep.lance");

    // Repetitive strings that may trigger FSST encoding
    let patterns = ["apple", "banana", "cherry", "date"];
    let original: Vec<String> = (0..200)
        .map(|i| patterns[i % patterns.len()].to_string())
        .collect();

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_unicode() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_unicode.lance");

    let original: Vec<&str> = vec![
        "hello",
        "世界",
        "🦀",
        "café",
        "日本語",
        "Привет",
        "مرحبا",
        "🎉🎊🎁",
    ];

    let array = StringArray::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_strings(&result);
    let expected: Vec<String> = original.iter().map(|s| s.to_string()).collect();
    assert_eq!(decoded, expected);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_empty() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_empty.lance");

    let original: Vec<&str> = vec!["", "a", "", "bc", "", "def", ""];

    let array = StringArray::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_strings(&result);
    let expected: Vec<String> = original.iter().map(|s| s.to_string()).collect();
    assert_eq!(decoded, expected);

    Ok(())
}

// =============================================================================
// Boolean Roundtrip Tests
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_boolean() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("boolean.lance");

    let original: Vec<bool> = (0..500).map(|i| i % 3 == 0).collect();

    let array = BooleanArray::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Boolean,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Bool(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_bool_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_boolean_all_true() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("boolean_true.lance");

    let original: Vec<bool> = vec![true; 100];

    let array = BooleanArray::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Boolean,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Bool(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_bool_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_boolean_all_false() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("boolean_false.lance");

    let original: Vec<bool> = vec![false; 100];

    let array = BooleanArray::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Boolean,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Bool(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_bool_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Timestamp Roundtrip Tests (stored as Int64, uses similar encoding)
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_timestamp() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("timestamp.lance");

    // Timestamps as microseconds since epoch
    let base_timestamp: i64 = 1704067200_000_000; // 2024-01-01 00:00:00 UTC in microseconds
    let original: Vec<i64> = (0..500)
        .map(|i| base_timestamp + i as i64 * 1_000_000) // Each row is 1 second apart
        .collect();

    let array = TimestampMicrosecondArray::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Timestamp(TimeUnit::Microsecond, None),
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    // Timestamps are stored as i64 internally
    let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_i64_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Multi-Column Roundtrip Tests
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_multi_column() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("multi_column.lance");

    let num_rows = 100;

    // Create multiple columns of different types
    let int32_values: Vec<i32> = (0..num_rows).map(|i| i as i32 * 10).collect();
    let float32_values: Vec<f32> = (0..num_rows).map(|i| i as f32 * 1.5).collect();
    let string_values: Vec<String> = (0..num_rows).map(|i| format!("row_{}", i)).collect();
    let bool_values: Vec<bool> = (0..num_rows).map(|i| i % 2 == 0).collect();

    let int32_array = Int32Array::from(int32_values.clone());
    let float32_array = Float32Array::from(float32_values.clone());
    let string_array =
        StringArray::from(string_values.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let bool_array = BooleanArray::from(bool_values.clone());

    let schema = Arc::new(Schema::new(vec![
        Field::new("int_col", DataType::Int32, false),
        Field::new("float_col", DataType::Float32, false),
        Field::new("string_col", DataType::Utf8, false),
        Field::new("bool_col", DataType::Boolean, false),
    ]));

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(int32_array),
            Arc::new(float32_array),
            Arc::new(string_array),
            Arc::new(bool_array),
        ],
    )
    .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    assert_eq!(file.num_columns(), 4);
    assert_eq!(file.num_rows(), num_rows as u64);

    // Verify each column
    let int_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let int_result = file.read_column(0, int_dtype).await?;
    assert_eq!(extract_i32_values(&int_result), int32_values);

    let float_dtype = DType::Primitive(PType::F32, Nullability::NonNullable);
    let float_result = file.read_column(1, float_dtype).await?;
    assert_eq!(extract_f32_values(&float_result), float32_values);

    let string_dtype = DType::Utf8(Nullability::NonNullable);
    let string_result = file.read_column(2, string_dtype).await?;
    assert_eq!(extract_strings(&string_result), string_values);

    let bool_dtype = DType::Bool(Nullability::NonNullable);
    let bool_result = file.read_column(3, bool_dtype).await?;
    assert_eq!(extract_bool_values(&bool_result), bool_values);

    Ok(())
}

// =============================================================================
// Large Data Roundtrip Tests (multiple pages)
// NOTE: Large data tests are ignored due to multi-page decoding issues.
// The data after the first page boundary is not decoded correctly.
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_large_int32() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("large_int32.lance");

    // Large enough to span multiple pages (Lance default page size is ~64KB)
    let num_rows = 100_000;
    let original: Vec<i32> = (0..num_rows).map(|i| i as i32).collect();

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), num_rows);
    let decoded = extract_i32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_large_float64() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("large_float64.lance");

    let num_rows = 50_000;
    let original: Vec<f64> = (0..num_rows).map(|i| i as f64 * 0.123456789).collect();

    let array = Float64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Float64,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), num_rows);
    let decoded = extract_f64_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_large_strings() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("large_strings.lance");

    let num_rows = 10_000;
    let original: Vec<String> = (0..num_rows)
        .map(|i| format!("string_value_{:06}", i))
        .collect();

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), num_rows);
    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Special Float Values Tests
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_float32_special_values() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("float32_special.lance");

    // Test all special float values
    let original: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::EPSILON,
        1e-38, // Near minimum positive
        1e38,  // Near maximum
    ];

    let array = Float32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Float32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::F32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_f32_values(&result);
    assert_eq!(decoded.len(), original.len());

    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        if a.is_nan() && b.is_nan() {
            continue; // Both NaN is correct
        }
        assert!(
            a.to_bits() == b.to_bits(),
            "Mismatch at index {}: got {} (bits: {:08x}), expected {} (bits: {:08x})",
            i,
            a,
            a.to_bits(),
            b,
            b.to_bits()
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_float64_special_values() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("float64_special.lance");

    let original: Vec<f64> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MIN,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::EPSILON,
        1e-308, // Near minimum positive
        1e308,  // Near maximum
    ];

    let array = Float64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Float64,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_f64_values(&result);
    assert_eq!(decoded.len(), original.len());

    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        assert!(
            a.to_bits() == b.to_bits(),
            "Mismatch at index {}: got {} (bits: {:016x}), expected {} (bits: {:016x})",
            i,
            a,
            a.to_bits(),
            b,
            b.to_bits()
        );
    }

    Ok(())
}

// =============================================================================
// Edge Cases
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_single_row() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("single_row.lance");

    let original: Vec<i32> = vec![42];

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    assert_eq!(file.num_rows(), 1);

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_i32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_all_same_value() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("same_value.lance");

    // All same value - good for RLE encoding
    let original: Vec<i32> = vec![12345; 1000];

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_i32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_varied_length_strings() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("varied_strings.lance");

    // Create strings of varied lengths that stay within MiniBlock limits
    let original: Vec<String> = vec![
        "".to_string(),
        "a".to_string(),
        "ab".to_string(),
        "abc".to_string(),
        "a".repeat(10),
        "b".repeat(50),
        "c".repeat(100),
        "d".repeat(200),
        "prefix_".to_string() + &"x".repeat(100) + "_suffix",
        "unicode_日本語_emoji_🦀".to_string(),
    ];

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_strings(&result);
    assert_eq!(decoded.len(), original.len());
    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        assert_eq!(
            a,
            b,
            "Mismatch at index {}: '{}' vs '{}'",
            i,
            if a.len() > 20 {
                format!("{}...(len={})", &a[..20], a.len())
            } else {
                a.clone()
            },
            if b.len() > 20 {
                format!("{}...(len={})", &b[..20], b.len())
            } else {
                b.clone()
            }
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_long_strings() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("long_strings.lance");

    // Create strings of various lengths including very long ones
    // Note: Lance switches to FullZipLayout for strings > ~1KB
    let original: Vec<String> = vec![
        "short".to_string(),
        "a".repeat(100),
        "b".repeat(500),
        "c".repeat(1000),
        "d".repeat(2000),
        "mixed_content_".to_string() + &"x".repeat(1000),
        "".to_string(), // empty
        "final".to_string(),
    ];

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_strings(&result);
    assert_eq!(decoded.len(), original.len());
    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        assert_eq!(
            a,
            b,
            "Mismatch at index {}: lengths {} vs {}",
            i,
            a.len(),
            b.len()
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_single_empty_string() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("single_empty.lance");

    let original: Vec<&str> = vec![""];

    let array = StringArray::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_strings(&result);
    let expected: Vec<String> = original.iter().map(|s| s.to_string()).collect();
    assert_eq!(decoded, expected);

    Ok(())
}

// =============================================================================
// FullZip Encoding Tests (large values trigger FullZip instead of MiniBlock)
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_fullzip_long_strings() -> VortexResult<()> {
    // This test explicitly targets FullZip encoding by using strings > 1KB
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_strings.lance");

    // Create strings that are definitely > 1KB to trigger FullZip
    let original: Vec<String> = (0..10)
        .map(|i| format!("long_string_{}_", i) + &"x".repeat(2000))
        .collect();

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_strings(&result);
    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        assert_eq!(a.len(), b.len(), "Length mismatch at index {}", i);
        assert_eq!(a, b, "Content mismatch at index {}", i);
    }

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_fullzip_mixed_length_strings() -> VortexResult<()> {
    // Mix of short and long strings - some may use MiniBlock, some FullZip
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_mixed.lance");

    let original: Vec<String> = vec![
        "short".to_string(),
        "x".repeat(500),
        "medium_length_string".to_string(),
        "y".repeat(1500), // > 1KB, should trigger FullZip
        "another_short".to_string(),
        "z".repeat(2500), // Definitely FullZip
    ];

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Binary Data Tests (non-UTF8)
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_binary() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("binary.lance");

    // Binary data with various byte patterns including non-UTF8
    let original: Vec<Vec<u8>> = vec![
        vec![0x00, 0x01, 0x02, 0x03],
        vec![0xff, 0xfe, 0xfd],
        vec![0x80, 0x81, 0x82, 0x83, 0x84], // Invalid UTF-8
        vec![],                             // Empty
        vec![0x00],                         // Single null byte
        (0..255).collect(),                 // All byte values
    ];

    let array = BinaryArray::from(original.iter().map(|v| v.as_slice()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Binary,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Binary(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    let decoded = extract_binary(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Chunk Boundary Tests (Lance uses ~1024 values per chunk)
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_exact_chunk_boundary() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("chunk_boundary.lance");

    // Exactly 1024 values (one full chunk)
    let original: Vec<i32> = (0..1024).map(|i| i as i32).collect();

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), 1024);
    let decoded = extract_i32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_across_chunk_boundary() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("across_chunk.lance");

    // 1025 values (one full chunk + 1)
    let original: Vec<i32> = (0..1025).map(|i| i as i32).collect();

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), 1025);
    let decoded = extract_i32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_multiple_chunks() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("multi_chunk.lance");

    // 3072 values (exactly 3 full chunks)
    let original: Vec<i32> = (0..3072).map(|i| i as i32).collect();

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), 3072);
    let decoded = extract_i32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// Empty Data Tests
// =============================================================================

#[tokio::test]
async fn test_file_roundtrip_empty_batch() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("empty.lance");

    // Empty array
    let original: Vec<i32> = vec![];

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    assert_eq!(file.num_rows(), 0);

    Ok(())
}

// Debug test to find the threshold where string decoding breaks
#[tokio::test]
async fn test_file_roundtrip_strings_2048() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_2048.lance");

    let num_rows = 2048;
    let original: Vec<String> = (0..num_rows)
        .map(|i| format!("string_value_{:06}", i))
        .collect();

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), num_rows);
    let decoded = extract_strings(&result);
    
    // Check specific indices around chunk boundary
    for i in [0, 1, 1022, 1023, 1024, 1025, 2046, 2047] {
        assert_eq!(decoded[i], original[i], "Mismatch at index {}", i);
    }
    
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_1024() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_1024.lance");

    let num_rows = 1024;
    let original: Vec<String> = (0..num_rows)
        .map(|i| format!("string_value_{:06}", i))
        .collect();

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), num_rows);
    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_1025() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_1025.lance");

    let num_rows = 1025;
    let original: Vec<String> = (0..num_rows)
        .map(|i| format!("string_value_{:06}", i))
        .collect();

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "values",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), num_rows);
    let decoded = extract_strings(&result);
    
    // Check specific indices
    for i in [0, 1, 1022, 1023, 1024] {
        assert_eq!(decoded[i], original[i], "Mismatch at index {}", i);
    }
    
    assert_eq!(decoded, original);

    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_1500() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_1500.lance");

    let num_rows = 1500;
    let original: Vec<String> = (0..num_rows)
        .map(|i| format!("string_value_{:06}", i))
        .collect();

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Utf8, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), num_rows);
    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);
    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_1100() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_1100.lance");

    let num_rows = 1100;
    let original: Vec<String> = (0..num_rows).map(|i| format!("string_value_{:06}", i)).collect();

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Utf8, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch).await.map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), num_rows);
    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);
    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_1200() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_1200.lance");
    let num_rows = 1200;
    let original: Vec<String> = (0..num_rows).map(|i| format!("string_value_{:06}", i)).collect();
    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Utf8, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).map_err(|e| vortex::error::vortex_err!("{}", e))?;
    write_lance_file(&path, &batch).await.map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;
    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;
    assert_eq!(result.len(), num_rows);
    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);
    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_1300() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_1300.lance");
    let num_rows = 1300;
    let original: Vec<String> = (0..num_rows).map(|i| format!("string_value_{:06}", i)).collect();
    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Utf8, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).map_err(|e| vortex::error::vortex_err!("{}", e))?;
    write_lance_file(&path, &batch).await.map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;
    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;
    assert_eq!(result.len(), num_rows);
    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);
    Ok(())
}

#[tokio::test]
async fn test_file_roundtrip_strings_1400() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("strings_1400.lance");
    let num_rows = 1400;
    let original: Vec<String> = (0..num_rows).map(|i| format!("string_value_{:06}", i)).collect();
    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Utf8, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).map_err(|e| vortex::error::vortex_err!("{}", e))?;
    write_lance_file(&path, &batch).await.map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;
    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;
    assert_eq!(result.len(), num_rows);
    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);
    Ok(())
}

#[tokio::test]
async fn test_debug_encoding_detection() -> VortexResult<()> {
    use lortex::format::PageEncoding;
    
    for num_rows in [100, 1000, 1400, 1500, 2000, 10000] {
        let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
        let path = temp_dir.path().join(format!("strings_{}.lance", num_rows));
        
        let original: Vec<String> = (0..num_rows).map(|i| format!("string_value_{:06}", i)).collect();
        let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
        let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Utf8, false)]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).map_err(|e| vortex::error::vortex_err!("{}", e))?;
        write_lance_file(&path, &batch).await.map_err(|e| vortex::error::vortex_err!("{}", e))?;
        
        let session = VortexSession::empty();
        let file = LortexOpenOptions::new(session).open(&path).await?;
        let col_info = file.column_info(0).await?;
        
        println!("\n{} rows:", num_rows);
        println!("  Pages: {}", col_info.pages.len());
        for (i, page) in col_info.pages.iter().enumerate() {
            let enc_type = match &page.encoding {
                PageEncoding::MiniBlock(_) => "MiniBlock",
                PageEncoding::FullZip(_) => "FullZip",
                PageEncoding::AllNull(_) => "AllNull",
                PageEncoding::Blob(_) => "Blob",
                PageEncoding::Constant(_) => "Constant",
            };
            println!("  Page {}: {} rows, encoding={}", i, page.num_rows, enc_type);
        }
    }
    
    Ok(())
}

#[tokio::test]
async fn test_debug_miniblock_compression() -> VortexResult<()> {
    use lortex::format::PageEncoding;
    use lortex::proto::encodings::compressive_encoding::Compression;
    
    for num_rows in [100, 1000, 1400, 1500, 2000] {
        let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
        let path = temp_dir.path().join(format!("strings_{}.lance", num_rows));
        
        let original: Vec<String> = (0..num_rows).map(|i| format!("string_value_{:06}", i)).collect();
        let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
        let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Utf8, false)]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).map_err(|e| vortex::error::vortex_err!("{}", e))?;
        write_lance_file(&path, &batch).await.map_err(|e| vortex::error::vortex_err!("{}", e))?;
        
        let session = VortexSession::empty();
        let file = LortexOpenOptions::new(session).open(&path).await?;
        let col_info = file.column_info(0).await?;
        
        println!("\n{} rows:", num_rows);
        for (i, page) in col_info.pages.iter().enumerate() {
            if let PageEncoding::MiniBlock(mb) = &page.encoding {
                let comp = mb.value_compression.as_ref().map(|c| {
                    match c.compression.as_ref() {
                        Some(Compression::Flat(_)) => "Flat",
                        Some(Compression::Variable(_)) => "Variable",
                        Some(Compression::Fsst(_)) => "FSST",
                        Some(Compression::InlineBitpacking(_)) => "InlineBitpacking",
                        Some(Compression::Rle(_)) => "RLE",
                        Some(Compression::General(_)) => "General",
                        Some(Compression::Constant(_)) => "Constant",
                        Some(Compression::Dictionary(_)) => "Dictionary",
                        Some(Compression::ByteStreamSplit(_)) => "ByteStreamSplit",
                        None => "None",
                        _ => "Other",
                    }
                }).unwrap_or("no value_compression");
                println!("  Page {}: {} rows, compression={}, dict_items={}, buffers={}", 
                    i, page.num_rows, comp, mb.num_dictionary_items, mb.num_buffers);
                println!("    buffer_offsets: {:?}", page.buffer_offsets);
                println!("    buffer_sizes: {:?}", page.buffer_sizes);
            }
        }
    }
    
    Ok(())
}

#[tokio::test]
async fn test_debug_large_strings_comparison() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("debug_large_strings.lance");

    let num_rows = 10_000;
    let original: Vec<String> = (0..num_rows)
        .map(|i| format!("string_value_{:06}", i))
        .collect();

    let array = StringArray::from(original.iter().map(|s| s.as_str()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Utf8, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)]).map_err(|e| vortex::error::vortex_err!("{}", e))?;
    write_lance_file(&path, &batch).await.map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;
    let dtype = DType::Utf8(Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    println!("Result len: {}, Expected len: {}", result.len(), num_rows);
    
    let decoded = extract_strings(&result);
    println!("Decoded len: {}, Original len: {}", decoded.len(), original.len());
    
    // Find first mismatch
    for i in 0..decoded.len().min(original.len()) {
        if decoded[i] != original[i] {
            println!("First mismatch at index {}: decoded='{}', expected='{}'", i, decoded[i], original[i]);
            break;
        }
    }
    
    // Check specific chunk boundaries
    for idx in [0, 1023, 1024, 1025, 2047, 2048, 2049, 9998, 9999] {
        if idx < decoded.len() && idx < original.len() {
            if decoded[idx] != original[idx] {
                println!("Mismatch at {}: decoded='{}', expected='{}'", idx, decoded[idx], original[idx]);
            } else {
                println!("OK at {}: '{}'", idx, decoded[idx]);
            }
        }
    }
    
    Ok(())
}

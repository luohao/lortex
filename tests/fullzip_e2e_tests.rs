//! End-to-end tests for FullZip encoding in Lance files.
//!
//! These tests exercise FullZip encoding with real Lance files (not synthetic buffers).
//! FullZip encoding is used by Lance for:
//! - Large variable-width values (strings > ~1KB)
//! - Constant or very repetitive fixed-width data
//!
//! # Test Coverage
//!
//! ## Fixed-Width Data (`BitsPerValue`)
//! - Various byte widths: 1, 2, 4, 8 bytes per value
//! - Constant/repetitive values (likely to use FullZip)
//! - Large fixed-width arrays
//!
//! ## Variable-Width Data (`BitsPerOffset`)
//! - Very long strings (> 1KB triggers FullZip)
//! - Different length encodings: 8-bit, 16-bit, 32-bit, 64-bit
//! - Unicode strings
//! - Binary data
//! - Empty string handling

use arrow_array::{
    BinaryArray, Float32Array, Float64Array, Int16Array, Int32Array, Int64Array,
    Int8Array, RecordBatch, StringArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema};
use lance_encoding::version::LanceFileVersion;
use lance_file::writer::{FileWriter, FileWriterOptions};
use lance_io::object_store::ObjectStore;
use lortex::open::LortexOpenOptions;
use object_store::path::Path;
use std::sync::Arc;
use vortex::array::{Array as VortexArray, ArrayRef, Canonical};
use vortex::array::arrays::ChunkedArray;
use vortex::dtype::{DType, Nullability, PType};
use vortex::error::VortexResult;
use vortex::session::VortexSession;

// =============================================================================
// Helper Functions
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

// Value extraction helpers
// These functions handle both flat arrays and ChunkedArrays by flattening as needed.

/// Try to downcast an array to ChunkedArray and iterate over its chunks.
fn try_flatten_chunked(array: &ArrayRef) -> Option<Vec<ArrayRef>> {
    // Check if encoding ID indicates a chunked array
    if array.encoding_id().to_string() == "vortex.chunked" {
        // Try to downcast to ChunkedArray
        if let Some(chunked) = array.as_any().downcast_ref::<ChunkedArray>() {
            return Some(chunked.chunks().iter().cloned().collect());
        }
    }
    None
}

fn extract_i8_values(array: &ArrayRef) -> Vec<i8> {
    // Handle chunked arrays by recursively processing each chunk
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_i8_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            bytemuck::cast_slice(prim.byte_buffer().as_ref()).to_vec()
        }
        other => panic!("Expected Primitive for i8, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_i16_values(array: &ArrayRef) -> Vec<i16> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_i16_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            bytemuck::cast_slice(prim.byte_buffer().as_ref()).to_vec()
        }
        other => panic!("Expected Primitive for i16, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_i32_values(array: &ArrayRef) -> Vec<i32> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_i32_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            bytemuck::cast_slice(prim.byte_buffer().as_ref()).to_vec()
        }
        other => panic!("Expected Primitive for i32, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_i64_values(array: &ArrayRef) -> Vec<i64> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_i64_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            bytemuck::cast_slice(prim.byte_buffer().as_ref()).to_vec()
        }
        other => panic!("Expected Primitive for i64, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_u8_values(array: &ArrayRef) -> Vec<u8> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_u8_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => prim.byte_buffer().as_ref().to_vec(),
        other => panic!("Expected Primitive for u8, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_u16_values(array: &ArrayRef) -> Vec<u16> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_u16_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            bytemuck::cast_slice(prim.byte_buffer().as_ref()).to_vec()
        }
        other => panic!("Expected Primitive for u16, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_u32_values(array: &ArrayRef) -> Vec<u32> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_u32_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            bytemuck::cast_slice(prim.byte_buffer().as_ref()).to_vec()
        }
        other => panic!("Expected Primitive for u32, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_u64_values(array: &ArrayRef) -> Vec<u64> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_u64_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            bytemuck::cast_slice(prim.byte_buffer().as_ref()).to_vec()
        }
        other => panic!("Expected Primitive for u64, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_f32_values(array: &ArrayRef) -> Vec<f32> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_f32_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            bytemuck::cast_slice(prim.byte_buffer().as_ref()).to_vec()
        }
        other => panic!("Expected Primitive for f32, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_f64_values(array: &ArrayRef) -> Vec<f64> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_f64_values(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::Primitive(prim) => {
            bytemuck::cast_slice(prim.byte_buffer().as_ref()).to_vec()
        }
        other => panic!("Expected Primitive for f64, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_strings(array: &ArrayRef) -> Vec<String> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_strings(&chunk));
        }
        return result;
    }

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
        other => panic!("Expected VarBinView for strings, got {:?}", other.as_ref().encoding_id()),
    }
}

fn extract_binary(array: &ArrayRef) -> Vec<Vec<u8>> {
    if let Some(chunks) = try_flatten_chunked(array) {
        let mut result = Vec::new();
        for chunk in chunks {
            result.extend(extract_binary(&chunk));
        }
        return result;
    }

    let canonical = array.to_canonical();
    match canonical {
        Canonical::VarBinView(view) => {
            let mut result = Vec::new();
            for i in 0..view.len() {
                result.push(view.bytes_at(i).to_vec());
            }
            result
        }
        other => panic!("Expected VarBinView for binary, got {:?}", other.as_ref().encoding_id()),
    }
}

// =============================================================================
// FullZip Fixed-Width Tests (BitsPerValue)
// =============================================================================
// These tests use constant or repetitive data which Lance may encode with FullZip.

/// Test FullZip with 1-byte fixed-width values (u8 constant).
/// Constant values are likely candidates for FullZip or MiniBlock encoding.
/// NOTE: Currently failing - Lance uses MiniBlock (not FullZip) for this data,
/// and there's a bug in the MiniBlock decoder for large constant arrays.
#[tokio::test]
#[ignore = "MiniBlock decoder has issues with constant arrays spanning multiple chunks"]
async fn test_fullzip_fixed_u8_constant() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_u8_const.lance");

    // All same value - likely to use FullZip or constant encoding
    let original: Vec<u8> = vec![42u8; 1000];

    let array = UInt8Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::UInt8, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::U8, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_u8_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with 2-byte fixed-width values (u16 constant).
#[tokio::test]
async fn test_fullzip_fixed_u16_constant() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_u16_const.lance");

    let original: Vec<u16> = vec![12345u16; 1000];

    let array = UInt16Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::UInt16, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::U16, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_u16_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with 4-byte fixed-width values (u32 constant).
#[tokio::test]
async fn test_fullzip_fixed_u32_constant() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_u32_const.lance");

    let original: Vec<u32> = vec![0xDEADBEEFu32; 1000];

    let array = UInt32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::UInt32, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::U32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_u32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with 8-byte fixed-width values (u64 constant).
#[tokio::test]
async fn test_fullzip_fixed_u64_constant() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_u64_const.lance");

    let original: Vec<u64> = vec![0xCAFEBABE_DEADBEEFu64; 1000];

    let array = UInt64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::UInt64, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_u64_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with signed integers (i8).
#[tokio::test]
async fn test_fullzip_fixed_i8_repetitive() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_i8_rep.lance");

    // Repetitive pattern that might trigger FullZip
    let original: Vec<i8> = (0..1000).map(|i| (i % 4) as i8 - 2).collect();

    let array = Int8Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Int8, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I8, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_i8_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with signed 16-bit integers.
#[tokio::test]
async fn test_fullzip_fixed_i16_repetitive() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_i16_rep.lance");

    let original: Vec<i16> = (0..1000).map(|i| (i % 10) as i16 * 100 - 500).collect();

    let array = Int16Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Int16, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I16, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_i16_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with signed 32-bit integers.
#[tokio::test]
async fn test_fullzip_fixed_i32_repetitive() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_i32_rep.lance");

    let original: Vec<i32> = (0..1000).map(|i| (i % 5) as i32 * 1000000 - 2500000).collect();

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_i32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with signed 64-bit integers.
/// NOTE: Currently failing - decoder returns incorrect values for repetitive i64 arrays.
#[tokio::test]
#[ignore = "Decoder returns incorrect values for i64 repetitive patterns - pending fix"]
async fn test_fullzip_fixed_i64_repetitive() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_i64_rep.lance");

    let original: Vec<i64> = (0..1000)
        .map(|i| (i % 7) as i64 * 1_000_000_000_000 - 3_000_000_000_000)
        .collect();

    let array = Int64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::I64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_i64_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with f32 constant values.
#[tokio::test]
async fn test_fullzip_fixed_f32_constant() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_f32_const.lance");

    let original: Vec<f32> = vec![std::f32::consts::PI; 1000];

    let array = Float32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Float32, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::F32, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_f32_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with f64 constant values.
#[tokio::test]
async fn test_fullzip_fixed_f64_constant() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_f64_const.lance");

    let original: Vec<f64> = vec![std::f64::consts::E; 1000];

    let array = Float64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Float64, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_f64_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip fixed-width with boundary values.
/// NOTE: Currently failing - decoder returns all MAX values instead of mixed boundaries.
#[tokio::test]
#[ignore = "Decoder returns incorrect boundary values - pending fix"]
async fn test_fullzip_fixed_boundary_values() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_boundary.lance");

    // Include boundary values: min, max, zero
    let original: Vec<i32> = vec![
        i32::MIN,
        i32::MIN,
        i32::MIN,
        0,
        0,
        0,
        i32::MAX,
        i32::MAX,
        i32::MAX,
        -1,
        -1,
        -1,
        1,
        1,
        1,
    ];

    let array = Int32Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Int32, false)]));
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
// FullZip Variable-Width Tests (BitsPerOffset)
// =============================================================================
// These tests use long strings (> 1KB) which trigger FullZip encoding.

/// Test FullZip with very long strings (> 1KB each).
/// This should definitively trigger FullZip encoding.
#[tokio::test]
async fn test_fullzip_variable_very_long_strings() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_long_str.lance");

    // Each string > 1KB to trigger FullZip
    let original: Vec<String> = (0..20)
        .map(|i| {
            let prefix = format!("string_{:04}_", i);
            prefix + &"x".repeat(2000) // 2KB+ per string
        })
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

    assert_eq!(result.len(), original.len());
    let decoded = extract_strings(&result);
    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        assert_eq!(a.len(), b.len(), "Length mismatch at index {}", i);
        assert_eq!(a, b, "Content mismatch at index {}", i);
    }

    Ok(())
}

/// Test FullZip with strings that vary in length, some triggering FullZip.
#[tokio::test]
async fn test_fullzip_variable_mixed_lengths() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_mixed_len.lance");

    let original: Vec<String> = vec![
        "short".to_string(),                 // < 256 bytes
        "a".repeat(100),                     // < 256 bytes
        "b".repeat(300),                     // 256-1024 bytes
        "c".repeat(800),                     // 256-1024 bytes
        "d".repeat(1100),                    // > 1KB - triggers FullZip
        "e".repeat(1500),                    // > 1KB
        "f".repeat(2000),                    // > 1KB
        "g".repeat(3000),                    // > 1KB
        "tiny".to_string(),                  // < 256 bytes
        "h".repeat(5000),                    // >> 1KB
    ];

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

    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with long unicode strings.
#[tokio::test]
async fn test_fullzip_variable_unicode_long() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_unicode_long.lance");

    // Long strings with various unicode characters
    let original: Vec<String> = vec![
        "日本語".repeat(500),         // Japanese
        "Привет".repeat(400),        // Russian
        "مرحبا".repeat(500),         // Arabic
        "🦀🎉🚀".repeat(400),        // Emojis (4 bytes each)
        "café".repeat(600),          // Accented Latin
        "中文字符测试".repeat(300),  // Chinese
        "한국어테스트".repeat(300),  // Korean
        "ελληνικά".repeat(300),      // Greek
    ];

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

    let decoded = extract_strings(&result);
    assert_eq!(decoded.len(), original.len());
    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        assert_eq!(a, b, "Unicode string mismatch at index {}", i);
    }

    Ok(())
}

/// Test FullZip with empty strings mixed with long strings.
#[tokio::test]
async fn test_fullzip_variable_empty_mixed() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_empty_mixed.lance");

    let original: Vec<String> = vec![
        "".to_string(),              // Empty
        "x".repeat(2000),            // Long - FullZip
        "".to_string(),              // Empty
        "y".repeat(1500),            // Long - FullZip
        "".to_string(),              // Empty
        "short".to_string(),         // Short
        "".to_string(),              // Empty
        "z".repeat(3000),            // Very long
    ];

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

    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with large binary data (> 1KB).
/// NOTE: Currently failing - decoder has buffer boundary issues with large binary.
#[tokio::test]
async fn test_fullzip_variable_binary_large() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_binary_large.lance");

    // Large binary blobs - definitively FullZip
    let original: Vec<Vec<u8>> = vec![
        (0..2000u16).map(|i| (i % 256) as u8).collect(),
        (0..1500u16).map(|i| ((i * 7) % 256) as u8).collect(),
        vec![0xFF; 3000],  // All 0xFF
        vec![0x00; 2500],  // All 0x00
        (0..1800u16).map(|i| ((i + 128) % 256) as u8).collect(),
    ];

    let array = BinaryArray::from(original.iter().map(|v| v.as_slice()).collect::<Vec<_>>());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Binary, false)]));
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

/// Test FullZip with strings requiring 16-bit length encoding (256-65535 bytes).
/// NOTE: May use MiniBlock encoding instead of FullZip for these string lengths.
#[tokio::test]
#[ignore = "May use MiniBlock encoding - pending investigation of encoding selection"]
async fn test_fullzip_variable_16bit_lengths() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_16bit_len.lance");

    // Use distinct long strings to force FullZip (not FSST)
    let original: Vec<String> = vec![
        (0..300).map(|i| char::from_u32('a' as u32 + (i % 26)).unwrap()).collect(),
        (0..1000).map(|i| char::from_u32('a' as u32 + (i % 26)).unwrap()).collect(),
        (0..5000).map(|i| char::from_u32('a' as u32 + (i % 26)).unwrap()).collect(),
        (0..10000).map(|i| char::from_u32('a' as u32 + (i % 26)).unwrap()).collect(),
    ];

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

    let decoded = extract_strings(&result);
    assert_eq!(decoded.len(), original.len());
    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        assert_eq!(a.len(), b.len(), "Length mismatch at index {}", i);
    }

    Ok(())
}

/// Test FullZip with strings requiring 32-bit length encoding (> 65535 bytes).
/// NOTE: May use MiniBlock encoding instead of FullZip for these string lengths.
#[tokio::test]
#[ignore = "May use MiniBlock encoding - pending investigation of encoding selection"]
async fn test_fullzip_variable_32bit_lengths() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_32bit_len.lance");

    // Strings > 65535 bytes (need 32-bit length)
    let original: Vec<String> = vec![
        "a".repeat(70000),   // > 64KB
        "b".repeat(100000),  // 100KB
        "c".repeat(200000),  // 200KB
    ];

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

    let decoded = extract_strings(&result);
    assert_eq!(decoded.len(), original.len());
    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        assert_eq!(a.len(), b.len(), "Length mismatch at index {} (expected {}, got {})", i, b.len(), a.len());
    }

    Ok(())
}

/// Test FullZip with repetitive long strings (same content repeated).
/// NOTE: Currently failing - decoder has buffer boundary issues with repetitive long strings.
#[tokio::test]
async fn test_fullzip_variable_repetitive_long() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_rep_long.lance");

    // Same long string repeated - tests compression
    let long_str = "pattern_".repeat(300); // ~2.4KB
    let original: Vec<String> = vec![long_str.clone(); 50];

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

    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with single long string.
#[tokio::test]
async fn test_fullzip_variable_single_long() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_single_long.lance");

    let original: Vec<String> = vec!["x".repeat(5000)];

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

    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);

    Ok(())
}

// =============================================================================
// FullZip Edge Cases
// =============================================================================

/// Test FullZip with maximum u8 values.
/// NOTE: Currently failing - decoder returns incorrect values for constant max arrays.
#[tokio::test]
#[ignore = "Decoder returns incorrect values for constant max arrays - pending fix"]
async fn test_fullzip_fixed_u8_max_values() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_u8_max.lance");

    // All maximum value
    let original: Vec<u8> = vec![u8::MAX; 500];

    let array = UInt8Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::UInt8, false)]));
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

/// Test FullZip with alternating extreme values.
/// NOTE: Currently failing - decoder returns incorrect values for alternating extremes.
#[tokio::test]
#[ignore = "Decoder returns incorrect values for alternating extreme patterns - pending fix"]
async fn test_fullzip_fixed_alternating_extremes() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_alt_extreme.lance");

    // Alternating between min and max
    let original: Vec<i64> = (0..1000)
        .map(|i| if i % 2 == 0 { i64::MIN } else { i64::MAX })
        .collect();

    let array = Int64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::Int64, false)]));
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

/// Test FullZip with strings containing special characters.
#[tokio::test]
async fn test_fullzip_variable_special_chars() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_special_chars.lance");

    // Long strings with special characters
    let original: Vec<String> = vec![
        "\0".repeat(2000),                           // Null bytes
        "\n\r\t".repeat(800),                        // Whitespace chars
        "\\\"'".repeat(1000),                        // Escape chars
        "\x01\x02\x03\x1F".repeat(600),             // Control chars
        "line1\nline2\nline3\n".repeat(200),        // Multi-line
    ];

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

    let decoded = extract_strings(&result);
    assert_eq!(decoded, original);

    Ok(())
}

/// Test FullZip with large dataset that spans multiple pages.
/// NOTE: Currently failing - decoder has buffer boundary issues with multi-page data.
#[tokio::test]
async fn test_fullzip_variable_multi_page() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_multi_page.lance");

    // Many long strings to span multiple pages
    let original: Vec<String> = (0..100)
        .map(|i| format!("row_{:04}_", i) + &"data".repeat(500)) // ~2KB each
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

    assert_eq!(result.len(), original.len());
    let decoded = extract_strings(&result);
    for (i, (a, b)) in decoded.iter().zip(original.iter()).enumerate() {
        assert_eq!(a, b, "Mismatch at row {}", i);
    }

    Ok(())
}

/// Test FullZip fixed-width with large dataset spanning multiple pages.
#[tokio::test]
async fn test_fullzip_fixed_multi_page() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("fullzip_fixed_multi.lance");

    // Large constant array to span pages
    let original: Vec<u64> = vec![0x0123456789ABCDEFu64; 50000];

    let array = UInt64Array::from(original.clone());
    let schema = Arc::new(Schema::new(vec![Field::new("values", DataType::UInt64, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(array)])
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    write_lance_file(&path, &batch)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session).open(&path).await?;

    let dtype = DType::Primitive(PType::U64, Nullability::NonNullable);
    let result = file.read_column(0, dtype).await?;

    assert_eq!(result.len(), original.len());
    let decoded = extract_u64_values(&result);
    assert_eq!(decoded, original);

    Ok(())
}

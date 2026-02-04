//! Comprehensive benchmark comparing Lance, Vortex, and Lortex.
//!
//! This benchmark measures performance across multiple dimensions:
//! - **Full Scan**: Sequential read of entire file
//! - **Random Access**: Row-level `take` operations
//!
//! ## Dataset Types
//!
//! Test individual column types with 1M rows each:
//! - `string`: Dictionary-encoded strings (~100 unique values)
//! - `timestamp`: Timestamp microseconds (i64)
//! - `float`: Float64 values
//! - `int`: Int32 values
//! - `mixed`: All column types combined (9 columns)
//!
//! ## Running
//!
//! ```sh
//! # Benchmark all types
//! cargo run --release --features bench --bin full-bench
//!
//! # Benchmark specific column type
//! cargo run --release --features bench --bin full-bench -- --dtype string
//! cargo run --release --features bench --bin full-bench -- --dtype float
//!
//! # Specific benchmark types
//! cargo run --release --features bench --bin full-bench -- --benchmarks scan
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use futures::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use tokio::fs::File as TokioFile;

// ============================================================================
// CLI Arguments
// ============================================================================

#[derive(Debug, Clone, ValueEnum, PartialEq)]
enum BenchmarkType {
    Scan,
    RandomAccess,
}

#[derive(Debug, Clone, ValueEnum, PartialEq)]
enum Format {
    Lance,
    Vortex,
    Lortex,
}

#[derive(Debug, Clone, ValueEnum, PartialEq, Copy)]
enum DataType {
    Int,
    Float,
    Timestamp,
    StringLowCard,
    StringHighCard,
}


#[derive(Parser, Debug)]
#[command(name = "full-bench")]
#[command(about = "Comprehensive benchmark comparing Lance, Vortex, and Lortex per column type")]
struct Args {
    /// Benchmark types to run (comma-separated)
    #[arg(long, value_delimiter = ',', value_enum, default_values_t = vec![BenchmarkType::Scan, BenchmarkType::RandomAccess])]
    benchmarks: Vec<BenchmarkType>,

    /// Formats to benchmark (comma-separated)
    #[arg(long, value_delimiter = ',', value_enum, default_values_t = vec![Format::Lance, Format::Vortex, Format::Lortex])]
    formats: Vec<Format>,

    /// Data types to benchmark (comma-separated). Default: all types
    #[arg(long, value_delimiter = ',', value_enum, default_values_t = vec![DataType::Int, DataType::Float, DataType::Timestamp, DataType::StringLowCard, DataType::StringHighCard])]
    dtype: Vec<DataType>,

    /// Time limit in seconds for each benchmark target
    #[arg(long, default_value_t = 10)]
    time_limit: u64,

    /// Enable verbose output
    #[arg(short, long)]
    verbose: bool,
}

// ============================================================================
// Constants
// ============================================================================

const NUM_ROWS: i32 = 1_000_000;

// ============================================================================
// Cache Directory
// ============================================================================

fn cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("lortex")
}

// ============================================================================
// Multi-Column Dataset Creation
// ============================================================================

async fn create_multi_column_lance_file() -> Result<PathBuf> {
    use lance::deps::arrow_array::{
        Float64Array, Int32Array, RecordBatch, StringArray, TimestampMicrosecondArray,
    };
    use lance::deps::arrow_schema::{DataType as ArrowDataType, Field, Schema, TimeUnit};
    use lance_encoding::version::LanceFileVersion;
    use lance_file::writer::{FileWriter, FileWriterOptions};
    use lance_io::object_store::ObjectStore;
    use object_store::path::Path as ObjectPath;

    let path = cache_dir().join("multi_column_1m.lance");
    if path.exists() && path.is_file() {
        return Ok(path);
    }

    println!("Creating multi-column Lance v2.1 file (shared by Lance and Lortex)...");

    // Create schema with all column types
    let schema = Schema::new(vec![
        Field::new("int32_col", ArrowDataType::Int32, false),
        Field::new("float64_col", ArrowDataType::Float64, false),
        Field::new(
            "timestamp_col",
            ArrowDataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("string_low_card_col", ArrowDataType::Utf8, false),
        Field::new("string_high_card_col", ArrowDataType::Utf8, false),
    ]);

    // Generate data for all columns
    let int_values: Vec<i32> = (0..NUM_ROWS).map(|i| i % 1000).collect();
    let float_values: Vec<f64> = (0..NUM_ROWS).map(|i| (i as f64) * 0.123 + 0.5).collect();
    let base_time = 1700000000_000_000i64;
    let timestamp_values: Vec<i64> = (0..NUM_ROWS)
        .map(|i| base_time + (i as i64 * 60_000_000))
        .collect();
    let string_low_card_values: Vec<String> = (0..NUM_ROWS)
        .map(|i| format!("value_{:03}", i % 100))
        .collect();
    let string_high_card_values: Vec<String> = (0..NUM_ROWS)
        .map(|i| format!("item_{:06}_data_{}", i, i % 1000))
        .collect();

    let columns: Vec<Arc<dyn lance::deps::arrow_array::Array>> = vec![
        Arc::new(Int32Array::from(int_values)),
        Arc::new(Float64Array::from(float_values)),
        Arc::new(TimestampMicrosecondArray::from(timestamp_values)),
        Arc::new(StringArray::from(string_low_card_values)),
        Arc::new(StringArray::from(string_high_card_values)),
    ];

    let batch = RecordBatch::try_new(Arc::new(schema.clone()), columns)?;

    let lance_schema: lance_core::datatypes::Schema = (&schema).try_into()?;
    let object_store = ObjectStore::local();
    let lance_path = ObjectPath::from(path.to_str().unwrap());
    let writer = object_store.create(&lance_path).await?;

    let options = FileWriterOptions {
        format_version: Some(LanceFileVersion::V2_1),
        ..Default::default()
    };

    let mut file_writer = FileWriter::try_new(writer, lance_schema, options)?;
    file_writer.write_batch(&batch).await?;
    file_writer.finish().await?;

    Ok(path)
}

async fn create_multi_column_vortex_file() -> Result<PathBuf> {
    use ::arrow_array::StructArray as ArrowStructArray;
    use ::arrow_array::{
        Float64Array, Int32Array, RecordBatch, StringArray, TimestampMicrosecondArray,
    };
    use ::arrow_schema::{DataType as ArrowDataType, Field, Schema, TimeUnit};
    use vortex::array::arrow::FromArrowArray;
    use vortex::array::stream::ArrayStreamAdapter;
    use vortex::array::ArrayRef;
    use vortex::dtype::arrow::FromArrowType;
    use vortex::dtype::DType;
    use vortex::file::WriteOptionsSessionExt;
    use vortex::session::VortexSession;
    use vortex::VortexSessionDefault;

    let path = cache_dir().join("multi_column_1m.vortex");
    if path.exists() {
        return Ok(path);
    }

    println!("Creating multi-column Vortex file...");

    // Create schema with all column types
    let schema = Arc::new(Schema::new(vec![
        Field::new("int32_col", ArrowDataType::Int32, false),
        Field::new("float64_col", ArrowDataType::Float64, false),
        Field::new(
            "timestamp_col",
            ArrowDataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("string_low_card_col", ArrowDataType::Utf8, false),
        Field::new("string_high_card_col", ArrowDataType::Utf8, false),
    ]));

    // Generate data for all columns
    let int_values: Vec<i32> = (0..NUM_ROWS).map(|i| i % 1000).collect();
    let float_values: Vec<f64> = (0..NUM_ROWS).map(|i| (i as f64) * 0.123 + 0.5).collect();
    let base_time = 1700000000_000_000i64;
    let timestamp_values: Vec<i64> = (0..NUM_ROWS)
        .map(|i| base_time + (i as i64 * 60_000_000))
        .collect();
    let string_low_card_values: Vec<String> = (0..NUM_ROWS)
        .map(|i| format!("value_{:03}", i % 100))
        .collect();
    let string_high_card_values: Vec<String> = (0..NUM_ROWS)
        .map(|i| format!("item_{:06}_data_{}", i, i % 1000))
        .collect();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(int_values)),
            Arc::new(Float64Array::from(float_values)),
            Arc::new(TimestampMicrosecondArray::from(timestamp_values)),
            Arc::new(StringArray::from(string_low_card_values)),
            Arc::new(StringArray::from(string_high_card_values)),
        ],
    )?;

    let vortex_dtype = DType::from_arrow(schema.as_ref());
    let struct_array: ArrowStructArray = batch.into();
    let vortex_array: ArrayRef = ArrayRef::from_arrow(&struct_array, false);

    let session = VortexSession::default();
    let array_stream =
        ArrayStreamAdapter::new(vortex_dtype, futures::stream::iter(vec![Ok(vortex_array)]));

    let mut file = TokioFile::create(&path).await?;
    session
        .write_options()
        .write(&mut file, array_stream)
        .await
        .context("Failed to write Vortex file")?;

    Ok(path)
}

// Helper to map DataType to column name in multi-column files
fn dtype_to_column_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::Int => "int32_col",
        DataType::Float => "float64_col",
        DataType::Timestamp => "timestamp_col",
        DataType::StringLowCard => "string_low_card_col",
        DataType::StringHighCard => "string_high_card_col",
    }
}

// ============================================================================
// Benchmark Timing Infrastructure
// ============================================================================

#[derive(Debug, Clone)]
struct TimingMeasurement {
    dtype: DataType,
    benchmark: String,
    format: String,
    durations: Vec<Duration>,
}

impl TimingMeasurement {
    fn median(&self) -> Duration {
        let mut sorted = self.durations.clone();
        sorted.sort();
        sorted[sorted.len() / 2]
    }

    fn min(&self) -> Duration {
        *self.durations.iter().min().unwrap()
    }
}

async fn run_timed_benchmark<F, Fut>(
    dtype: DataType,
    benchmark: &str,
    format: &str,
    time_limit: Duration,
    mut f: F,
) -> Result<TimingMeasurement>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<()>>,
{
    let mut durations = Vec::new();
    let start = Instant::now();

    while start.elapsed() < time_limit {
        let iter_start = Instant::now();
        f().await?;
        durations.push(iter_start.elapsed());
    }

    Ok(TimingMeasurement {
        dtype,
        benchmark: benchmark.to_string(),
        format: format.to_string(),
        durations,
    })
}

fn dtype_short_name(dtype: DataType) -> &'static str {
    match dtype {
        DataType::Int => "int32",
        DataType::Float => "float64",
        DataType::Timestamp => "timestamp",
        DataType::StringLowCard => "str-low",
        DataType::StringHighCard => "str-high",
    }
}

fn print_all_results(measurements: &[TimingMeasurement]) {
    if measurements.is_empty() {
        return;
    }

    // Collect unique dtypes and benchmarks in order
    let mut dtypes: Vec<DataType> = Vec::new();
    let mut benchmarks: Vec<String> = Vec::new();
    for m in measurements {
        if !dtypes.contains(&m.dtype) {
            dtypes.push(m.dtype);
        }
        if !benchmarks.contains(&m.benchmark) {
            benchmarks.push(m.benchmark.clone());
        }
    }

    println!();
    println!(
        "{:<12} {:<14} {:<10} {:>12} {:>12} {:>8} {:>18}",
        "Data Type", "Benchmark", "Format", "Median (ms)", "Min (ms)", "Runs", "vs Lance"
    );
    println!("{}", "-".repeat(90));

    for dtype in &dtypes {
        for benchmark in &benchmarks {
            // Get all measurements for this dtype and benchmark
            let filtered: Vec<_> = measurements
                .iter()
                .filter(|m| &m.dtype == dtype && &m.benchmark == benchmark)
                .collect();

            if filtered.is_empty() {
                continue;
            }

            let lance_median = filtered
                .iter()
                .find(|m| m.format == "Lance")
                .map(|m| m.median());

            for (i, m) in filtered.iter().enumerate() {
                let median_ms = m.median().as_secs_f64() * 1000.0;
                let min_ms = m.min().as_secs_f64() * 1000.0;
                let runs = m.durations.len();

                let ratio = lance_median
                    .map(|baseline| {
                        let ratio = m.median().as_secs_f64() / baseline.as_secs_f64();
                        if ratio < 1.0 {
                            format!("{:.2}x faster", 1.0 / ratio)
                        } else if ratio > 1.0 {
                            format!("{:.2}x slower", ratio)
                        } else {
                            "(baseline)".to_string()
                        }
                    })
                    .unwrap_or_else(|| "N/A".to_string());

                // Only print dtype and benchmark on first row of each group
                let dtype_str = if i == 0 {
                    dtype_short_name(*dtype)
                } else {
                    ""
                };
                let benchmark_str = if i == 0 { benchmark.as_str() } else { "" };

                println!(
                    "{:<12} {:<14} {:<10} {:>12.2} {:>12.2} {:>8} {:>18}",
                    dtype_str, benchmark_str, m.format, median_ms, min_ms, runs, ratio
                );
            }
        }
    }
}

// ============================================================================
// Scan Functions
// ============================================================================

async fn scan_lance(path: &Path, column_name: &str) -> Result<(usize, usize)> {
    use lance_core::cache::LanceCache;
    use lance_encoding::decoder::DecoderPlugins;
    use lance_encoding::version::LanceFileVersion;
    use lance_file::reader::{FileReader, FileReaderOptions, ReaderProjection};
    use lance_io::object_store::ObjectStore;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::utils::CachedFileSize;
    use lance_io::ReadBatchParams;
    use object_store::path::Path as ObjectPath;

    let object_store = Arc::new(ObjectStore::local());
    let object_path = ObjectPath::from(path.to_str().unwrap());

    let config = SchedulerConfig::default_for_testing();
    let scan_scheduler = ScanScheduler::new(object_store, config);
    let file_scheduler = scan_scheduler
        .open_file(&object_path, &CachedFileSize::unknown())
        .await?;

    let cache = LanceCache::no_cache();
    let reader = FileReader::try_open(
        file_scheduler,
        None, // No base projection
        Arc::new(DecoderPlugins::default()),
        &cache,
        FileReaderOptions::default(),
    )
    .await?;

    // Create projection for single column
    let projection = ReaderProjection::from_column_names(
        LanceFileVersion::V2_1,
        reader.schema().as_ref(),
        &[column_name],
    )?;

    let stream = reader.read_stream_projected(
        ReadBatchParams::RangeFull,
        1024, // batch_size
        8,    // batch_readahead for fair comparison
        projection,
        lance_encoding::decoder::FilterExpression::no_filter(),
    )?;
    futures::pin_mut!(stream);

    let mut total_rows = 0usize;
    let mut total_bytes = 0usize;
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        total_rows += batch.num_rows();
        total_bytes += batch.get_array_memory_size();
    }

    Ok((total_rows, total_bytes))
}

async fn scan_vortex(path: &Path, column_name: &str) -> Result<(usize, usize)> {
    use ::arrow_array::RecordBatch;
    use ::arrow_schema::{Field, Schema};
    use vortex::array::arrow::IntoArrowArray;
    use vortex::array::expr::col;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::scan::ScanBuilder;
    use vortex::session::VortexSession;
    use vortex::VortexSessionDefault;

    let session = VortexSession::default();
    let file = session.open_options().open(path).await?;

    // Build scan with column projection - use concurrency=8 for fair comparison
    // Use col() to only read the specified column (like Lance does)
    let scan = ScanBuilder::new(session, file.layout_reader()?)
        .with_projection(col(column_name))
        .with_concurrency(8);

    // Use into_array_stream since we're selecting a single column (not a struct)
    let stream = scan.into_array_stream()?;
    futures::pin_mut!(stream);

    let mut total_rows = 0usize;
    let mut total_bytes = 0usize;
    while let Some(array) = stream.next().await {
        let array = array?;
        // Convert to Arrow array
        let arrow_array: Arc<dyn ::arrow_array::Array> = array.into_arrow_preferred()?;
        // Wrap in RecordBatch for fair comparison with Lance
        let field = Field::new(column_name, arrow_array.data_type().clone(), true);
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema, vec![arrow_array])?;
        total_rows += batch.num_rows();
        total_bytes += batch.get_array_memory_size();
    }

    Ok((total_rows, total_bytes))
}

async fn scan_lortex(path: &Path, column_name: &str) -> Result<(usize, usize)> {
    use ::arrow_array::RecordBatch;
    use ::arrow_schema::{Field, Schema};
    use futures::StreamExt;
    use lortex::LortexOpenOptions;
    use vortex::array::arrow::IntoArrowArray;
    use vortex::array::expr::col;
    use vortex::scan::ScanBuilder;
    use vortex::session::VortexSession;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session.clone()).open(path).await?;

    // Use full row reader
    let layout_reader = file.layout_reader().await?;

    // Use Vortex ScanBuilder with concurrency=8 for fair comparison
    // Use col() projection to only read the specified column (expression partitioning)
    let scan = ScanBuilder::new(session.clone(), layout_reader)
        .with_projection(col(column_name))
        .with_concurrency(8);

    // Use into_array_stream since we're selecting a single column (not a struct)
    let stream = scan.into_array_stream()?;
    futures::pin_mut!(stream);

    let mut total_rows = 0usize;
    let mut total_bytes = 0usize;
    while let Some(array) = stream.next().await {
        let array = array?;
        // Convert to Arrow array
        let arrow_array: Arc<dyn ::arrow_array::Array> = array.into_arrow_preferred()?;
        // Wrap in RecordBatch for fair comparison with Lance
        let field = Field::new(column_name, arrow_array.data_type().clone(), true);
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema, vec![arrow_array])?;
        total_rows += batch.num_rows();
        total_bytes += batch.get_array_memory_size();
    }

    Ok((total_rows, total_bytes))
}

// ============================================================================
// Random Access Functions
// ============================================================================

async fn take_lance(path: &Path, column_name: &str, indices: &[u64]) -> Result<usize> {
    use lance::deps::arrow_array::UInt32Array;
    use lance_core::cache::LanceCache;
    use lance_encoding::decoder::DecoderPlugins;
    use lance_encoding::version::LanceFileVersion;
    use lance_file::reader::{FileReader, FileReaderOptions, ReaderProjection};
    use lance_io::object_store::ObjectStore;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::utils::CachedFileSize;
    use lance_io::ReadBatchParams;
    use object_store::path::Path as ObjectPath;

    let object_store = Arc::new(ObjectStore::local());
    let object_path = ObjectPath::from(path.to_str().unwrap());

    let config = SchedulerConfig::default_for_testing();
    let scan_scheduler = ScanScheduler::new(object_store, config);
    let file_scheduler = scan_scheduler
        .open_file(&object_path, &CachedFileSize::unknown())
        .await?;

    let cache = LanceCache::no_cache();
    let reader = FileReader::try_open(
        file_scheduler,
        None,
        Arc::new(DecoderPlugins::default()),
        &cache,
        FileReaderOptions::default(),
    )
    .await?;

    // Create projection for single column
    let projection = ReaderProjection::from_column_names(
        LanceFileVersion::V2_1,
        reader.schema().as_ref(),
        &[column_name],
    )?;

    // Convert u64 indices to u32 for Lance API
    let indices_u32: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
    let indices_array = UInt32Array::from(indices_u32);

    let stream = reader.read_stream_projected(
        ReadBatchParams::Indices(indices_array),
        1024, // batch_size
        8,    // batch_readahead
        projection,
        lance_encoding::decoder::FilterExpression::no_filter(),
    )?;
    futures::pin_mut!(stream);

    let mut total_rows = 0usize;
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        total_rows += batch.num_rows();
    }

    Ok(total_rows)
}

async fn take_vortex(path: &Path, column_name: &str, indices: Vec<u64>) -> Result<usize> {
    use ::arrow_array::RecordBatch;
    use ::arrow_schema::{Field, Schema};
    use vortex::array::arrow::IntoArrowArray;
    use vortex::array::expr::col;
    use vortex::array::stream::ArrayStreamExt;
    use vortex::buffer::Buffer;
    use vortex::file::OpenOptionsSessionExt;
    use vortex::session::VortexSession;
    use vortex::VortexSessionDefault;

    let session = VortexSession::default();
    let file = session.open_options().open(path).await?;

    let valid_indices: Vec<u64> = indices
        .into_iter()
        .filter(|&i| i < file.row_count())
        .collect();

    let buffer: Buffer<u64> = valid_indices.into();
    // Use col(column_name) to only read the specified column (like Lance does)
    let stream = file
        .scan()?
        .with_projection(col(column_name))
        .with_row_indices(buffer)
        .into_array_stream()?;
    let array = stream.read_all().await?;

    // Convert to Arrow and wrap in RecordBatch for fair comparison
    let arrow_array: Arc<dyn ::arrow_array::Array> = array.into_arrow_preferred()?;
    let field = Field::new(column_name, arrow_array.data_type().clone(), true);
    let schema = Arc::new(Schema::new(vec![field]));
    let batch = RecordBatch::try_new(schema, vec![arrow_array])?;

    Ok(batch.num_rows())
}

async fn take_lortex(path: &Path, column_name: &str, indices: Vec<u64>) -> Result<usize> {
    use ::arrow_array::RecordBatch;
    use ::arrow_schema::{Field, Schema};
    use lortex::LortexOpenOptions;
    use vortex::array::arrow::IntoArrowArray;
    use vortex::session::VortexSession;

    let session = VortexSession::empty();
    let file = LortexOpenOptions::new(session.clone()).open(path).await?;

    // Get the schema info for the column
    let schema_info = file
        .schema()
        .ok_or_else(|| anyhow::anyhow!("Schema not available"))?;
    let col_idx = *schema_info
        .field_name_to_column
        .get(column_name)
        .ok_or_else(|| anyhow::anyhow!("Column {} not found", column_name))?;
    let dtype = schema_info.column_dtypes[col_idx].clone();

    // Use Lortex's optimized coalesced I/O take for random access
    // This is specifically optimized for Lance's page-based file format
    let array = file.take_column_indices(col_idx, dtype, &indices).await?;

    // Convert to Arrow and wrap in RecordBatch for fair comparison
    let arrow_array: Arc<dyn ::arrow_array::Array> = array.into_arrow_preferred()?;
    let field = Field::new(column_name, arrow_array.data_type().clone(), true);
    let schema = Arc::new(Schema::new(vec![field]));
    let batch = RecordBatch::try_new(schema, vec![arrow_array])?;

    Ok(batch.num_rows())
}

// ============================================================================
// Main
// ============================================================================

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let time_limit = Duration::from_secs(args.time_limit);

    // Ensure cache directory exists
    std::fs::create_dir_all(cache_dir())?;

    println!("===========================================");
    println!("  Lortex Per-Type Benchmark Suite");
    println!("===========================================");
    println!();
    println!("Configuration:");
    println!("  Rows: {} (1M)", NUM_ROWS);
    println!("  Benchmarks: {:?}", args.benchmarks);
    println!("  Formats: {:?}", args.formats);
    println!("  Types: {:?}", args.dtype);
    println!("  Time limit: {} seconds per target", args.time_limit);
    println!();

    // Prepare multi-column datasets upfront - only 2 files total
    println!("Preparing multi-column datasets...");
    println!("  Creating Lance v2.1 file (shared by Lance and Lortex)...");
    let lance_file_path = create_multi_column_lance_file().await?;
    println!("  Creating Vortex file...");
    let vortex_path = create_multi_column_vortex_file().await?;
    println!(
        "  ✓ Created 2 files: {} and {}",
        lance_file_path.display(),
        vortex_path.display()
    );
    println!();

    let mut all_measurements: Vec<TimingMeasurement> = Vec::new();
    let indices: Vec<u64> = vec![10, 11, 12, 13, 100_000, 500_000, 999_999];

    // Calculate total number of benchmark runs for progress
    let total_runs = args.dtype.len() * args.benchmarks.len() * args.formats.len();
    let progress = ProgressBar::new(total_runs as u64);
    progress.set_style(
        ProgressStyle::default_bar()
            .template("{msg} [{bar:40}] {pos}/{len}")
            .unwrap(),
    );

    for dtype in &args.dtype {
        let column_name = dtype_to_column_name(*dtype);

        // Full Scan Benchmark
        if args.benchmarks.contains(&BenchmarkType::Scan) {
            for format in &args.formats {
                let format_name = format!("{:?}", format);
                progress.set_message(format!("{} scan {}", dtype_short_name(*dtype), format_name));

                let measurement = match format {
                    Format::Lance => {
                        let path = lance_file_path.clone();
                        let col = column_name;
                        if args.verbose {
                            let (rows, bytes) = scan_lance(&path, col).await?;
                            println!("  Lance {}: {} rows, {} bytes", dtype_short_name(*dtype), rows, bytes);
                        }
                        run_timed_benchmark(*dtype, "scan", &format_name, time_limit, || {
                            let p = path.clone();
                            async move {
                                scan_lance(&p, col).await?;
                                Ok(())
                            }
                        })
                        .await?
                    }
                    Format::Vortex => {
                        let path = vortex_path.clone();
                        let col = column_name;
                        if args.verbose {
                            let (rows, bytes) = scan_vortex(&path, col).await?;
                            println!("  Vortex {}: {} rows, {} bytes", dtype_short_name(*dtype), rows, bytes);
                        }
                        run_timed_benchmark(*dtype, "scan", &format_name, time_limit, || {
                            let p = path.clone();
                            async move {
                                scan_vortex(&p, col).await?;
                                Ok(())
                            }
                        })
                        .await?
                    }
                    Format::Lortex => {
                        let path = lance_file_path.clone();
                        let col = column_name;
                        match scan_lortex(&path, col).await {
                            Ok((rows, bytes)) => {
                                if args.verbose {
                                    println!("  Lortex {}: {} rows, {} bytes", dtype_short_name(*dtype), rows, bytes);
                                }
                                run_timed_benchmark(*dtype, "scan", &format_name, time_limit, || {
                                    let p = path.clone();
                                    async move {
                                        scan_lortex(&p, col).await?;
                                        Ok(())
                                    }
                                })
                                .await?
                            }
                            Err(e) => {
                                eprintln!("Skipping Lortex scan: {}", e);
                                progress.inc(1);
                                continue;
                            }
                        }
                    }
                };

                all_measurements.push(measurement);
                progress.inc(1);
            }
        }

        // Random Access Benchmark
        if args.benchmarks.contains(&BenchmarkType::RandomAccess) {
            for format in &args.formats {
                let format_name = format!("{:?}", format);
                progress.set_message(format!("{} take {}", dtype_short_name(*dtype), format_name));

                let measurement = match format {
                    Format::Lance => {
                        let path = lance_file_path.clone();
                        let idx = indices.clone();
                        let col = column_name;
                        if args.verbose {
                            let rows = take_lance(&path, col, &idx).await?;
                            println!("  Lance {}: {} rows", dtype_short_name(*dtype), rows);
                        }
                        run_timed_benchmark(*dtype, "random-access", &format_name, time_limit, || {
                            let p = path.clone();
                            let i = idx.clone();
                            async move {
                                take_lance(&p, col, &i).await?;
                                Ok(())
                            }
                        })
                        .await?
                    }
                    Format::Vortex => {
                        let path = vortex_path.clone();
                        let idx = indices.clone();
                        let col = column_name;
                        if args.verbose {
                            let rows = take_vortex(&path, col, idx.clone()).await?;
                            println!("  Vortex {}: {} rows", dtype_short_name(*dtype), rows);
                        }
                        run_timed_benchmark(*dtype, "random-access", &format_name, time_limit, || {
                            let p = path.clone();
                            let i = idx.clone();
                            async move {
                                take_vortex(&p, col, i).await?;
                                Ok(())
                            }
                        })
                        .await?
                    }
                    Format::Lortex => {
                        let path = lance_file_path.clone();
                        let idx = indices.clone();
                        let col = column_name;
                        match take_lortex(&path, col, idx.clone()).await {
                            Ok(rows) => {
                                if args.verbose {
                                    println!("  Lortex {}: {} rows", dtype_short_name(*dtype), rows);
                                }
                                run_timed_benchmark(
                                    *dtype,
                                    "random-access",
                                    &format_name,
                                    time_limit,
                                    || {
                                        let p = path.clone();
                                        let i = idx.clone();
                                        async move {
                                            take_lortex(&p, col, i).await?;
                                            Ok(())
                                        }
                                    },
                                )
                                .await?
                            }
                            Err(e) => {
                                eprintln!("Skipping Lortex random-access: {}", e);
                                progress.inc(1);
                                continue;
                            }
                        }
                    }
                };

                all_measurements.push(measurement);
                progress.inc(1);
            }
        }
    }

    progress.finish_and_clear();

    // Print all results in a single table
    println!("===========================================");
    println!("  Benchmark Results");
    println!("===========================================");
    print_all_results(&all_measurements);

    println!();
    println!("===========================================");
    println!("  Benchmark Complete");
    println!("===========================================");

    Ok(())
}

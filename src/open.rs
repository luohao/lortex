//! Lortex file opening options.
//!
//! This module provides `LortexOpenOptions`, a builder-style API for opening
//! Lance files that mirrors the Vortex `VortexOpenOptions` API.
//!
//! # Example
//!
//! ```ignore
//! use lortex::LortexOpenOptions;
//! use vortex::session::VortexSession;
//!
//! // Simple opening
//! let file = LortexOpenOptions::new(session)
//!     .open("path/to/file.lance")
//!     .await?;
//!
//! // With configuration
//! let file = LortexOpenOptions::new(session)
//!     .with_file_size(file_size)
//!     .with_io_concurrency(8)
//!     .open(reader)
//!     .await?;
//! ```

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use vortex::dtype::DType;
use vortex::error::{vortex_err, VortexResult};
use vortex::buffer::ByteBuffer;
use bytes::Bytes;
use memmap2::Mmap;
use vortex::io::file::FileRead;
use vortex::io::runtime::Handle;
use vortex::io::VortexReadAt;
use vortex::metrics::VortexMetrics;
use vortex::session::VortexSession;

use crate::LanceFile;

/// Builder for opening Lance files.
///
/// This provides a fluent API for configuring how Lance files are opened,
/// similar to Vortex's `VortexOpenOptions`.
///
/// # Example
///
/// ```ignore
/// use lortex::LortexOpenOptions;
/// use vortex::session::VortexSession;
///
/// let file = LortexOpenOptions::new(session)
///     .with_initial_read_size(8192)
///     .with_io_concurrency(8)
///     .open("data.lance")
///     .await?;
/// ```
#[derive(Clone)]
pub struct LortexOpenOptions {
    /// Vortex session for array deserialization context
    session: VortexSession,
    /// Known file size (skips size discovery I/O)
    file_size: Option<u64>,
    /// Data type of the file contents (required for files without embedded schema)
    dtype: Option<DType>,
    /// Metrics collector
    metrics: VortexMetrics,
    /// I/O concurrency for parallel page reads (default: 8)
    io_concurrency: usize,
}

impl LortexOpenOptions {
    /// Create new open options with the given session.
    ///
    /// # Arguments
    ///
    /// * `session` - The Vortex session to use for array deserialization
    pub fn new(session: VortexSession) -> Self {
        // Default I/O concurrency based on available CPUs, clamped to reasonable range
        let default_io_concurrency = std::thread::available_parallelism()
            .map(|n| n.get().clamp(4, 16))
            .unwrap_or(8);

        Self {
            session,
            file_size: None,
            dtype: None,
            metrics: VortexMetrics::default(),
            io_concurrency: default_io_concurrency,
        }
    }

    /// Provide a known file size to skip size discovery I/O.
    ///
    /// If you already know the file size (e.g., from object store metadata),
    /// providing it here avoids an extra I/O operation.
    pub fn with_file_size(mut self, size: u64) -> Self {
        self.file_size = Some(size);
        self
    }

    /// Specify the data type of the file contents.
    ///
    /// This is required for files that don't have embedded schema information.
    /// For standard Lance files with schema metadata, this is optional.
    /// When provided, schema reading from global buffer 0 is skipped,
    /// further reducing I/O during open.
    pub fn with_dtype(mut self, dtype: DType) -> Self {
        self.dtype = Some(dtype);
        self
    }

    /// Set custom metrics collection.
    pub fn with_metrics(mut self, metrics: VortexMetrics) -> Self {
        self.metrics = metrics;
        self
    }

    /// Set the I/O concurrency level for parallel page reads.
    ///
    /// Higher values allow more concurrent I/O operations, which can improve
    /// throughput on high-latency storage (like cloud object stores).
    ///
    /// Default: Number of available CPUs (clamped to 4-16)
    pub fn with_io_concurrency(mut self, concurrency: usize) -> Self {
        assert!(concurrency > 0, "I/O concurrency must be greater than 0");
        self.io_concurrency = concurrency;
        self
    }

    /// Get the configured I/O concurrency.
    pub fn io_concurrency(&self) -> usize {
        self.io_concurrency
    }

    /// Open a Lance file from a file path.
    ///
    /// This uses Vortex's I/O infrastructure with coalescing and prefetching.
    /// Requires running within a Tokio runtime context.
    ///
    /// Only reads footer, CMO table, GBO table, and schema during open.
    /// Column metadata is loaded on-demand when columns are first accessed.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let file = LortexOpenOptions::new(session)
    ///     .open("data.lance")
    ///     .await?;
    ///
    /// // Column metadata loaded here, not during open
    /// let col = file.column_info(0).await?;
    /// ```
    pub async fn open<P: AsRef<Path>>(self, path: P) -> VortexResult<Arc<LanceFile<FileRead>>> {
        let handle = Handle::find().ok_or_else(|| {
            vortex_err!("No Vortex runtime found. Must be called within a Tokio context.")
        })?;
        let reader = handle.open_read(path.as_ref(), self.metrics.clone())?;
        let local_file = File::open(path.as_ref()).ok().map(Arc::new);
        let local_mmap = local_file.as_ref().and_then(|file| {
            // Safety: mapping a file for read-only access.
            unsafe { Mmap::map(file.as_ref()).ok() }
                .map(Bytes::from_owner)
                .map(ByteBuffer::from)
                .map(Arc::new)
        });
        LanceFile::open_with_options(
            reader,
            self.session,
            self.dtype,
            self.file_size,
            self.io_concurrency,
            local_file,
            local_mmap,
        )
        .await
    }

    /// Open a Lance file from any `VortexReadAt` implementation.
    ///
    /// This is the low-level opening method that works with any reader
    /// implementing the `VortexReadAt` trait.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let file = LortexOpenOptions::new(session)
    ///     .open_read_at(my_reader)
    ///     .await?;
    /// ```
    pub async fn open_read_at<R: VortexReadAt + Clone>(
        self,
        reader: R,
    ) -> VortexResult<Arc<LanceFile<R>>> {
        LanceFile::open_with_options(
            reader,
            self.session,
            self.dtype,
            self.file_size,
            self.io_concurrency,
            None,
            None,
        )
        .await
    }

    /// Open a Lance file from an in-memory buffer.
    ///
    /// This is useful for testing or when the file is already in memory.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let file = LortexOpenOptions::new(session)
    ///     .open_buffer(bytes)
    ///     .await?;
    /// ```
    pub async fn open_buffer<B: Into<vortex::buffer::ByteBuffer>>(
        self,
        buffer: B,
    ) -> VortexResult<Arc<LanceFile<BufferReader>>> {
        let buffer = buffer.into();
        let reader = BufferReader::new(buffer);
        self.open_read_at(reader).await
    }
}

/// A simple buffer-based reader for testing and in-memory files.
#[derive(Clone)]
pub struct BufferReader {
    buffer: Arc<vortex::buffer::ByteBuffer>,
}

impl BufferReader {
    /// Create a new buffer reader.
    pub fn new(buffer: vortex::buffer::ByteBuffer) -> Self {
        Self {
            buffer: Arc::new(buffer),
        }
    }
}

impl VortexReadAt for BufferReader {
    fn read_at(
        &self,
        offset: u64,
        length: usize,
        _alignment: vortex::buffer::Alignment,
    ) -> futures::future::BoxFuture<'static, VortexResult<vortex::buffer::ByteBuffer>> {
        use futures::FutureExt;

        let buffer = self.buffer.clone();
        async move {
            let start = offset as usize;
            let end = start + length;
            if end > buffer.len() {
                return Err(vortex_err!(
                    "Read beyond end of buffer: {} > {}",
                    end,
                    buffer.len()
                ));
            }
            Ok(buffer.slice(start..end))
        }
        .boxed()
    }

    fn size(&self) -> futures::future::BoxFuture<'static, VortexResult<u64>> {
        use futures::FutureExt;

        let len = self.buffer.len() as u64;
        async move { Ok(len) }.boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_open_options_builder() {
        let session = VortexSession::empty();
        let options = LortexOpenOptions::new(session)
            .with_file_size(1000)
            .with_io_concurrency(4);

        assert_eq!(options.file_size, Some(1000));
        assert_eq!(options.io_concurrency, 4);
    }
}

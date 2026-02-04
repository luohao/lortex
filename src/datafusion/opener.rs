//! Lance file opener for DataFusion integration.

use std::sync::Arc;

use datafusion_common::exec_datafusion_err;
use datafusion_common::DataFusionError;
use datafusion_common::Result as DFResult;
use datafusion_datasource::file_stream::FileOpenFuture;
use datafusion_datasource::file_stream::FileOpener;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::TableSchema;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::PhysicalExprRef;
use futures::stream;
use futures::FutureExt;
use futures::StreamExt;
use futures::TryStreamExt;
use object_store::ObjectStore;
use vortex::array::arrow::ArrowArrayExecutor;
use vortex::array::expr::root;
use vortex::error::VortexError;
use vortex::io::file::object_store::ObjectStoreReadSource;
use vortex::io::file::FileRead;
use vortex::io::session::RuntimeSessionExt;
use vortex::metrics::VortexMetrics;
use vortex::scan::ScanBuilder;
use vortex::session::VortexSession;

use crate::LortexOpenOptions;

/// File opener for Lance files via Lortex.
#[derive(Clone)]
pub struct LanceOpener {
    pub session: VortexSession,
    pub object_store: Arc<dyn ObjectStore>,
    pub projection: ProjectionExprs,
    pub filter: Option<PhysicalExprRef>,
    pub table_schema: TableSchema,
    pub batch_size: usize,
    pub limit: Option<usize>,
}

impl FileOpener for LanceOpener {
    fn open(&self, file: PartitionedFile) -> DFResult<FileOpenFuture> {
        let session = self.session.clone();
        let batch_size = self.batch_size;
        let limit = self.limit;
        let object_store = self.object_store.clone();

        Ok(async move {
            // Create the reader using the vortex 0.58 API
            let source =
                ObjectStoreReadSource::new(object_store, file.object_meta.location.clone());
            let handle = session.handle();
            let reader: FileRead = handle
                .open_read(source, VortexMetrics::default())
                .map_err(|e| exec_datafusion_err!("Failed to open file: {e}"))?;

            // Open the Lance file using Lortex
            let lance_file = LortexOpenOptions::new(session.clone())
                .with_file_size(file.object_meta.size)
                .open_read_at(reader)
                .await
                .map_err(|e| exec_datafusion_err!("Failed to open Lance file: {e}"))?;

            // Get the layout reader from the Lance file
            let layout_reader = lance_file
                .layout_reader()
                .await
                .map_err(|e| exec_datafusion_err!("Failed to create layout reader: {e}"))?;

            // Get the file dtype
            let file_dtype = lance_file
                .dtype()
                .ok_or_else(|| exec_datafusion_err!("Lance file has no schema"))?;

            // Calculate the stream schema based on the file dtype
            let stream_schema = Arc::new(file_dtype.to_arrow_schema().map_err(|e| {
                exec_datafusion_err!("Failed to convert dtype to arrow schema: {e}")
            })?);

            // Build the scan with identity projection (read all columns)
            // DataFusion will apply projection and filtering after the scan
            let mut scan_builder =
                ScanBuilder::new(session.clone(), layout_reader).with_projection(root());

            if let Some(limit) = limit {
                scan_builder = scan_builder.with_limit(limit);
            }

            // TODO: Convert DataFusion filter expressions to Vortex expressions
            // and push them down using scan_builder.with_filter()

            let stream = scan_builder
                .map(move |chunk| chunk.execute_record_batch(&stream_schema, &session))
                .into_stream()
                .map_err(|e| exec_datafusion_err!("Failed to create scan stream: {e}"))?
                .map_ok(move |rb| {
                    // Slice the stream into batches respecting datafusion's configured batch size
                    stream::iter(
                        (0..rb.num_rows().div_ceil(batch_size * 2))
                            .flat_map(move |block_idx| {
                                let offset = block_idx * batch_size * 2;

                                if rb.num_rows() - offset < 2 * batch_size {
                                    let length = rb.num_rows() - offset;
                                    [Some(rb.slice(offset, length)), None].into_iter()
                                } else {
                                    let first = rb.slice(offset, batch_size);
                                    let second = rb.slice(offset + batch_size, batch_size);
                                    [Some(first), Some(second)].into_iter()
                                }
                            })
                            .flatten()
                            .map(Ok),
                    )
                })
                .map_err(move |e: VortexError| {
                    DataFusionError::External(Box::new(e.with_context(format!(
                        "Failed to read Lance file: {}",
                        file.object_meta.location
                    ))))
                })
                .try_flatten()
                .boxed();

            Ok(stream)
        }
        .boxed())
    }
}

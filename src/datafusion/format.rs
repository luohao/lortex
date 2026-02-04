//! Lance file format for DataFusion integration.

use std::any::Any;
use std::fmt::Debug;
use std::fmt::Formatter;
use std::sync::Arc;

// Use arrow types from datafusion_common to ensure version compatibility
use async_trait::async_trait;
use datafusion_catalog::Session;
use datafusion_common::arrow::datatypes::Schema;
use datafusion_common::arrow::datatypes::SchemaRef;
use datafusion_common::not_impl_err;
use datafusion_common::parsers::CompressionTypeVariant;
use datafusion_common::stats::Precision;
use datafusion_common::DataFusionError;
use datafusion_common::GetExt;
use datafusion_common::Result as DFResult;
use datafusion_common::Statistics;
use datafusion_common_runtime::SpawnedTask;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_compression_type::FileCompressionType;
use datafusion_datasource::file_format::FileFormat;
use datafusion_datasource::file_format::FileFormatFactory;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::file_sink_config::FileSinkConfig;
use datafusion_datasource::source::DataSourceExec;
use datafusion_datasource::TableSchema;
use datafusion_physical_expr::LexRequirement;
use datafusion_physical_plan::ExecutionPlan;
use futures::stream;
use futures::FutureExt as _;
use futures::StreamExt as _;
use futures::TryStreamExt as _;
use object_store::ObjectMeta;
use object_store::ObjectStore;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::io::file::object_store::ObjectStoreReadSource;
use vortex::io::file::FileRead;
use vortex::io::session::RuntimeSessionExt;
use vortex::metrics::VortexMetrics;
use vortex::session::VortexSession;

use super::source::LanceSource;
use super::source::LANCE_FILE_EXTENSION;
use crate::LortexOpenOptions;

/// Options to configure the [`LanceFormat`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LanceOptions {}

/// Factory to create [`LanceFormat`] instances.
#[derive(Debug)]
pub struct LanceFormatFactory {
    session: VortexSession,
    options: Option<LanceOptions>,
}

impl GetExt for LanceFormatFactory {
    fn get_ext(&self) -> String {
        LANCE_FILE_EXTENSION.to_string()
    }
}

impl LanceFormatFactory {
    /// Creates a new instance with a default [`VortexSession`] and default options.
    pub fn new(session: VortexSession) -> Self {
        Self {
            session,
            options: None,
        }
    }

    /// Creates a new instance with customized session and options.
    pub fn new_with_options(session: VortexSession, options: LanceOptions) -> Self {
        Self {
            session,
            options: Some(options),
        }
    }

    /// Override the default options for this factory.
    pub fn with_options(mut self, options: LanceOptions) -> Self {
        self.options = Some(options);
        self
    }
}

impl FileFormatFactory for LanceFormatFactory {
    #[expect(clippy::disallowed_types, reason = "required by trait signature")]
    fn create(
        &self,
        _state: &dyn Session,
        _format_options: &std::collections::HashMap<String, String>,
    ) -> DFResult<Arc<dyn FileFormat>> {
        let opts = self.options.clone().unwrap_or_default();

        Ok(Arc::new(LanceFormat::new_with_options(
            self.session.clone(),
            opts,
        )))
    }

    fn default(&self) -> Arc<dyn FileFormat> {
        Arc::new(LanceFormat::new(self.session.clone()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Lance implementation of a DataFusion [`FileFormat`].
pub struct LanceFormat {
    session: VortexSession,
    opts: LanceOptions,
}

impl Debug for LanceFormat {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanceFormat")
            .field("opts", &self.opts)
            .finish()
    }
}

impl LanceFormat {
    /// Create a new instance with default options.
    pub fn new(session: VortexSession) -> Self {
        Self::new_with_options(session, LanceOptions::default())
    }

    /// Creates a new instance with configured by a [`LanceOptions`].
    pub fn new_with_options(session: VortexSession, opts: LanceOptions) -> Self {
        Self { session, opts }
    }

    /// Return the format specific configuration.
    pub fn options(&self) -> &LanceOptions {
        &self.opts
    }
}

#[async_trait]
impl FileFormat for LanceFormat {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn compression_type(&self) -> Option<FileCompressionType> {
        None
    }

    fn get_ext(&self) -> String {
        LANCE_FILE_EXTENSION.to_string()
    }

    fn get_ext_with_compression(
        &self,
        file_compression_type: &FileCompressionType,
    ) -> DFResult<String> {
        match file_compression_type.get_variant() {
            CompressionTypeVariant::UNCOMPRESSED => Ok(self.get_ext()),
            _ => Err(DataFusionError::Internal(
                "Lance does not support file level compression.".into(),
            )),
        }
    }

    async fn infer_schema(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        objects: &[ObjectMeta],
    ) -> DFResult<SchemaRef> {
        let mut file_schemas: Vec<(object_store::path::Path, Schema)> =
            stream::iter(objects.iter().cloned())
                .map(|object| {
                    let store = store.clone();
                    let session = self.session.clone();

                    SpawnedTask::spawn(async move {
                        let source = ObjectStoreReadSource::new(store, object.location.clone());
                        let handle = session.handle();
                        let reader: FileRead = handle
                            .open_read(source, VortexMetrics::default())
                            .map_err(|e| {
                            vortex::error::vortex_err!("Failed to open file: {e}")
                        })?;

                        let lance_file = LortexOpenOptions::new(session)
                            .with_file_size(object.size)
                            .open_read_at(reader)
                            .await?;

                        let dtype = lance_file.dtype().ok_or_else(|| {
                            vortex::error::vortex_err!("Lance file has no schema")
                        })?;

                        let inferred_schema = dtype.to_arrow_schema()?;
                        VortexResult::Ok((object.location, inferred_schema))
                    })
                    .map(|f| f.vortex_expect("Failed to spawn infer_schema"))
                })
                .buffer_unordered(state.config_options().execution.meta_fetch_concurrency)
                .try_collect::<Vec<_>>()
                .await
                .map_err(|e: VortexError| {
                    DataFusionError::Execution(format!("Failed to infer schema: {e}"))
                })?;

        // Get consistent order of schemas for `Schema::try_merge`
        file_schemas.sort_by(|(l1, _): &(object_store::path::Path, Schema), (l2, _)| l1.cmp(l2));
        let file_schemas = file_schemas.into_iter().map(|(_, schema)| schema);

        let merged = Schema::try_merge(file_schemas)
            .map_err(|e| DataFusionError::Execution(format!("Failed to merge schemas: {e}")))?;
        Ok(Arc::new(merged))
    }

    async fn infer_stats(
        &self,
        _state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        _table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> DFResult<Statistics> {
        let object = object.clone();
        let store = store.clone();
        let session = self.session.clone();

        SpawnedTask::spawn(async move {
            let source = ObjectStoreReadSource::new(store, object.location.clone());
            let handle = session.handle();
            let reader: FileRead = handle
                .open_read(source, VortexMetrics::default())
                .map_err(|e| DataFusionError::Execution(format!("Failed to open file: {e}")))?;

            let lance_file = LortexOpenOptions::new(session)
                .with_file_size(object.size)
                .open_read_at(reader)
                .await
                .map_err(|e| {
                    DataFusionError::Execution(format!(
                        "Failed to open Lance file {}: {e}",
                        object.location
                    ))
                })?;

            let row_count = lance_file.num_rows();

            // For now, we only return row count.
            // TODO: Extract column statistics from Lance file if available.
            Ok(Statistics {
                num_rows: Precision::Exact(
                    usize::try_from(row_count).map_err(|_| {
                        DataFusionError::Execution("Row count overflow".to_string())
                    })?,
                ),
                total_byte_size: Precision::Absent,
                column_statistics: vec![],
            })
        })
        .await
        .vortex_expect("Failed to spawn infer_stats")
    }

    async fn create_physical_plan(
        &self,
        _state: &dyn Session,
        file_scan_config: FileScanConfig,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let source = file_scan_config
            .file_source()
            .as_any()
            .downcast_ref::<LanceSource>()
            .cloned()
            .ok_or_else(|| DataFusionError::Internal("Expected LanceSource".to_string()))?;

        let conf = FileScanConfigBuilder::from(file_scan_config)
            .with_source(Arc::new(source))
            .build();

        Ok(DataSourceExec::from_data_source(conf))
    }

    async fn create_writer_physical_plan(
        &self,
        _input: Arc<dyn ExecutionPlan>,
        _state: &dyn Session,
        _conf: FileSinkConfig,
        _order_requirements: Option<LexRequirement>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        not_impl_err!("Writing Lance files is not yet supported")
    }

    fn file_source(&self, table_schema: TableSchema) -> Arc<dyn FileSource> {
        Arc::new(LanceSource::new(table_schema, self.session.clone()))
    }
}

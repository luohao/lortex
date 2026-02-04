use arrow_array::{Int32Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use lance_file::writer::{FileWriter, FileWriterOptions};
use lance_io::object_store::ObjectStore;
use lortex::open::LortexOpenOptions;
use object_store::path::Path;
use std::sync::Arc;
use vortex::error::VortexResult;
use vortex::session::VortexSession;

async fn create_test_lance_file(
    path: &std::path::Path,
    num_columns: usize,
    num_rows: usize,
) -> anyhow::Result<()> {
    let mut fields = Vec::new();
    let mut arrays = Vec::new();

    for i in 0..num_columns {
        fields.push(Field::new(format!("col_{}", i), DataType::Int32, false));
        let values: Vec<i32> = (0..num_rows as i32).map(|v| v + i as i32).collect();
        arrays.push(Arc::new(Int32Array::from(values)) as Arc<dyn arrow_array::Array>);
    }

    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema, arrays)?;

    let object_store = ObjectStore::local();
    let lance_path = Path::from(path.to_str().unwrap());
    let writer = object_store.create(&lance_path).await?;

    let lance_schema = lance_core::datatypes::Schema::try_from(batch.schema().as_ref())?;
    let options = FileWriterOptions {
        format_version: Some(lance_encoding::version::LanceFileVersion::V2_1),
        ..Default::default()
    };

    let mut file_writer = FileWriter::try_new(writer, lance_schema, options)?;
    file_writer.write_batch(&batch).await?;
    file_writer.finish().await?;

    Ok(())
}

#[tokio::test]
async fn test_lazy_metadata_loading() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("lazy_test.lance");

    create_test_lance_file(&path, 10, 100)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let options = LortexOpenOptions::new(session);

    // Open (uses lazy loading by default)
    let file = options.open(&path).await?;
    let metadata = file.metadata();

    // Verify no columns are loaded initially
    for i in 0..10 {
        assert!(
            !metadata.is_column_loaded(i),
            "Column {} should not be loaded",
            i
        );
    }

    // Load column 3
    let col3_info = file.column_info(3).await?;
    assert_eq!(col3_info.column_index, 3);
    assert!(metadata.is_column_loaded(3), "Column 3 should be loaded");

    // Other columns should still be unloaded
    for i in (0..10).filter(|&i| i != 3) {
        assert!(
            !metadata.is_column_loaded(i),
            "Column {} should still not be loaded",
            i
        );
    }

    // Load column 7
    let _ = file.column_info(7).await?;
    assert!(metadata.is_column_loaded(7), "Column 7 should be loaded");
    assert!(
        metadata.is_column_loaded(3),
        "Column 3 should remain loaded"
    );
    assert!(
        !metadata.is_column_loaded(0),
        "Column 0 should still not be loaded"
    );

    Ok(())
}

#[tokio::test]
async fn test_lazy_metadata_concurrent_loading() -> VortexResult<()> {
    let temp_dir = tempfile::tempdir().map_err(|e| vortex::error::vortex_err!("{}", e))?;
    let path = temp_dir.path().join("concurrent_test.lance");

    create_test_lance_file(&path, 5, 50)
        .await
        .map_err(|e| vortex::error::vortex_err!("{}", e))?;

    let session = VortexSession::empty();
    let file = Arc::new(LortexOpenOptions::new(session).open(&path).await?);

    let mut tasks = Vec::new();
    for _ in 0..10 {
        let file_clone = file.clone();
        tasks.push(tokio::spawn(async move {
            // Everyone tries to load column 2 at the same time
            let info = file_clone.column_info(2).await?;
            Ok::<u32, vortex::error::VortexError>(info.column_index)
        }));
    }

    for task in tasks {
        let result = task
            .await
            .map_err(|e| vortex::error::vortex_err!("{}", e))?;
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), 2);
    }

    assert!(file.metadata().is_column_loaded(2));

    Ok(())
}

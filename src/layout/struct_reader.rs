//! Lance struct reader implementing `LayoutReader`.
//!
//! This module provides a reader that combines multiple column readers
//! into a struct, enabling reading of multi-column Lance files.
//!
//! # Expression Partitioning
//!
//! This reader implements expression partitioning to only read columns that are
//! actually referenced by the projection expression. For example, if the expression
//! is `col("a")`, only column "a" will be read, not all columns in the struct.

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::FutureExt;
use vortex::array::arrays::StructArray;
use vortex::array::expr::{Expression, VortexExprExt};
use vortex::array::validity::Validity;
use vortex::array::{ArrayRef, IntoArray, MaskFuture};
use vortex::compute::filter;
use vortex::dtype::{DType, FieldMask, FieldName, FieldNames};
use vortex::error::{vortex_bail, VortexResult};
use vortex::layout::LayoutReader;
use vortex::mask::Mask;
use vortex::utils::aliases::hash_map::HashMap;

use super::reader::LanceColumnReader;

/// Reader for Lance struct data composed of multiple columns.
///
/// This reader combines multiple `LanceColumnReader` instances into a struct,
/// enabling reading of multi-column Lance files as a single StructArray.
///
/// # Expression Partitioning
///
/// The reader implements expression partitioning: when evaluating a projection
/// expression, it analyzes which fields are referenced and only reads those
/// columns. This provides significant performance improvements for queries that
/// only need a subset of columns.
pub struct LanceStructReader {
    /// The struct dtype
    dtype: DType,
    /// Field names (in order)
    field_names: FieldNames,
    /// Per-field column readers
    column_readers: Vec<Arc<LanceColumnReader>>,
    /// Total row count (all columns should have the same)
    row_count: u64,
    /// Name of this reader (for debugging)
    name: Arc<str>,
    /// Field name to index lookup for fast access
    field_lookup: HashMap<FieldName, usize>,
}

impl LanceStructReader {
    /// Create a new struct reader from multiple column readers.
    ///
    /// # Arguments
    ///
    /// * `dtype` - The struct dtype (must be DType::Struct)
    /// * `field_names` - Field names matching the column readers
    /// * `column_readers` - Per-field column readers
    pub fn new(
        dtype: DType,
        field_names: FieldNames,
        column_readers: Vec<Arc<LanceColumnReader>>,
        name: Arc<str>,
    ) -> VortexResult<Self> {
        if column_readers.is_empty() {
            vortex_bail!("LanceStructReader requires at least one column reader");
        }

        // All columns should have the same row count
        let row_count = column_readers[0].row_count();
        for (i, reader) in column_readers.iter().enumerate() {
            if reader.row_count() != row_count {
                vortex_bail!(
                    "Column {} has {} rows, expected {} (matching column 0)",
                    i,
                    reader.row_count(),
                    row_count
                );
            }
        }

        // Build field name to index lookup
        let field_lookup: HashMap<FieldName, usize> = field_names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i))
            .collect();

        Ok(Self {
            dtype,
            field_names,
            column_readers,
            row_count,
            name,
            field_lookup,
        })
    }

    /// Get the indices of columns referenced by an expression.
    ///
    /// If the expression is a `Root` expression (meaning "select all"), returns all column indices.
    /// Otherwise, analyzes the expression to find which field names are referenced.
    fn referenced_column_indices(&self, expr: &Expression) -> Vec<usize> {
        // If it's a root expression, we need all columns
        if expr.is::<vortex::array::expr::Root>() {
            return (0..self.column_readers.len()).collect();
        }

        // Get the field names referenced by the expression
        let referenced_fields = expr.field_references();

        // If no fields are explicitly referenced, we might need all columns
        // (e.g., for expressions that operate on the whole struct)
        if referenced_fields.is_empty() {
            return (0..self.column_readers.len()).collect();
        }

        // Map field names to indices
        let mut indices: Vec<usize> = referenced_fields
            .iter()
            .filter_map(|name| self.field_lookup.get(name).copied())
            .collect();

        // Sort for consistent ordering
        indices.sort_unstable();
        indices.dedup();

        // If we found no valid indices, fall back to all columns
        if indices.is_empty() {
            return (0..self.column_readers.len()).collect();
        }

        indices
    }
}

impl LayoutReader for LanceStructReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn row_count(&self) -> u64 {
        self.row_count
    }

    fn register_splits(
        &self,
        field_mask: &[FieldMask],
        row_range: &Range<u64>,
        splits: &mut BTreeSet<u64>,
    ) -> VortexResult<()> {
        // Register splits from all column readers
        for reader in &self.column_readers {
            reader.register_splits(field_mask, row_range, splits)?;
        }
        Ok(())
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &Expression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        // TODO: Implement zone map pruning across columns
        Ok(MaskFuture::ready(mask))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &Expression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        let row_range = row_range.clone();

        // Determine which columns are referenced by the filter expression
        let referenced_indices = self.referenced_column_indices(expr);

        // Collect only the referenced column readers and their names
        let referenced_readers: Vec<Arc<LanceColumnReader>> = referenced_indices
            .iter()
            .map(|&i| self.column_readers[i].clone())
            .collect();
        let referenced_names: FieldNames = referenced_indices
            .iter()
            .map(|&i| self.field_names[i].clone())
            .collect::<Vec<_>>()
            .into();

        Ok(MaskFuture::new(
            usize::try_from(row_range.end - row_range.start).expect("Row range must fit in usize"),
            {
                let expr = expr.clone();
                async move {
                    let mask = mask.await?;

                    // Read only the referenced columns and combine into struct
                    let struct_array =
                        read_struct_selective(&referenced_readers, &referenced_names, row_range.clone())
                            .await?;

                    // Evaluate filter
                    let filter_result = expr.evaluate(&struct_array).map_err(|err| {
                        err.with_context(format!("While evaluating filter {}", expr))
                    })?;
                    let array_mask = filter_result.try_to_mask_fill_null_false()?;

                    Ok(mask.bitand(&array_mask))
                }
            },
        ))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &Expression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        let row_range = row_range.clone();
        let expr = expr.clone();

        // Determine which columns are referenced by the expression
        let referenced_indices = self.referenced_column_indices(&expr);

        // Collect only the referenced column readers and their names
        let referenced_readers: Vec<Arc<LanceColumnReader>> = referenced_indices
            .iter()
            .map(|&i| self.column_readers[i].clone())
            .collect();
        let referenced_names: FieldNames = referenced_indices
            .iter()
            .map(|&i| self.field_names[i].clone())
            .collect::<Vec<_>>()
            .into();

        Ok(async move {
            let mask = mask.await?;

            // Read only the referenced columns and combine into struct
            let mut struct_array =
                read_struct_selective(&referenced_readers, &referenced_names, row_range).await?;

            // Apply mask filter
            if !mask.all_true() {
                struct_array = filter(&struct_array, &mask)?;
            }

            // Evaluate projection
            if !expr.is::<vortex::array::expr::Root>() {
                struct_array = expr.evaluate(&struct_array).map_err(|err| {
                    err.with_context(format!("While evaluating projection {}", expr))
                })?;
            }

            Ok(struct_array)
        }
        .boxed())
    }
}

/// Read selected columns for a row range and combine into a StructArray.
///
/// This function reads only the specified columns in parallel and combines
/// them into a StructArray. The column_readers and field_names must be
/// aligned (same length, same order).
async fn read_struct_selective(
    column_readers: &[Arc<LanceColumnReader>],
    field_names: &FieldNames,
    row_range: Range<u64>,
) -> VortexResult<ArrayRef> {
    use vortex::array::expr::root;

    // Handle the case of no columns (should not happen in practice)
    if column_readers.is_empty() {
        let num_rows = (row_range.end - row_range.start) as usize;
        let struct_array = StructArray::try_new(
            FieldNames::default(),
            vec![],
            num_rows,
            Validity::NonNullable,
        )?;
        return Ok(struct_array.into_array());
    }

    // Read columns in parallel
    let mut futures = Vec::with_capacity(column_readers.len());
    for reader in column_readers {
        let reader = reader.clone();
        let range = row_range.clone();
        futures.push(async move {
            let mask = MaskFuture::ready(Mask::new_true((range.end - range.start) as usize));
            reader.projection_evaluation(&range, &root(), mask)?.await
        });
    }

    let field_arrays: Vec<ArrayRef> = futures::future::try_join_all(futures).await?;

    // Get the number of rows from the first field
    let num_rows = field_arrays.first().map(|a| a.len()).unwrap_or(0);

    // Create StructArray with only the selected fields
    let struct_array = StructArray::try_new(
        field_names.clone(),
        field_arrays,
        num_rows,
        Validity::NonNullable,
    )?;

    Ok(struct_array.into_array())
}

use std::ops::BitAnd;

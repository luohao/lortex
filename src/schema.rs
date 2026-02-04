//! Lance schema handling and conversion to Vortex DType.
//!
//! This module provides utilities for:
//! - Parsing Lance schema from global buffers (FileDescriptor protobuf)
//! - Converting Lance Field types to Vortex DType
//! - Projection support by column name

use std::collections::BTreeMap;

use prost::Message;
use vortex::dtype::{DType, FieldName, FieldNames, Nullability, PType, StructFields};
use vortex::error::{vortex_err, VortexResult};

use crate::proto::{Field as LanceField, FileDescriptor, Schema as LanceSchema};

/// Parsed Lance schema with column information.
#[derive(Debug, Clone)]
pub struct LanceSchemaInfo {
    /// The parsed schema
    pub schema: LanceSchema,
    /// Number of rows from FileDescriptor
    pub num_rows: u64,
    /// Field name to column index mapping (for leaf fields only)
    pub field_name_to_column: BTreeMap<String, usize>,
    /// Column index to field mapping
    pub column_to_field: Vec<LanceField>,
    /// Converted Vortex DTypes for each column
    pub column_dtypes: Vec<DType>,
}

impl LanceSchemaInfo {
    /// Parse schema from FileDescriptor bytes (first global buffer).
    pub fn parse(bytes: &[u8]) -> VortexResult<Self> {
        let file_desc = FileDescriptor::decode(bytes)
            .map_err(|e| vortex_err!("Failed to decode FileDescriptor: {}", e))?;

        let schema = file_desc
            .schema
            .ok_or_else(|| vortex_err!("FileDescriptor has no schema"))?;

        let num_rows = file_desc.length;

        // Build mappings for leaf fields (actual data columns)
        let mut field_name_to_column = BTreeMap::new();
        let mut column_to_field = Vec::new();
        let mut column_dtypes = Vec::new();

        for field in &schema.fields {
            // Determine if this is a leaf field:
            // 1. Explicitly marked as LEAF
            // 2. OR has a primitive logical_type (not "struct") with unset type field (defaults to PARENT=0)
            let is_leaf = field.r#type() == crate::proto::schema::field::Type::Leaf
                || (field.r#type() == crate::proto::schema::field::Type::Parent
                    && !field.logical_type.is_empty()
                    && field.logical_type != "struct");

            if is_leaf {
                let col_idx = column_to_field.len();
                field_name_to_column.insert(field.name.clone(), col_idx);

                let dtype = lance_field_to_dtype(field)?;
                column_dtypes.push(dtype);
                column_to_field.push(field.clone());
            }
        }

        Ok(Self {
            schema,
            num_rows,
            field_name_to_column,
            column_to_field,
            column_dtypes,
        })
    }

    /// Get the DType for a column by index.
    pub fn column_dtype(&self, col_idx: usize) -> Option<&DType> {
        self.column_dtypes.get(col_idx)
    }

    /// Get the DType for a column by name.
    pub fn column_dtype_by_name(&self, name: &str) -> Option<&DType> {
        let col_idx = self.field_name_to_column.get(name)?;
        self.column_dtypes.get(*col_idx)
    }

    /// Get the column index for a field name.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.field_name_to_column.get(name).copied()
    }

    /// Get column indices for multiple field names.
    pub fn column_indices(&self, names: &[&str]) -> VortexResult<Vec<usize>> {
        names
            .iter()
            .map(|name| {
                self.column_index(name)
                    .ok_or_else(|| vortex_err!("Column '{}' not found in schema", name))
            })
            .collect()
    }

    /// Create a struct DType representing the entire schema.
    pub fn struct_dtype(&self) -> DType {
        let names: Vec<FieldName> = self
            .column_to_field
            .iter()
            .map(|f| FieldName::from(f.name.as_str()))
            .collect();

        DType::Struct(
            StructFields::new(FieldNames::from(names), self.column_dtypes.clone()),
            Nullability::NonNullable,
        )
    }

    /// Create a struct DType for a projection of columns.
    pub fn projected_dtype(&self, column_names: &[&str]) -> VortexResult<DType> {
        let indices = self.column_indices(column_names)?;

        let names: Vec<FieldName> = column_names.iter().map(|n| FieldName::from(*n)).collect();

        let dtypes: Vec<DType> = indices
            .iter()
            .map(|&idx| self.column_dtypes[idx].clone())
            .collect();

        Ok(DType::Struct(
            StructFields::new(FieldNames::from(names), dtypes),
            Nullability::NonNullable,
        ))
    }
}

/// Convert a Lance Field logical type to Vortex DType.
pub fn lance_field_to_dtype(field: &LanceField) -> VortexResult<DType> {
    let nullability = if field.nullable {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    };

    parse_logical_type(&field.logical_type, nullability)
}

/// Parse a Lance logical type string into a Vortex DType.
///
/// Lance logical types include:
/// - Primitive: "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"
/// - Floating point: "halffloat", "float", "double"
/// - String: "string", "large_string"
/// - Binary: "binary", "large_binary"
/// - Date/time: "date32:day", "date64:ms", "time:{unit}", "timestamp:{unit}", "duration:{unit}"
/// - Decimal: "decimal:128:{precision}:{scale}", "decimal:256:{precision}:{scale}"
/// - Dictionary: "dict:{value_type}:{index_type}:false"
/// - Null: "null"
/// - Struct: "struct"
fn parse_logical_type(logical_type: &str, nullability: Nullability) -> VortexResult<DType> {
    // Handle simple types first
    match logical_type {
        "null" => Ok(DType::Null),
        "bool" => Ok(DType::Bool(nullability)),
        "int8" => Ok(DType::Primitive(PType::I8, nullability)),
        "uint8" => Ok(DType::Primitive(PType::U8, nullability)),
        "int16" => Ok(DType::Primitive(PType::I16, nullability)),
        "uint16" => Ok(DType::Primitive(PType::U16, nullability)),
        "int32" => Ok(DType::Primitive(PType::I32, nullability)),
        "uint32" => Ok(DType::Primitive(PType::U32, nullability)),
        "int64" => Ok(DType::Primitive(PType::I64, nullability)),
        "uint64" => Ok(DType::Primitive(PType::U64, nullability)),
        "halffloat" => Ok(DType::Primitive(PType::F16, nullability)),
        "float" => Ok(DType::Primitive(PType::F32, nullability)),
        "double" => Ok(DType::Primitive(PType::F64, nullability)),
        "string" | "large_string" => Ok(DType::Utf8(nullability)),
        "binary" | "large_binary" => Ok(DType::Binary(nullability)),
        "struct" => {
            // Struct without children - just a marker, children are separate fields
            Ok(DType::Struct(StructFields::empty(), nullability))
        }
        _ => parse_parameterized_type(logical_type, nullability),
    }
}

/// Parse parameterized types like "date32:day", "timestamp:us", "decimal:128:18:2".
fn parse_parameterized_type(logical_type: &str, nullability: Nullability) -> VortexResult<DType> {
    let parts: Vec<&str> = logical_type.split(':').collect();

    match parts.as_slice() {
        // Date types
        ["date32", "day"] => Ok(DType::Primitive(PType::I32, nullability)),
        ["date64", "ms"] => Ok(DType::Primitive(PType::I64, nullability)),

        // Time types (stored as i32 for seconds, i64 for finer granularity)
        ["time", unit] => {
            let ptype = match *unit {
                "s" => PType::I32,
                "ms" | "us" | "ns" => PType::I64,
                _ => return Err(vortex_err!("Unknown time unit: {}", unit)),
            };
            Ok(DType::Primitive(ptype, nullability))
        }

        // Timestamp types (always i64)
        ["timestamp", _unit] => Ok(DType::Primitive(PType::I64, nullability)),
        ["timestamp", _unit, _tz] => Ok(DType::Primitive(PType::I64, nullability)),

        // Duration types (always i64)
        ["duration", _unit] => Ok(DType::Primitive(PType::I64, nullability)),

        // Decimal types
        ["decimal", bits, _precision, _scale] => {
            // Vortex doesn't have native Decimal, use binary representation
            let _bit_width: u32 = bits
                .parse()
                .map_err(|_| vortex_err!("Invalid decimal bit width: {}", bits))?;
            // Store as 128-bit or 256-bit binary
            Ok(DType::Binary(nullability))
        }

        // Dictionary types
        ["dict", _value_type, _index_type, "false"] => {
            // For dictionaries, the actual column contains indices
            // The value type is stored separately
            // For now, return the index type (usually int32)
            Ok(DType::Primitive(PType::I32, nullability))
        }

        // List types
        ["list"] | ["large_list"] => {
            // Lists need child dtype - simplified to binary for now
            Ok(DType::Binary(nullability))
        }
        ["list", "struct"] | ["large_list", "struct"] => Ok(DType::Binary(nullability)),

        _ => {
            // Unknown type - log warning and default to binary
            Ok(DType::Binary(nullability))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_types() {
        assert_eq!(
            parse_logical_type("int32", Nullability::NonNullable).unwrap(),
            DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        assert_eq!(
            parse_logical_type("string", Nullability::Nullable).unwrap(),
            DType::Utf8(Nullability::Nullable)
        );
        assert_eq!(
            parse_logical_type("double", Nullability::NonNullable).unwrap(),
            DType::Primitive(PType::F64, Nullability::NonNullable)
        );
    }

    #[test]
    fn test_parse_parameterized_types() {
        assert_eq!(
            parse_logical_type("date32:day", Nullability::NonNullable).unwrap(),
            DType::Primitive(PType::I32, Nullability::NonNullable)
        );
        assert_eq!(
            parse_logical_type("timestamp:us", Nullability::Nullable).unwrap(),
            DType::Primitive(PType::I64, Nullability::Nullable)
        );
    }
}

//! Runtime value representations

use crate::{DataType, Shape};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// A runtime value that can be a tensor or scalar
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Value {
    /// Tensor value with data
    Tensor(TensorValue),
    /// Scalar integer value
    Int(i64),
    /// Scalar float value
    Float(f64),
    /// Boolean value
    Bool(bool),
    /// List of values
    List(Vec<Value>),
}

/// Tensor value with actual data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorValue {
    /// Data type
    pub dtype: DataType,
    /// Shape
    pub shape: Shape,
    /// Raw data bytes
    #[serde(skip)]
    pub data: Arc<Vec<u8>>,
}

impl TensorValue {
    /// Creates a new tensor value
    pub fn new(dtype: DataType, shape: Shape, data: Vec<u8>) -> Self {
        Self {
            dtype,
            shape,
            data: Arc::new(data),
        }
    }

    /// Returns the size in bytes
    pub fn size_bytes(&self) -> usize {
        self.data.len()
    }

    /// Creates a tensor from a vector of f32 values
    pub fn from_f32(shape: Shape, data: Vec<f32>) -> Self {
        let bytes = data
            .into_iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        Self::new(DataType::Float32, shape, bytes)
    }

    /// Creates a tensor from a vector of f64 values
    pub fn from_f64(shape: Shape, data: Vec<f64>) -> Self {
        let bytes = data
            .into_iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        Self::new(DataType::Float64, shape, bytes)
    }

    /// Creates a tensor from a vector of i32 values
    pub fn from_i32(shape: Shape, data: Vec<i32>) -> Self {
        let bytes = data
            .into_iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        Self::new(DataType::Int32, shape, bytes)
    }
}

impl Value {
    /// Returns the data type if this is a tensor
    pub fn dtype(&self) -> Option<DataType> {
        match self {
            Value::Tensor(t) => Some(t.dtype),
            Value::Int(_) => Some(DataType::Int64),
            Value::Float(_) => Some(DataType::Float64),
            Value::Bool(_) => Some(DataType::Bool),
            Value::List(_) => None,
        }
    }

    /// Returns true if this is a tensor
    pub fn is_tensor(&self) -> bool {
        matches!(self, Value::Tensor(_))
    }

    /// Returns true if this is a scalar
    pub fn is_scalar(&self) -> bool {
        matches!(self, Value::Int(_) | Value::Float(_) | Value::Bool(_))
    }
}

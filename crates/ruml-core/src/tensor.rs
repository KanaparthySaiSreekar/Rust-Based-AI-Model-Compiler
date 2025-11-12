//! Tensor metadata and information

use crate::{DataType, Shape};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Tensor information (metadata without actual data)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorInfo {
    /// Data type of tensor elements
    pub dtype: DataType,
    /// Shape of the tensor
    pub shape: Shape,
    /// Optional name for the tensor
    pub name: Option<String>,
}

impl TensorInfo {
    /// Creates a new tensor info
    pub fn new(dtype: DataType, shape: Shape) -> Self {
        Self {
            dtype,
            shape,
            name: None,
        }
    }

    /// Creates a new tensor info with a name
    pub fn with_name(dtype: DataType, shape: Shape, name: impl Into<String>) -> Self {
        Self {
            dtype,
            shape,
            name: Some(name.into()),
        }
    }

    /// Returns the total size in bytes if shape is fixed
    pub fn size_bytes(&self) -> Option<usize> {
        self.shape
            .num_elements()
            .map(|n| n * self.dtype.size_bytes())
    }

    /// Returns the rank (number of dimensions)
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }
}

impl fmt::Display for TensorInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(name) = &self.name {
            write!(f, "{}:", name)?;
        }
        write!(f, "Tensor<{}, {}>", self.dtype, self.shape)
    }
}

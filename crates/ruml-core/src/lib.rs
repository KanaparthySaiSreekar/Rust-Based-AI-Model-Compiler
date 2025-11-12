//! RUML Core - Intermediate Representation for AI Model Compilation
//!
//! This crate provides the core data structures and types for representing
//! neural network computation graphs in an intermediate representation (IR).

pub mod dtype;
pub mod graph;
pub mod op;
pub mod shape;
pub mod tensor;
pub mod value;

pub use dtype::DataType;
pub use graph::{ComputeGraph, NodeIndex, EdgeIndex, Node};
pub use op::{Operation, OperationType, Attribute};
pub use shape::{Shape, Dimension};
pub use tensor::TensorInfo;
pub use value::{Value, TensorValue};

/// Result type for RUML core operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for RUML core
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Invalid shape: {0}")]
    InvalidShape(String),

    #[error("Type mismatch: expected {expected}, got {actual}")]
    TypeMismatch {
        expected: String,
        actual: String,
    },

    #[error("Invalid operation: {0}")]
    InvalidOperation(String),

    #[error("Graph error: {0}")]
    GraphError(String),

    #[error("Value error: {0}")]
    ValueError(String),
}

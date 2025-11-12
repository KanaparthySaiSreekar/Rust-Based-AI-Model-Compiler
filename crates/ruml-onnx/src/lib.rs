//! ONNX model parser for RUML
//!
//! This crate provides functionality to parse ONNX model files and convert
//! them into RUML's intermediate representation (ComputeGraph).

pub mod parser;
pub mod proto;

pub use parser::OnnxParser;

use ruml_core::{ComputeGraph, DataType, OperationType};

/// Result type for ONNX operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for ONNX parsing
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Parse error: {0}")]
    Parse(String),

    #[error("Unsupported operation: {0}")]
    UnsupportedOp(String),

    #[error("Invalid model: {0}")]
    InvalidModel(String),

    #[error("Core error: {0}")]
    Core(#[from] ruml_core::Error),
}

/// Maps ONNX data type to RUML DataType
pub fn map_dtype(onnx_type: i32) -> Result<DataType> {
    match onnx_type {
        1 => Ok(DataType::Float32),
        11 => Ok(DataType::Float64),
        10 => Ok(DataType::Float16),
        2 => Ok(DataType::UInt8),
        3 => Ok(DataType::Int8),
        4 => Ok(DataType::UInt16),
        5 => Ok(DataType::Int16),
        6 => Ok(DataType::Int32),
        7 => Ok(DataType::Int64),
        9 => Ok(DataType::Bool),
        12 => Ok(DataType::UInt32),
        13 => Ok(DataType::UInt64),
        _ => Err(Error::Parse(format!("Unsupported ONNX data type: {}", onnx_type))),
    }
}

/// Maps ONNX operation name to RUML OperationType
pub fn map_operation(op_name: &str) -> Result<OperationType> {
    match op_name {
        // Arithmetic
        "Add" => Ok(OperationType::Add),
        "Sub" => Ok(OperationType::Sub),
        "Mul" => Ok(OperationType::Mul),
        "Div" => Ok(OperationType::Div),
        "Neg" => Ok(OperationType::Neg),
        "Abs" => Ok(OperationType::Abs),
        "Sqrt" => Ok(OperationType::Sqrt),
        "Exp" => Ok(OperationType::Exp),
        "Log" => Ok(OperationType::Log),
        "Pow" => Ok(OperationType::Pow),

        // Comparison
        "Equal" => Ok(OperationType::Equal),
        "Greater" => Ok(OperationType::Greater),
        "Less" => Ok(OperationType::Less),
        "GreaterOrEqual" => Ok(OperationType::GreaterOrEqual),
        "LessOrEqual" => Ok(OperationType::LessOrEqual),

        // Matrix
        "MatMul" => Ok(OperationType::MatMul),
        "Gemm" => Ok(OperationType::MatMul),
        "Transpose" => Ok(OperationType::Transpose),

        // Convolution
        "Conv" => Ok(OperationType::Conv2D),

        // Pooling
        "MaxPool" => Ok(OperationType::MaxPool),
        "AveragePool" => Ok(OperationType::AvgPool),
        "GlobalAveragePool" => Ok(OperationType::GlobalAvgPool),
        "GlobalMaxPool" => Ok(OperationType::GlobalMaxPool),

        // Normalization
        "BatchNormalization" => Ok(OperationType::BatchNorm),
        "LayerNormalization" => Ok(OperationType::LayerNorm),
        "InstanceNormalization" => Ok(OperationType::InstanceNorm),

        // Activation
        "Relu" => Ok(OperationType::Relu),
        "Sigmoid" => Ok(OperationType::Sigmoid),
        "Tanh" => Ok(OperationType::Tanh),
        "Softmax" => Ok(OperationType::Softmax),
        "LeakyRelu" => Ok(OperationType::LeakyRelu),
        "Elu" => Ok(OperationType::Elu),
        "Selu" => Ok(OperationType::Selu),

        // Shape
        "Reshape" => Ok(OperationType::Reshape),
        "Flatten" => Ok(OperationType::Flatten),
        "Squeeze" => Ok(OperationType::Squeeze),
        "Unsqueeze" => Ok(OperationType::Unsqueeze),
        "Concat" => Ok(OperationType::Concat),
        "Split" => Ok(OperationType::Split),
        "Slice" => Ok(OperationType::Slice),
        "Gather" => Ok(OperationType::Gather),

        // Reduction
        "ReduceSum" => Ok(OperationType::ReduceSum),
        "ReduceMean" => Ok(OperationType::ReduceMean),
        "ReduceMax" => Ok(OperationType::ReduceMax),
        "ReduceMin" => Ok(OperationType::ReduceMin),

        // Tensor
        "Cast" => Ok(OperationType::Cast),
        "Constant" => Ok(OperationType::Constant),
        "Identity" => Ok(OperationType::Identity),

        // Dropout
        "Dropout" => Ok(OperationType::Dropout),

        _ => Ok(OperationType::Custom(op_name.to_string())),
    }
}

//! Operation definitions for neural network operations

use crate::{DataType, Shape, TensorInfo};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// An operation in the computation graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Operation {
    /// Type of operation
    pub op_type: OperationType,
    /// Operation name (for debugging/visualization)
    pub name: String,
    /// Attributes/parameters for the operation
    pub attributes: HashMap<String, Attribute>,
}

impl Operation {
    /// Creates a new operation
    pub fn new(op_type: OperationType, name: impl Into<String>) -> Self {
        Self {
            op_type,
            name: name.into(),
            attributes: HashMap::new(),
        }
    }

    /// Adds an attribute to the operation
    pub fn with_attribute(mut self, key: impl Into<String>, value: Attribute) -> Self {
        self.attributes.insert(key.into(), value);
        self
    }

    /// Infers the output shape(s) given input shapes
    pub fn infer_output_shapes(&self, inputs: &[TensorInfo]) -> crate::Result<Vec<TensorInfo>> {
        self.op_type.infer_output_shapes(inputs, &self.attributes)
    }
}

/// Attribute values for operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Attribute {
    Int(i64),
    Float(f64),
    String(String),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Bool(bool),
}

/// Types of operations supported by the compiler
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OperationType {
    // Arithmetic operations
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Sqrt,
    Exp,
    Log,
    Pow,

    // Comparison operations
    Equal,
    Greater,
    Less,
    GreaterOrEqual,
    LessOrEqual,

    // Logical operations
    And,
    Or,
    Not,

    // Matrix operations
    MatMul,
    Transpose,

    // Convolution operations
    Conv2D,
    Conv3D,

    // Pooling operations
    MaxPool,
    AvgPool,
    GlobalAvgPool,
    GlobalMaxPool,

    // Normalization
    BatchNorm,
    LayerNorm,
    InstanceNorm,

    // Activation functions
    Relu,
    Sigmoid,
    Tanh,
    Softmax,
    LeakyRelu,
    Elu,
    Selu,
    Gelu,

    // Shape operations
    Reshape,
    Flatten,
    Squeeze,
    Unsqueeze,
    Concat,
    Split,
    Slice,
    Gather,
    Scatter,

    // Reduction operations
    ReduceSum,
    ReduceMean,
    ReduceMax,
    ReduceMin,
    ReduceProd,

    // Tensor operations
    Cast,
    Constant,
    Identity,
    Pad,
    Tile,
    Expand,

    // Dropout and regularization
    Dropout,

    // Recurrent operations
    LSTM,
    GRU,

    // Attention
    Attention,

    // Custom operation (extensibility)
    Custom(String),
}

impl OperationType {
    /// Infers output shapes for this operation type
    pub fn infer_output_shapes(
        &self,
        inputs: &[TensorInfo],
        attributes: &HashMap<String, Attribute>,
    ) -> crate::Result<Vec<TensorInfo>> {
        match self {
            // Element-wise binary operations
            OperationType::Add
            | OperationType::Sub
            | OperationType::Mul
            | OperationType::Div => {
                if inputs.len() != 2 {
                    return Err(crate::Error::InvalidOperation(
                        "Binary operation requires 2 inputs".to_string(),
                    ));
                }
                let shape = inputs[0].shape.broadcast_with(&inputs[1].shape)?;
                Ok(vec![TensorInfo::new(inputs[0].dtype, shape)])
            }

            // Element-wise unary operations
            OperationType::Neg
            | OperationType::Abs
            | OperationType::Sqrt
            | OperationType::Exp
            | OperationType::Log
            | OperationType::Relu
            | OperationType::Sigmoid
            | OperationType::Tanh
            | OperationType::Gelu => {
                if inputs.is_empty() {
                    return Err(crate::Error::InvalidOperation(
                        "Unary operation requires 1 input".to_string(),
                    ));
                }
                Ok(vec![inputs[0].clone()])
            }

            // Matrix multiplication
            OperationType::MatMul => {
                if inputs.len() != 2 {
                    return Err(crate::Error::InvalidOperation(
                        "MatMul requires 2 inputs".to_string(),
                    ));
                }
                // Simplified: assumes 2D matrices
                let a_dims = inputs[0].shape.dims();
                let b_dims = inputs[1].shape.dims();

                if a_dims.len() < 2 || b_dims.len() < 2 {
                    return Err(crate::Error::InvalidShape(
                        "MatMul requires at least 2D tensors".to_string(),
                    ));
                }

                // Result shape: [..., M, N] where A is [..., M, K] and B is [..., K, N]
                let mut result_dims = Vec::new();
                result_dims.extend_from_slice(&a_dims[..a_dims.len() - 1]);
                result_dims.push(b_dims[b_dims.len() - 1].clone());

                Ok(vec![TensorInfo::new(
                    inputs[0].dtype,
                    Shape::new(result_dims),
                )])
            }

            // Reshape
            OperationType::Reshape => {
                if let Some(Attribute::Ints(shape)) = attributes.get("shape") {
                    let new_shape: Vec<_> = shape
                        .iter()
                        .map(|&s| {
                            if s == -1 {
                                crate::Dimension::Dynamic
                            } else {
                                crate::Dimension::Fixed(s as usize)
                            }
                        })
                        .collect();
                    Ok(vec![TensorInfo::new(
                        inputs[0].dtype,
                        Shape::new(new_shape),
                    )])
                } else {
                    Err(crate::Error::InvalidOperation(
                        "Reshape requires 'shape' attribute".to_string(),
                    ))
                }
            }

            // Flatten
            OperationType::Flatten => {
                let axis = if let Some(Attribute::Int(a)) = attributes.get("axis") {
                    *a as usize
                } else {
                    1
                };

                let dims = inputs[0].shape.dims();
                if dims.is_empty() {
                    return Ok(vec![TensorInfo::new(
                        inputs[0].dtype,
                        Shape::new(vec![crate::Dimension::Fixed(1)]),
                    )]);
                }

                // Calculate flattened dimensions
                let batch_size = if axis > 0 {
                    dims[0].clone()
                } else {
                    crate::Dimension::Fixed(1)
                };

                Ok(vec![TensorInfo::new(
                    inputs[0].dtype,
                    Shape::new(vec![batch_size, crate::Dimension::Dynamic]),
                )])
            }

            // Concat
            OperationType::Concat => {
                if inputs.is_empty() {
                    return Err(crate::Error::InvalidOperation(
                        "Concat requires at least 1 input".to_string(),
                    ));
                }

                let axis = if let Some(Attribute::Int(a)) = attributes.get("axis") {
                    *a as usize
                } else {
                    return Err(crate::Error::InvalidOperation(
                        "Concat requires 'axis' attribute".to_string(),
                    ));
                };

                let mut result_dims = inputs[0].shape.dims().to_vec();

                // Sum the dimensions along the concat axis
                for input in &inputs[1..] {
                    if input.shape.rank() != result_dims.len() {
                        return Err(crate::Error::InvalidShape(
                            "All inputs to Concat must have same rank".to_string(),
                        ));
                    }
                }

                result_dims[axis] = crate::Dimension::Dynamic;

                Ok(vec![TensorInfo::new(
                    inputs[0].dtype,
                    Shape::new(result_dims),
                )])
            }

            // Reduce operations
            OperationType::ReduceSum
            | OperationType::ReduceMean
            | OperationType::ReduceMax
            | OperationType::ReduceMin => {
                let keep_dims = if let Some(Attribute::Bool(k)) = attributes.get("keepdims") {
                    *k
                } else {
                    true
                };

                if keep_dims {
                    Ok(vec![inputs[0].clone()])
                } else {
                    // Simplified: return scalar or reduced rank
                    Ok(vec![TensorInfo::new(inputs[0].dtype, Shape::scalar())])
                }
            }

            // Softmax
            OperationType::Softmax => {
                if inputs.is_empty() {
                    return Err(crate::Error::InvalidOperation(
                        "Softmax requires 1 input".to_string(),
                    ));
                }
                Ok(vec![inputs[0].clone()])
            }

            // Cast
            OperationType::Cast => {
                if let Some(Attribute::Int(dtype_val)) = attributes.get("to") {
                    let dtype = match dtype_val {
                        1 => DataType::Float32,
                        11 => DataType::Float64,
                        6 => DataType::Int32,
                        7 => DataType::Int64,
                        _ => inputs[0].dtype,
                    };
                    Ok(vec![TensorInfo::new(dtype, inputs[0].shape.clone())])
                } else {
                    Ok(vec![inputs[0].clone()])
                }
            }

            // Constant
            OperationType::Constant => {
                // Constant nodes have no inputs, output shape is in attributes
                Err(crate::Error::InvalidOperation(
                    "Constant shape inference not yet implemented".to_string(),
                ))
            }

            // Default: preserve input shape
            _ => {
                if inputs.is_empty() {
                    return Err(crate::Error::InvalidOperation(format!(
                        "Operation {:?} requires at least 1 input",
                        self
                    )));
                }
                Ok(vec![inputs[0].clone()])
            }
        }
    }

    /// Returns true if this operation is element-wise
    pub fn is_elementwise(&self) -> bool {
        matches!(
            self,
            OperationType::Add
                | OperationType::Sub
                | OperationType::Mul
                | OperationType::Div
                | OperationType::Neg
                | OperationType::Abs
                | OperationType::Sqrt
                | OperationType::Exp
                | OperationType::Log
                | OperationType::Relu
                | OperationType::Sigmoid
                | OperationType::Tanh
                | OperationType::Gelu
        )
    }

    /// Returns true if this operation is a reduction
    pub fn is_reduction(&self) -> bool {
        matches!(
            self,
            OperationType::ReduceSum
                | OperationType::ReduceMean
                | OperationType::ReduceMax
                | OperationType::ReduceMin
                | OperationType::ReduceProd
        )
    }
}

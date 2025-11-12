//! Operation implementations for runtime execution

use crate::{Error, Result};
use ruml_core::{Operation, OperationType, TensorValue, Value};
use ndarray::{Array, Ix2};

/// Executes an operation with given inputs
pub fn execute_operation(op: &Operation, inputs: &[Value]) -> Result<Value> {
    match &op.op_type {
        OperationType::Add => execute_add(inputs),
        OperationType::Sub => execute_sub(inputs),
        OperationType::Mul => execute_mul(inputs),
        OperationType::Div => execute_div(inputs),
        OperationType::Relu => execute_relu(inputs),
        OperationType::Sigmoid => execute_sigmoid(inputs),
        OperationType::Tanh => execute_tanh(inputs),
        OperationType::Abs => execute_abs(inputs),
        OperationType::Sqrt => execute_sqrt(inputs),
        OperationType::Exp => execute_exp(inputs),
        OperationType::Log => execute_log(inputs),
        OperationType::MatMul => execute_matmul(inputs),
        _ => Err(Error::NotImplemented(format!(
            "Operation {:?} not implemented",
            op.op_type
        ))),
    }
}

/// Element-wise addition
fn execute_add(inputs: &[Value]) -> Result<Value> {
    if inputs.len() != 2 {
        return Err(Error::RuntimeError("Add requires 2 inputs".to_string()));
    }

    match (&inputs[0], &inputs[1]) {
        (Value::Tensor(a), Value::Tensor(b)) => {
            if a.shape != b.shape {
                return Err(Error::ShapeMismatch(format!(
                    "Cannot add tensors with shapes {} and {}",
                    a.shape, b.shape
                )));
            }

            // Convert to f32 arrays
            let a_data = bytes_to_f32(&a.data);
            let b_data = bytes_to_f32(&b.data);

            let result: Vec<f32> = a_data
                .iter()
                .zip(b_data.iter())
                .map(|(x, y)| x + y)
                .collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                a.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("Add requires tensor inputs".to_string())),
    }
}

/// Element-wise subtraction
fn execute_sub(inputs: &[Value]) -> Result<Value> {
    if inputs.len() != 2 {
        return Err(Error::RuntimeError("Sub requires 2 inputs".to_string()));
    }

    match (&inputs[0], &inputs[1]) {
        (Value::Tensor(a), Value::Tensor(b)) => {
            let a_data = bytes_to_f32(&a.data);
            let b_data = bytes_to_f32(&b.data);

            let result: Vec<f32> = a_data
                .iter()
                .zip(b_data.iter())
                .map(|(x, y)| x - y)
                .collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                a.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("Sub requires tensor inputs".to_string())),
    }
}

/// Element-wise multiplication
fn execute_mul(inputs: &[Value]) -> Result<Value> {
    if inputs.len() != 2 {
        return Err(Error::RuntimeError("Mul requires 2 inputs".to_string()));
    }

    match (&inputs[0], &inputs[1]) {
        (Value::Tensor(a), Value::Tensor(b)) => {
            let a_data = bytes_to_f32(&a.data);
            let b_data = bytes_to_f32(&b.data);

            let result: Vec<f32> = a_data
                .iter()
                .zip(b_data.iter())
                .map(|(x, y)| x * y)
                .collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                a.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("Mul requires tensor inputs".to_string())),
    }
}

/// Element-wise division
fn execute_div(inputs: &[Value]) -> Result<Value> {
    if inputs.len() != 2 {
        return Err(Error::RuntimeError("Div requires 2 inputs".to_string()));
    }

    match (&inputs[0], &inputs[1]) {
        (Value::Tensor(a), Value::Tensor(b)) => {
            let a_data = bytes_to_f32(&a.data);
            let b_data = bytes_to_f32(&b.data);

            let result: Vec<f32> = a_data
                .iter()
                .zip(b_data.iter())
                .map(|(x, y)| x / y)
                .collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                a.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("Div requires tensor inputs".to_string())),
    }
}

/// ReLU activation
fn execute_relu(inputs: &[Value]) -> Result<Value> {
    if inputs.is_empty() {
        return Err(Error::RuntimeError("ReLU requires 1 input".to_string()));
    }

    match &inputs[0] {
        Value::Tensor(tensor) => {
            let data = bytes_to_f32(&tensor.data);
            let result: Vec<f32> = data.iter().map(|&x| x.max(0.0)).collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                tensor.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("ReLU requires tensor input".to_string())),
    }
}

/// Sigmoid activation
fn execute_sigmoid(inputs: &[Value]) -> Result<Value> {
    if inputs.is_empty() {
        return Err(Error::RuntimeError("Sigmoid requires 1 input".to_string()));
    }

    match &inputs[0] {
        Value::Tensor(tensor) => {
            let data = bytes_to_f32(&tensor.data);
            let result: Vec<f32> = data.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                tensor.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError(
            "Sigmoid requires tensor input".to_string(),
        )),
    }
}

/// Tanh activation
fn execute_tanh(inputs: &[Value]) -> Result<Value> {
    if inputs.is_empty() {
        return Err(Error::RuntimeError("Tanh requires 1 input".to_string()));
    }

    match &inputs[0] {
        Value::Tensor(tensor) => {
            let data = bytes_to_f32(&tensor.data);
            let result: Vec<f32> = data.iter().map(|&x| x.tanh()).collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                tensor.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("Tanh requires tensor input".to_string())),
    }
}

/// Absolute value
fn execute_abs(inputs: &[Value]) -> Result<Value> {
    if inputs.is_empty() {
        return Err(Error::RuntimeError("Abs requires 1 input".to_string()));
    }

    match &inputs[0] {
        Value::Tensor(tensor) => {
            let data = bytes_to_f32(&tensor.data);
            let result: Vec<f32> = data.iter().map(|&x| x.abs()).collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                tensor.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("Abs requires tensor input".to_string())),
    }
}

/// Square root
fn execute_sqrt(inputs: &[Value]) -> Result<Value> {
    if inputs.is_empty() {
        return Err(Error::RuntimeError("Sqrt requires 1 input".to_string()));
    }

    match &inputs[0] {
        Value::Tensor(tensor) => {
            let data = bytes_to_f32(&tensor.data);
            let result: Vec<f32> = data.iter().map(|&x| x.sqrt()).collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                tensor.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("Sqrt requires tensor input".to_string())),
    }
}

/// Exponential
fn execute_exp(inputs: &[Value]) -> Result<Value> {
    if inputs.is_empty() {
        return Err(Error::RuntimeError("Exp requires 1 input".to_string()));
    }

    match &inputs[0] {
        Value::Tensor(tensor) => {
            let data = bytes_to_f32(&tensor.data);
            let result: Vec<f32> = data.iter().map(|&x| x.exp()).collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                tensor.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("Exp requires tensor input".to_string())),
    }
}

/// Natural logarithm
fn execute_log(inputs: &[Value]) -> Result<Value> {
    if inputs.is_empty() {
        return Err(Error::RuntimeError("Log requires 1 input".to_string()));
    }

    match &inputs[0] {
        Value::Tensor(tensor) => {
            let data = bytes_to_f32(&tensor.data);
            let result: Vec<f32> = data.iter().map(|&x| x.ln()).collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                tensor.shape.clone(),
                result,
            )))
        }
        _ => Err(Error::RuntimeError("Log requires tensor input".to_string())),
    }
}

/// Matrix multiplication
fn execute_matmul(inputs: &[Value]) -> Result<Value> {
    if inputs.len() != 2 {
        return Err(Error::RuntimeError("MatMul requires 2 inputs".to_string()));
    }

    match (&inputs[0], &inputs[1]) {
        (Value::Tensor(a), Value::Tensor(b)) => {
            // Simplified 2D matrix multiplication
            if a.shape.rank() != 2 || b.shape.rank() != 2 {
                return Err(Error::RuntimeError(
                    "MatMul currently only supports 2D matrices".to_string(),
                ));
            }

            let a_dims = a.shape.dims();
            let b_dims = b.shape.dims();

            let m = a_dims[0].size().unwrap();
            let k = a_dims[1].size().unwrap();
            let n = b_dims[1].size().unwrap();

            let a_data = bytes_to_f32(&a.data);
            let b_data = bytes_to_f32(&b.data);

            let a_mat = Array::from_shape_vec((m, k), a_data).unwrap();
            let b_mat = Array::from_shape_vec((k, n), b_data).unwrap();

            let result_mat = a_mat.dot(&b_mat);
            let result: Vec<f32> = result_mat.into_iter().collect();

            Ok(Value::Tensor(TensorValue::from_f32(
                ruml_core::Shape::from(vec![m, n]),
                result,
            )))
        }
        _ => Err(Error::RuntimeError(
            "MatMul requires tensor inputs".to_string(),
        )),
    }
}

/// Helper function to convert bytes to f32 slice
fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

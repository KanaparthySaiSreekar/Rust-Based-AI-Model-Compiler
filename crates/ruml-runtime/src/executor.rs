//! Graph executor implementation

use crate::{ops, Error, Result};
use ruml_core::{ComputeGraph, Node, NodeIndex, TensorValue, Value};
use std::collections::HashMap;

/// Runtime executor for computation graphs
pub struct Executor {
    /// Execution mode
    mode: ExecutionMode,
}

/// Execution mode
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Sequential execution (single-threaded)
    Sequential,
    /// Parallel execution (multi-threaded)
    Parallel,
}

impl Executor {
    /// Creates a new executor with sequential execution
    pub fn new() -> Self {
        Self {
            mode: ExecutionMode::Sequential,
        }
    }

    /// Creates a new executor with parallel execution
    pub fn parallel() -> Self {
        Self {
            mode: ExecutionMode::Parallel,
        }
    }

    /// Executes the computation graph with given inputs
    pub fn execute(
        &self,
        graph: &ComputeGraph,
        inputs: HashMap<String, Value>,
    ) -> Result<HashMap<String, Value>> {
        // Storage for intermediate values
        let mut values: HashMap<NodeIndex, Value> = HashMap::new();

        // Set input values
        for &input_idx in graph.inputs() {
            if let Some(Node::Input { name, .. }) = graph.node(input_idx) {
                if let Some(value) = inputs.get(name) {
                    values.insert(input_idx, value.clone());
                } else {
                    return Err(Error::RuntimeError(format!("Missing input: {}", name)));
                }
            }
        }

        // Execute in topological order
        let topo_order = graph.topological_order();

        for node_idx in topo_order {
            if let Some(node) = graph.node(node_idx) {
                match node {
                    Node::Input { .. } => {
                        // Already handled
                    }
                    Node::Constant { value, .. } => {
                        values.insert(node_idx, value.clone());
                    }
                    Node::Operation(op) => {
                        // Collect input values
                        let predecessors = graph.predecessors(node_idx);
                        let mut input_values = Vec::new();

                        for pred_idx in predecessors {
                            if let Some(value) = values.get(&pred_idx) {
                                input_values.push(value.clone());
                            } else {
                                return Err(Error::RuntimeError(format!(
                                    "Missing input value for operation: {}",
                                    op.name
                                )));
                            }
                        }

                        // Execute operation
                        let output = ops::execute_operation(op, &input_values)?;
                        values.insert(node_idx, output);
                    }
                    Node::Output { .. } => {
                        // Will be handled when collecting outputs
                    }
                }
            }
        }

        // Collect outputs
        let mut outputs = HashMap::new();

        for &output_idx in graph.outputs() {
            if let Some(Node::Output { name }) = graph.node(output_idx) {
                // Get the value from the predecessor
                let predecessors = graph.predecessors(output_idx);
                if let Some(&pred_idx) = predecessors.first() {
                    if let Some(value) = values.get(&pred_idx) {
                        outputs.insert(name.clone(), value.clone());
                    }
                }
            }
        }

        Ok(outputs)
    }
}

impl Default for Executor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruml_core::{DataType, Operation, OperationType, Shape, TensorInfo};

    #[test]
    fn test_simple_execution() {
        let mut graph = ComputeGraph::new();

        let input = graph.add_input(
            "input",
            TensorInfo::new(DataType::Float32, Shape::from(vec![2, 2])),
        );

        let relu = graph.add_operation(Operation::new(OperationType::Relu, "relu"));
        graph.connect(input, relu);
        graph.add_output("output", relu);

        let executor = Executor::new();

        let mut inputs = HashMap::new();
        inputs.insert(
            "input".to_string(),
            Value::Tensor(TensorValue::from_f32(
                Shape::from(vec![2, 2]),
                vec![-1.0, 2.0, -3.0, 4.0],
            )),
        );

        let result = executor.execute(&graph, inputs);
        assert!(result.is_ok());
    }
}

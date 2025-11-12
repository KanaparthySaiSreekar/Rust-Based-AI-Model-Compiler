//! Individual optimization passes

use crate::{Error, Result};
use ruml_core::{ComputeGraph, Node, NodeIndex, OperationType};
use std::collections::HashSet;
use tracing::{debug, info};

/// Trait for optimization passes
pub trait OptimizationPass {
    /// Returns the name of this pass
    fn name(&self) -> &str;

    /// Runs the optimization pass on the graph
    fn run(&self, graph: &mut ComputeGraph) -> Result<bool>;
}

/// Pass manager that runs multiple optimization passes
pub struct PassManager {
    passes: Vec<Box<dyn OptimizationPass>>,
}

impl PassManager {
    /// Creates a new pass manager
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    /// Adds a pass to the manager
    pub fn add_pass(&mut self, pass: Box<dyn OptimizationPass>) {
        self.passes.push(pass);
    }

    /// Runs all passes until convergence
    pub fn run(&self, graph: &mut ComputeGraph) -> Result<()> {
        info!("Starting optimization with {} passes", self.passes.len());

        let mut iterations = 0;
        let max_iterations = 10;

        loop {
            let mut changed = false;

            for pass in &self.passes {
                debug!("Running pass: {}", pass.name());
                let pass_changed = pass.run(graph)?;
                changed |= pass_changed;

                if pass_changed {
                    debug!("Pass {} made changes", pass.name());
                }
            }

            iterations += 1;

            if !changed || iterations >= max_iterations {
                info!(
                    "Optimization complete after {} iterations",
                    iterations
                );
                break;
            }
        }

        Ok(())
    }
}

impl Default for PassManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Dead code elimination pass
///
/// Removes nodes that don't contribute to any output
pub struct DeadCodeElimination;

impl OptimizationPass for DeadCodeElimination {
    fn name(&self) -> &str {
        "DeadCodeElimination"
    }

    fn run(&self, graph: &mut ComputeGraph) -> Result<bool> {
        let mut changed = false;
        let mut live_nodes = HashSet::new();

        // Mark all output nodes as live
        for &output in graph.outputs() {
            live_nodes.insert(output);
        }

        // Backward pass: mark all nodes that outputs depend on
        let mut worklist: Vec<_> = graph.outputs().to_vec();

        while let Some(node_idx) = worklist.pop() {
            for pred in graph.predecessors(node_idx) {
                if live_nodes.insert(pred) {
                    worklist.push(pred);
                }
            }
        }

        // Remove dead nodes
        let all_nodes: Vec<_> = graph
            .nodes()
            .map(|(idx, _)| idx)
            .collect();

        for node_idx in all_nodes {
            if !live_nodes.contains(&node_idx) {
                if let Some(node) = graph.node(node_idx) {
                    // Don't remove input or output nodes
                    if !node.is_input() && !node.is_output() {
                        debug!("Removing dead node: {}", node.name());
                        graph.remove_node(node_idx);
                        changed = true;
                    }
                }
            }
        }

        Ok(changed)
    }
}

/// Constant folding pass
///
/// Evaluates operations on constant values at compile time
pub struct ConstantFolding;

impl OptimizationPass for ConstantFolding {
    fn name(&self) -> &str {
        "ConstantFolding"
    }

    fn run(&self, graph: &mut ComputeGraph) -> Result<bool> {
        let mut changed = false;

        // Find operations where all inputs are constants
        let nodes: Vec<_> = graph.nodes().collect();

        for (node_idx, node) in nodes {
            if let Node::Operation(op) = node {
                let predecessors = graph.predecessors(node_idx);

                // Check if all predecessors are constants
                let all_constant = predecessors.iter().all(|&pred_idx| {
                    if let Some(pred_node) = graph.node(pred_idx) {
                        pred_node.is_constant()
                    } else {
                        false
                    }
                });

                if all_constant && !predecessors.is_empty() {
                    debug!("Found constant foldable operation: {}", op.name);
                    // TODO: Actually evaluate the operation and replace with constant
                    // For now, just mark as changed
                    changed = true;
                }
            }
        }

        Ok(changed)
    }
}

/// Operator fusion pass
///
/// Fuses compatible operations to reduce memory traffic and improve performance
pub struct OperatorFusion;

impl OptimizationPass for OperatorFusion {
    fn name(&self) -> &str {
        "OperatorFusion"
    }

    fn run(&self, graph: &mut ComputeGraph) -> Result<bool> {
        let mut changed = false;

        // Find fusable patterns
        let nodes: Vec<_> = graph.nodes().collect();

        for (node_idx, node) in nodes {
            if let Node::Operation(op) = node {
                // Pattern: Conv + ReLU fusion
                if op.op_type == OperationType::Conv2D {
                    let successors = graph.successors(node_idx);

                    for succ_idx in successors {
                        if let Some(Node::Operation(succ_op)) = graph.node(succ_idx) {
                            if succ_op.op_type == OperationType::Relu {
                                debug!(
                                    "Found fusable pattern: Conv + ReLU ({} + {})",
                                    op.name, succ_op.name
                                );
                                // TODO: Actually fuse the operations
                                changed = true;
                            }
                        }
                    }
                }

                // Pattern: Element-wise operation fusion
                if op.op_type.is_elementwise() {
                    let successors = graph.successors(node_idx);

                    for succ_idx in successors {
                        if let Some(Node::Operation(succ_op)) = graph.node(succ_idx) {
                            if succ_op.op_type.is_elementwise() {
                                debug!(
                                    "Found fusable element-wise operations: {} + {}",
                                    op.name, succ_op.name
                                );
                                // TODO: Fuse element-wise operations
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        Ok(changed)
    }
}

/// Common subexpression elimination pass
///
/// Identifies and removes redundant computations
pub struct CommonSubexpressionElimination;

impl OptimizationPass for CommonSubexpressionElimination {
    fn name(&self) -> &str {
        "CommonSubexpressionElimination"
    }

    fn run(&self, graph: &mut ComputeGraph) -> Result<bool> {
        let mut changed = false;

        // TODO: Implement CSE
        // This requires:
        // 1. Computing a hash for each operation based on its type and inputs
        // 2. Finding operations with the same hash
        // 3. Redirecting uses of one to the other
        // 4. Removing the redundant operation

        Ok(changed)
    }
}

/// Layout optimization pass
///
/// Optimizes memory layout for better cache performance
pub struct LayoutOptimization;

impl OptimizationPass for LayoutOptimization {
    fn name(&self) -> &str {
        "LayoutOptimization"
    }

    fn run(&self, _graph: &mut ComputeGraph) -> Result<bool> {
        // TODO: Implement layout optimization
        // This includes:
        // - Choosing between NCHW vs NHWC
        // - Array of Structures (AoS) vs Structure of Arrays (SoA)
        // - Memory alignment
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruml_core::{DataType, Operation, OperationType, Shape, TensorInfo};

    #[test]
    fn test_dce_removes_unused_nodes() {
        let mut graph = ComputeGraph::new();

        let input = graph.add_input(
            "input",
            TensorInfo::new(DataType::Float32, Shape::from(vec![1, 3, 224, 224])),
        );

        let op1 = graph.add_operation(Operation::new(OperationType::Relu, "relu1"));
        graph.connect(input, op1);

        let op2 = graph.add_operation(Operation::new(OperationType::Relu, "relu2"));
        graph.connect(input, op2);

        // Only connect op1 to output, op2 should be dead code
        graph.add_output("output", op1);

        let pass = DeadCodeElimination;
        let changed = pass.run(&mut graph).unwrap();

        assert!(changed);
        assert!(graph.get_node_by_name("relu2").is_none());
    }
}

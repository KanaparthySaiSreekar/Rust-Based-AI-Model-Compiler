//! Graph optimization passes for RUML
//!
//! This crate provides various optimization passes for computation graphs:
//! - Constant folding
//! - Dead code elimination
//! - Operator fusion
//! - Common subexpression elimination
//! - Layout optimization

pub mod passes;

use ruml_core::ComputeGraph;

pub use passes::{
    ConstantFolding, DeadCodeElimination, OperatorFusion, PassManager, OptimizationPass,
};

/// Result type for optimizer operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for optimization
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Optimization error: {0}")]
    OptimizationError(String),

    #[error("Core error: {0}")]
    Core(#[from] ruml_core::Error),
}

/// Optimization level
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptLevel {
    /// No optimization
    O0,
    /// Basic optimization
    O1,
    /// Moderate optimization
    O2,
    /// Aggressive optimization
    O3,
}

/// Optimizes a computation graph with the given optimization level
pub fn optimize(graph: &mut ComputeGraph, level: OptLevel) -> Result<()> {
    let mut manager = PassManager::new();

    match level {
        OptLevel::O0 => {
            // No optimization
        }
        OptLevel::O1 => {
            manager.add_pass(Box::new(DeadCodeElimination));
            manager.add_pass(Box::new(ConstantFolding));
        }
        OptLevel::O2 => {
            manager.add_pass(Box::new(DeadCodeElimination));
            manager.add_pass(Box::new(ConstantFolding));
            manager.add_pass(Box::new(OperatorFusion));
            manager.add_pass(Box::new(DeadCodeElimination));
        }
        OptLevel::O3 => {
            manager.add_pass(Box::new(DeadCodeElimination));
            manager.add_pass(Box::new(ConstantFolding));
            manager.add_pass(Box::new(OperatorFusion));
            manager.add_pass(Box::new(DeadCodeElimination));
            manager.add_pass(Box::new(ConstantFolding));
        }
    }

    manager.run(graph)
}

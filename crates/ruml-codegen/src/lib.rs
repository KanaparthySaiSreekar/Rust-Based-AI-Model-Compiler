//! Code generation framework for RUML
//!
//! This crate provides a backend-agnostic code generation framework that
//! can target various hardware platforms (CPU, GPU, NPU, etc.)

pub mod backend;
pub mod ir;
pub mod target;

pub use backend::{Backend, CodeGenContext};
pub use target::{Target, TargetTriple, Arch, OS, Accelerator, SimdISA};

use ruml_core::ComputeGraph;

/// Result type for code generation operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for code generation
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Code generation error: {0}")]
    CodeGenError(String),

    #[error("Unsupported target: {0}")]
    UnsupportedTarget(String),

    #[error("Backend error: {0}")]
    BackendError(String),

    #[error("Core error: {0}")]
    Core(#[from] ruml_core::Error),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

/// Code generation output
#[derive(Debug, Clone)]
pub struct CodeGenOutput {
    /// Generated source code (Rust, C++, etc.)
    pub source: String,
    /// Target information
    pub target: Target,
    /// Additional metadata
    pub metadata: serde_json::Value,
}

/// Main code generator
pub struct CodeGenerator {
    backend: Box<dyn Backend>,
    target: Target,
}

impl CodeGenerator {
    /// Creates a new code generator for the given backend and target
    pub fn new(backend: Box<dyn Backend>, target: Target) -> Self {
        Self { backend, target }
    }

    /// Generates code from a computation graph
    pub fn generate(&self, graph: &ComputeGraph) -> Result<CodeGenOutput> {
        let mut context = CodeGenContext::new(self.target.clone());
        self.backend.generate(graph, &mut context)?;

        Ok(CodeGenOutput {
            source: context.source,
            target: self.target.clone(),
            metadata: context.metadata,
        })
    }

    /// Generates code and writes it to a file
    pub fn generate_to_file(
        &self,
        graph: &ComputeGraph,
        path: &std::path::Path,
    ) -> Result<()> {
        let output = self.generate(graph)?;
        std::fs::write(path, output.source)?;
        Ok(())
    }
}

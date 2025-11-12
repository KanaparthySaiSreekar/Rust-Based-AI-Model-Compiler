//! Runtime execution engine for RUML
//!
//! This crate provides a runtime executor that can interpret computation
//! graphs for debugging and testing purposes.

pub mod executor;
pub mod ops;

pub use executor::Executor;

/// Result type for runtime operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for runtime execution
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Runtime error: {0}")]
    RuntimeError(String),

    #[error("Operation not implemented: {0}")]
    NotImplemented(String),

    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),

    #[error("Core error: {0}")]
    Core(#[from] ruml_core::Error),
}

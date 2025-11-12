//! Backend trait and code generation context

use crate::{Result, Target};
use ruml_core::ComputeGraph;
use serde_json::Value as JsonValue;

/// Code generation context
pub struct CodeGenContext {
    /// Generated source code
    pub source: String,
    /// Target information
    pub target: Target,
    /// Additional metadata
    pub metadata: JsonValue,
    /// Current indentation level
    indent_level: usize,
}

impl CodeGenContext {
    /// Creates a new code generation context
    pub fn new(target: Target) -> Self {
        Self {
            source: String::new(),
            target,
            metadata: JsonValue::Object(Default::default()),
            indent_level: 0,
        }
    }

    /// Emits a line of code with proper indentation
    pub fn emit_line(&mut self, line: &str) {
        let indent = "    ".repeat(self.indent_level);
        self.source.push_str(&indent);
        self.source.push_str(line);
        self.source.push('\n');
    }

    /// Emits raw code without indentation
    pub fn emit(&mut self, code: &str) {
        self.source.push_str(code);
    }

    /// Increases indentation level
    pub fn indent(&mut self) {
        self.indent_level += 1;
    }

    /// Decreases indentation level
    pub fn dedent(&mut self) {
        if self.indent_level > 0 {
            self.indent_level -= 1;
        }
    }

    /// Emits a block with automatic indentation
    pub fn emit_block<F>(&mut self, start: &str, end: &str, f: F)
    where
        F: FnOnce(&mut Self),
    {
        self.emit_line(start);
        self.indent();
        f(self);
        self.dedent();
        self.emit_line(end);
    }
}

/// Backend trait for code generation
pub trait Backend: Send + Sync {
    /// Returns the name of this backend
    fn name(&self) -> &str;

    /// Generates code for the given computation graph
    fn generate(&self, graph: &ComputeGraph, ctx: &mut CodeGenContext) -> Result<()>;

    /// Returns whether this backend supports the given target
    fn supports_target(&self, target: &Target) -> bool;
}

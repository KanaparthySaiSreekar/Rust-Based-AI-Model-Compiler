//! CPU backend with SIMD support

use ruml_codegen::{Backend, CodeGenContext, Result, SimdISA, Target};
use ruml_core::{ComputeGraph, Node, OperationType};

/// CPU backend code generator
pub struct CpuBackend {
    simd: SimdISA,
}

impl CpuBackend {
    /// Creates a new CPU backend
    pub fn new() -> Self {
        Self {
            simd: SimdISA::None,
        }
    }

    /// Creates a new CPU backend with SIMD support
    pub fn with_simd(simd: SimdISA) -> Self {
        Self { simd }
    }

    /// Generates operation implementation
    fn generate_operation(
        &self,
        op_type: &OperationType,
        name: &str,
        ctx: &mut CodeGenContext,
    ) {
        match op_type {
            OperationType::Add => self.generate_add(name, ctx),
            OperationType::Mul => self.generate_mul(name, ctx),
            OperationType::Relu => self.generate_relu(name, ctx),
            OperationType::MatMul => self.generate_matmul(name, ctx),
            OperationType::Conv2D => self.generate_conv2d(name, ctx),
            _ => {
                ctx.emit_line(&format!("// Operation {} not yet implemented", name));
            }
        }
    }

    /// Generates element-wise addition
    fn generate_add(&self, name: &str, ctx: &mut CodeGenContext) {
        ctx.emit_line(&format!("// Element-wise addition: {}", name));

        match self.simd {
            SimdISA::AVX | SimdISA::AVX2 => {
                ctx.emit_line("#[cfg(target_arch = \"x86_64\")]");
                ctx.emit_line("unsafe {");
                ctx.indent();
                ctx.emit_line("use std::arch::x86_64::*;");
                ctx.emit_line("let mut i = 0;");
                ctx.emit_line("while i + 8 <= len {");
                ctx.indent();
                ctx.emit_line("let a = _mm256_loadu_ps(input_a.as_ptr().add(i));");
                ctx.emit_line("let b = _mm256_loadu_ps(input_b.as_ptr().add(i));");
                ctx.emit_line("let result = _mm256_add_ps(a, b);");
                ctx.emit_line("_mm256_storeu_ps(output.as_mut_ptr().add(i), result);");
                ctx.emit_line("i += 8;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.emit_line("// Handle remaining elements");
                ctx.emit_line("while i < len {");
                ctx.indent();
                ctx.emit_line("output[i] = input_a[i] + input_b[i];");
                ctx.emit_line("i += 1;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.dedent();
                ctx.emit_line("}");
            }
            SimdISA::Neon => {
                ctx.emit_line("#[cfg(target_arch = \"aarch64\")]");
                ctx.emit_line("unsafe {");
                ctx.indent();
                ctx.emit_line("use std::arch::aarch64::*;");
                ctx.emit_line("let mut i = 0;");
                ctx.emit_line("while i + 4 <= len {");
                ctx.indent();
                ctx.emit_line("let a = vld1q_f32(input_a.as_ptr().add(i));");
                ctx.emit_line("let b = vld1q_f32(input_b.as_ptr().add(i));");
                ctx.emit_line("let result = vaddq_f32(a, b);");
                ctx.emit_line("vst1q_f32(output.as_mut_ptr().add(i), result);");
                ctx.emit_line("i += 4;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.emit_line("// Handle remaining elements");
                ctx.emit_line("while i < len {");
                ctx.indent();
                ctx.emit_line("output[i] = input_a[i] + input_b[i];");
                ctx.emit_line("i += 1;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.dedent();
                ctx.emit_line("}");
            }
            _ => {
                ctx.emit_line("for i in 0..len {");
                ctx.indent();
                ctx.emit_line("output[i] = input_a[i] + input_b[i];");
                ctx.dedent();
                ctx.emit_line("}");
            }
        }
    }

    /// Generates element-wise multiplication
    fn generate_mul(&self, name: &str, ctx: &mut CodeGenContext) {
        ctx.emit_line(&format!("// Element-wise multiplication: {}", name));

        match self.simd {
            SimdISA::AVX | SimdISA::AVX2 => {
                ctx.emit_line("#[cfg(target_arch = \"x86_64\")]");
                ctx.emit_line("unsafe {");
                ctx.indent();
                ctx.emit_line("use std::arch::x86_64::*;");
                ctx.emit_line("let mut i = 0;");
                ctx.emit_line("while i + 8 <= len {");
                ctx.indent();
                ctx.emit_line("let a = _mm256_loadu_ps(input_a.as_ptr().add(i));");
                ctx.emit_line("let b = _mm256_loadu_ps(input_b.as_ptr().add(i));");
                ctx.emit_line("let result = _mm256_mul_ps(a, b);");
                ctx.emit_line("_mm256_storeu_ps(output.as_mut_ptr().add(i), result);");
                ctx.emit_line("i += 8;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.emit_line("while i < len {");
                ctx.indent();
                ctx.emit_line("output[i] = input_a[i] * input_b[i];");
                ctx.emit_line("i += 1;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.dedent();
                ctx.emit_line("}");
            }
            SimdISA::Neon => {
                ctx.emit_line("#[cfg(target_arch = \"aarch64\")]");
                ctx.emit_line("unsafe {");
                ctx.indent();
                ctx.emit_line("use std::arch::aarch64::*;");
                ctx.emit_line("let mut i = 0;");
                ctx.emit_line("while i + 4 <= len {");
                ctx.indent();
                ctx.emit_line("let a = vld1q_f32(input_a.as_ptr().add(i));");
                ctx.emit_line("let b = vld1q_f32(input_b.as_ptr().add(i));");
                ctx.emit_line("let result = vmulq_f32(a, b);");
                ctx.emit_line("vst1q_f32(output.as_mut_ptr().add(i), result);");
                ctx.emit_line("i += 4;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.emit_line("while i < len {");
                ctx.indent();
                ctx.emit_line("output[i] = input_a[i] * input_b[i];");
                ctx.emit_line("i += 1;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.dedent();
                ctx.emit_line("}");
            }
            _ => {
                ctx.emit_line("for i in 0..len {");
                ctx.indent();
                ctx.emit_line("output[i] = input_a[i] * input_b[i];");
                ctx.dedent();
                ctx.emit_line("}");
            }
        }
    }

    /// Generates ReLU activation
    fn generate_relu(&self, name: &str, ctx: &mut CodeGenContext) {
        ctx.emit_line(&format!("// ReLU activation: {}", name));

        match self.simd {
            SimdISA::AVX | SimdISA::AVX2 => {
                ctx.emit_line("#[cfg(target_arch = \"x86_64\")]");
                ctx.emit_line("unsafe {");
                ctx.indent();
                ctx.emit_line("use std::arch::x86_64::*;");
                ctx.emit_line("let zero = _mm256_setzero_ps();");
                ctx.emit_line("let mut i = 0;");
                ctx.emit_line("while i + 8 <= len {");
                ctx.indent();
                ctx.emit_line("let x = _mm256_loadu_ps(input.as_ptr().add(i));");
                ctx.emit_line("let result = _mm256_max_ps(x, zero);");
                ctx.emit_line("_mm256_storeu_ps(output.as_mut_ptr().add(i), result);");
                ctx.emit_line("i += 8;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.emit_line("while i < len {");
                ctx.indent();
                ctx.emit_line("output[i] = input[i].max(0.0);");
                ctx.emit_line("i += 1;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.dedent();
                ctx.emit_line("}");
            }
            SimdISA::Neon => {
                ctx.emit_line("#[cfg(target_arch = \"aarch64\")]");
                ctx.emit_line("unsafe {");
                ctx.indent();
                ctx.emit_line("use std::arch::aarch64::*;");
                ctx.emit_line("let zero = vdupq_n_f32(0.0);");
                ctx.emit_line("let mut i = 0;");
                ctx.emit_line("while i + 4 <= len {");
                ctx.indent();
                ctx.emit_line("let x = vld1q_f32(input.as_ptr().add(i));");
                ctx.emit_line("let result = vmaxq_f32(x, zero);");
                ctx.emit_line("vst1q_f32(output.as_mut_ptr().add(i), result);");
                ctx.emit_line("i += 4;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.emit_line("while i < len {");
                ctx.indent();
                ctx.emit_line("output[i] = input[i].max(0.0);");
                ctx.emit_line("i += 1;");
                ctx.dedent();
                ctx.emit_line("}");
                ctx.dedent();
                ctx.emit_line("}");
            }
            _ => {
                ctx.emit_line("for i in 0..len {");
                ctx.indent();
                ctx.emit_line("output[i] = input[i].max(0.0);");
                ctx.dedent();
                ctx.emit_line("}");
            }
        }
    }

    /// Generates matrix multiplication
    fn generate_matmul(&self, name: &str, ctx: &mut CodeGenContext) {
        ctx.emit_line(&format!("// Matrix multiplication: {}", name));
        ctx.emit_line("// Blocked matrix multiplication for cache efficiency");
        ctx.emit_line("const BLOCK_SIZE: usize = 64;");
        ctx.emit_line("");
        ctx.emit_line("for i0 in (0..m).step_by(BLOCK_SIZE) {");
        ctx.indent();
        ctx.emit_line("for j0 in (0..n).step_by(BLOCK_SIZE) {");
        ctx.indent();
        ctx.emit_line("for k0 in (0..k).step_by(BLOCK_SIZE) {");
        ctx.indent();
        ctx.emit_line("let i_end = (i0 + BLOCK_SIZE).min(m);");
        ctx.emit_line("let j_end = (j0 + BLOCK_SIZE).min(n);");
        ctx.emit_line("let k_end = (k0 + BLOCK_SIZE).min(k);");
        ctx.emit_line("");
        ctx.emit_line("for i in i0..i_end {");
        ctx.indent();
        ctx.emit_line("for j in j0..j_end {");
        ctx.indent();
        ctx.emit_line("let mut sum = 0.0;");
        ctx.emit_line("for kk in k0..k_end {");
        ctx.indent();
        ctx.emit_line("sum += a[i * k + kk] * b[kk * n + j];");
        ctx.dedent();
        ctx.emit_line("}");
        ctx.emit_line("c[i * n + j] += sum;");
        ctx.dedent();
        ctx.emit_line("}");
        ctx.dedent();
        ctx.emit_line("}");
        ctx.dedent();
        ctx.emit_line("}");
        ctx.dedent();
        ctx.emit_line("}");
        ctx.dedent();
        ctx.emit_line("}");
    }

    /// Generates 2D convolution
    fn generate_conv2d(&self, name: &str, ctx: &mut CodeGenContext) {
        ctx.emit_line(&format!("// 2D Convolution: {}", name));
        ctx.emit_line("// im2col + GEMM implementation");
        ctx.emit_line("");
        ctx.emit_line("// 1. Transform input using im2col");
        ctx.emit_line("// 2. Perform GEMM (General Matrix Multiply)");
        ctx.emit_line("// 3. Reshape output");
        ctx.emit_line("");
        ctx.emit_line("// TODO: Implement im2col transformation");
        ctx.emit_line("// TODO: Call optimized GEMM kernel");
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn generate(&self, graph: &ComputeGraph, ctx: &mut CodeGenContext) -> Result<()> {
        // Generate module header
        ctx.emit_line("// Auto-generated by RUML Compiler");
        ctx.emit_line("// Target: CPU");
        ctx.emit_line(&format!("// SIMD: {}", self.simd));
        ctx.emit_line("");
        ctx.emit_line("#![allow(unused)]");
        ctx.emit_line("");

        // Generate imports
        ctx.emit_line("use std::slice;");
        ctx.emit_line("");

        // Generate main inference function
        ctx.emit_line("pub fn inference(inputs: &[&[f32]]) -> Vec<Vec<f32>> {");
        ctx.indent();

        // Generate operations in topological order
        let topo_order = graph.topological_order();

        for node_idx in topo_order {
            if let Some(node) = graph.node(node_idx) {
                match node {
                    Node::Input { name, .. } => {
                        ctx.emit_line(&format!("// Input: {}", name));
                    }
                    Node::Operation(op) => {
                        self.generate_operation(&op.op_type, &op.name, ctx);
                        ctx.emit_line("");
                    }
                    Node::Output { name } => {
                        ctx.emit_line(&format!("// Output: {}", name));
                    }
                    Node::Constant { name, .. } => {
                        ctx.emit_line(&format!("// Constant: {}", name));
                    }
                }
            }
        }

        ctx.emit_line("vec![]");
        ctx.dedent();
        ctx.emit_line("}");

        Ok(())
    }

    fn supports_target(&self, target: &Target) -> bool {
        matches!(target.arch, ruml_codegen::Arch::X86_64 | ruml_codegen::Arch::AArch64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruml_codegen::Target;
    use ruml_core::{DataType, Operation, OperationType, Shape, TensorInfo};

    #[test]
    fn test_cpu_backend_generation() {
        let backend = CpuBackend::with_simd(SimdISA::AVX2);
        let mut graph = ComputeGraph::new();

        let input = graph.add_input(
            "input",
            TensorInfo::new(DataType::Float32, Shape::from(vec![1, 3, 224, 224])),
        );

        let relu = graph.add_operation(Operation::new(OperationType::Relu, "relu1"));
        graph.connect(input, relu);
        graph.add_output("output", relu);

        let target = Target::host();
        let mut ctx = CodeGenContext::new(target);

        backend.generate(&graph, &mut ctx).unwrap();

        assert!(!ctx.source.is_empty());
        assert!(ctx.source.contains("inference"));
    }
}

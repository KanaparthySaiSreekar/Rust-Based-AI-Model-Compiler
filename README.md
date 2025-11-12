# RUML - Rust AI Model Compiler & Optimization Framework

A high-performance model compilation and optimization toolchain written in Rust. RUML parses neural network definitions (ONNX, PyTorch) and compiles them into highly optimized Rust code or bytecode for target hardware.

## Features

- **Multi-Format Support**: Parse ONNX models (PyTorch support planned)
- **Graph Optimization**: Advanced optimization passes including:
  - Constant folding
  - Dead code elimination
  - Operator fusion (Conv+ReLU, element-wise ops)
  - Common subexpression elimination
  - Layout optimization (NCHW/NHWC, AoS/SoA)
- **Multi-Backend Code Generation**:
  - CPU with SIMD (AVX, AVX2, AVX-512, ARM Neon)
  - GPU support (CUDA, Metal, Vulkan - planned)
  - WebGPU for browser deployment (planned)
- **Cross-Platform**: Target multiple architectures (x86_64, ARM, WASM)
- **Runtime Interpreter**: Built-in graph executor for testing and debugging
- **CLI Tool**: Easy-to-use command-line interface

## Architecture

RUML is organized as a multi-crate workspace:

```
ruml-core       - Core IR and computation graph data structures
ruml-onnx       - ONNX model parser
ruml-optimizer  - Graph optimization passes
ruml-codegen    - Code generation framework with backend abstraction
ruml-backends   - Backend implementations (CPU, GPU, etc.)
ruml-runtime    - Runtime execution engine
ruml-cli        - Command-line interface
```

## Installation

### From Source

```bash
git clone https://github.com/KanaparthySaiSreekar/Rust-Based-AI-Model-Compiler.git
cd Rust-Based-AI-Model-Compiler
cargo build --release
```

The binary will be available at `target/release/ruml`.

### Using Cargo

```bash
cargo install --path crates/ruml-cli
```

## Quick Start

### Compile a Model

Compile an ONNX model to optimized Rust code:

```bash
ruml compile \
  --input model.onnx \
  --output model.rs \
  --arch x86_64 \
  --simd avx2 \
  --opt-level 2
```

### Optimize a Model

Run optimization passes on a model:

```bash
ruml optimize \
  --input model.onnx \
  --output optimized_model.json \
  --opt-level 3
```

### Analyze a Model

Print model statistics and structure:

```bash
ruml info --input model.onnx
```

### Benchmark a Model

Benchmark model inference performance:

```bash
ruml benchmark \
  --input model.onnx \
  --warmup 10 \
  --iterations 100
```

## Usage Examples

### Programmatic Usage

```rust
use ruml_core::{ComputeGraph, DataType, Shape, TensorInfo};
use ruml_onnx::OnnxParser;
use ruml_optimizer::{optimize, OptLevel};
use ruml_backends::CpuBackend;
use ruml_codegen::{CodeGenerator, Target, SimdISA};

fn main() -> anyhow::Result<()> {
    // Parse ONNX model
    let parser = OnnxParser::new();
    let mut graph = parser.parse_file("model.onnx")?;

    // Optimize the graph
    optimize(&mut graph, OptLevel::O2)?;

    // Generate optimized code
    let backend = Box::new(CpuBackend::with_simd(SimdISA::AVX2));
    let target = Target::host();
    let codegen = CodeGenerator::new(backend, target);

    let output = codegen.generate(&graph)?;
    std::fs::write("model.rs", output.source)?;

    Ok(())
}
```

### Runtime Execution

```rust
use ruml_runtime::Executor;
use ruml_core::{Value, TensorValue, Shape};
use std::collections::HashMap;

fn main() -> anyhow::Result<()> {
    let parser = ruml_onnx::OnnxParser::new();
    let graph = parser.parse_file("model.onnx")?;

    let executor = Executor::new();

    // Create input tensors
    let mut inputs = HashMap::new();
    inputs.insert(
        "input".to_string(),
        Value::Tensor(TensorValue::from_f32(
            Shape::from(vec![1, 3, 224, 224]),
            vec![0.0; 1 * 3 * 224 * 224],
        )),
    );

    // Execute the graph
    let outputs = executor.execute(&graph, inputs)?;

    // Access results
    for (name, value) in outputs {
        println!("Output {}: {:?}", name, value);
    }

    Ok(())
}
```

## Optimization Levels

- **O0**: No optimization
- **O1**: Basic optimizations (dead code elimination, constant folding)
- **O2**: Moderate optimizations (adds operator fusion)
- **O3**: Aggressive optimizations (multiple passes until convergence)

## Supported Operations

### Arithmetic
Add, Sub, Mul, Div, Neg, Abs, Sqrt, Exp, Log, Pow

### Activation Functions
ReLU, Sigmoid, Tanh, Softmax, LeakyReLU, ELU, SELU, GELU

### Matrix Operations
MatMul, Transpose

### Convolution
Conv2D, Conv3D

### Pooling
MaxPool, AvgPool, GlobalAvgPool, GlobalMaxPool

### Normalization
BatchNorm, LayerNorm, InstanceNorm

### Shape Operations
Reshape, Flatten, Squeeze, Unsqueeze, Concat, Split, Slice, Gather

### Reduction
ReduceSum, ReduceMean, ReduceMax, ReduceMin

## Target Platforms

### Architectures
- x86_64 (with SSE2, SSE4.2, AVX, AVX2, AVX-512)
- AArch64 (with Neon)
- WASM32/WASM64

### Operating Systems
- Linux
- Windows
- macOS
- iOS
- Android

### Accelerators
- CPU (SIMD optimized)
- CUDA (planned)
- Metal (planned)
- Vulkan (planned)
- OpenCL (planned)
- WebGPU (planned)

## Technical Highlights

### Graph Optimization

RUML implements sophisticated compiler optimizations:

- **Constant Folding**: Evaluates constant operations at compile time
- **Dead Code Elimination**: Removes unused computations
- **Operator Fusion**: Combines operations to reduce memory traffic
  - Conv + BatchNorm + ReLU fusion
  - Element-wise operation chaining
- **Layout Optimization**: Chooses optimal memory layouts for target hardware

### SIMD Code Generation

The CPU backend generates highly optimized SIMD code:

```rust
// AVX2 example for element-wise addition
unsafe {
    use std::arch::x86_64::*;
    let a = _mm256_loadu_ps(input_a.as_ptr().add(i));
    let b = _mm256_loadu_ps(input_b.as_ptr().add(i));
    let result = _mm256_add_ps(a, b);
    _mm256_storeu_ps(output.as_mut_ptr().add(i), result);
}
```

### Memory Efficiency

- Blocked matrix multiplication for cache efficiency
- im2col + GEMM for convolutions
- Minimal memory allocations during inference

## Development Roadmap

### Short Term
- [x] Core IR and graph representation
- [x] ONNX parser
- [x] Basic optimization passes
- [x] CPU backend with SIMD
- [x] Runtime interpreter
- [x] CLI tool
- [ ] Comprehensive test suite
- [ ] Performance benchmarks

### Medium Term
- [ ] PyTorch model support
- [ ] TensorFlow Lite support
- [ ] GPU backends (CUDA, Metal)
- [ ] Quantization support (INT8, INT4)
- [ ] Dynamic shape support
- [ ] WebGPU backend for browser deployment

### Long Term
- [ ] Custom operator plugins
- [ ] AutoTuning for optimal kernel selection
- [ ] Distributed inference support
- [ ] Model versioning and deployment tools
- [ ] Integration with training frameworks
- [ ] Support for emerging hardware (NPUs, TPUs, FPGAs)

## Performance

RUML aims to provide competitive performance with established frameworks:

- **Zero-copy operations** where possible
- **Parallel execution** using Rayon
- **Cache-friendly memory layouts**
- **Vectorized operations** with SIMD intrinsics
- **Fused kernels** to minimize memory traffic

Benchmarks coming soon!

## Contributing

Contributions are welcome! Areas where help is needed:

- Additional backend implementations (CUDA, Metal, Vulkan)
- More optimization passes
- Model format parsers (PyTorch, TensorFlow)
- Performance benchmarks
- Documentation and examples
- Bug reports and feature requests

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

## Acknowledgments

Inspired by:
- [TVM](https://tvm.apache.org/) - End-to-end machine learning compiler framework
- [Glow](https://github.com/pytorch/glow) - Machine learning compiler for hardware accelerators
- [MLIR](https://mlir.llvm.org/) - Multi-Level Intermediate Representation
- [ONNX Runtime](https://onnxruntime.ai/) - Cross-platform inference engine

## Citation

If you use RUML in your research, please cite:

```bibtex
@software{ruml2024,
  title = {RUML: Rust AI Model Compiler \& Optimization Framework},
  author = {Rust AI Model Compiler Contributors},
  year = {2024},
  url = {https://github.com/KanaparthySaiSreekar/Rust-Based-AI-Model-Compiler}
}
```

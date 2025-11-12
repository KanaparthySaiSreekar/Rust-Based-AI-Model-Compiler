# RUML Architecture

This document describes the architecture and design decisions of the Rust AI Model Compiler (RUML).

## Overview

RUML is designed as a modular, extensible compiler framework for neural network models. The architecture follows a traditional compiler pipeline:

```
Input Model → Parser → IR → Optimizer → Code Generator → Target Code
```

## Component Architecture

### 1. Core IR (`ruml-core`)

The core crate provides the fundamental data structures:

#### Computation Graph
- **DAG Representation**: Uses `petgraph` for directed acyclic graph structure
- **Node Types**: Input, Operation, Output, Constant
- **Edge Types**: Data flow edges with shape/type information
- **Topological Ordering**: For sequential execution

#### Type System
- **DataType**: Support for float32, float64, int8-64, bool
- **Shape**: Dynamic and static dimensions with broadcasting support
- **TensorInfo**: Metadata without actual data

#### Operation Types
Extensive set of neural network operations:
- Element-wise operations
- Matrix operations
- Convolutions
- Pooling
- Normalization
- Activations
- Shape manipulations
- Reductions

### 2. Model Parsers (`ruml-onnx`)

Converts external model formats to RUML IR:

- **ONNX Support**: Primary format, using protobuf definitions
- **Shape Inference**: Propagates shapes through the graph
- **Validation**: Ensures graph correctness

Future: PyTorch, TensorFlow Lite

### 3. Optimization Engine (`ruml-optimizer`)

Graph-level optimizations using a pass manager architecture:

#### Optimization Passes

**Dead Code Elimination (DCE)**
- Marks live nodes starting from outputs
- Removes unreachable operations
- Iterates until fixed point

**Constant Folding**
- Evaluates constant operations at compile time
- Reduces runtime computation
- Propagates constant values

**Operator Fusion**
- Fuses compatible operations:
  - Conv + BatchNorm + ReLU
  - Element-wise operation chains
- Reduces memory traffic
- Improves cache locality

**Common Subexpression Elimination (CSE)**
- Identifies redundant computations
- Shares results between operations

**Layout Optimization**
- Chooses optimal memory layout (NCHW vs NHWC)
- Platform-specific optimizations
- Minimizes layout transformations

#### Pass Manager
- Runs passes until convergence
- Configurable optimization levels (O0-O3)
- Validates graph after each pass

### 4. Code Generation (`ruml-codegen`)

Backend-agnostic code generation framework:

#### Target Specification
- **Architecture**: x86_64, AArch64, WASM
- **OS**: Linux, Windows, macOS, iOS, Android
- **SIMD**: AVX, AVX2, AVX-512, Neon
- **Accelerators**: CUDA, Metal, Vulkan (planned)

#### Code Generation Context
- Source code accumulation
- Indentation management
- Metadata tracking

#### Backend Trait
Interface for implementing code generators:
```rust
trait Backend {
    fn name(&self) -> &str;
    fn generate(&self, graph: &ComputeGraph, ctx: &mut CodeGenContext) -> Result<()>;
    fn supports_target(&self, target: &Target) -> bool;
}
```

### 5. Backend Implementations (`ruml-backends`)

#### CPU Backend
Generates optimized CPU code with SIMD support:

**SIMD Strategy**
- Vectorized loops with remainder handling
- Platform-specific intrinsics:
  - x86_64: SSE, AVX, AVX2, AVX-512
  - AArch64: Neon
- Fallback scalar implementation

**Memory Optimization**
- Blocked matrix multiplication (cache tiling)
- Aligned memory access
- Prefetching hints

**Operations**
- Element-wise: Add, Mul, ReLU (vectorized)
- Matrix: Blocked GEMM
- Convolution: im2col + GEMM

#### GPU Backends (Planned)
- CUDA: Direct kernel generation
- Metal: MSL shader generation
- Vulkan: SPIR-V generation

### 6. Runtime Engine (`ruml-runtime`)

Interpreter for testing and debugging:

#### Execution Engine
- Sequential and parallel execution modes
- Value storage and management
- Topological execution order

#### Operation Implementations
- Reference implementations for all operations
- Used for validation and testing
- Not optimized for performance

### 7. CLI Tool (`ruml-cli`)

User-facing command-line interface:

#### Commands
- **compile**: Model → Optimized Code
- **optimize**: Model → Optimized Model
- **info**: Model analysis and statistics
- **benchmark**: Performance measurement

## Data Flow

### Compilation Pipeline

```
1. Parse ONNX Model
   ↓
2. Convert to RUML IR
   ↓
3. Shape Inference
   ↓
4. Graph Validation
   ↓
5. Optimization Passes
   ↓
6. Backend Selection
   ↓
7. Code Generation
   ↓
8. Output Rust Code
```

### Runtime Execution

```
1. Load Computation Graph
   ↓
2. Initialize Value Storage
   ↓
3. Set Input Tensors
   ↓
4. Topological Traversal
   ↓
5. Execute Operations
   ↓
6. Collect Outputs
```

## Design Principles

### 1. Modularity
Each crate has a single, well-defined responsibility. This enables:
- Independent development
- Easy testing
- Flexible composition

### 2. Extensibility
New components can be added without modifying existing code:
- Custom backends via trait implementation
- Custom optimization passes
- New operation types

### 3. Safety
Leveraging Rust's safety guarantees:
- Memory safety without garbage collection
- Thread safety for parallel execution
- Type safety for tensor operations

### 4. Performance
Multiple optimization strategies:
- Compile-time optimizations (constant folding)
- Graph-level optimizations (fusion, DCE)
- Code-level optimizations (SIMD, blocking)

### 5. Portability
Cross-platform support from the start:
- Abstract target specifications
- Platform-specific code generation
- Conditional compilation

## Memory Management

### IR Level
- **Arc for Sharing**: Tensors use `Arc<Vec<u8>>` for efficient sharing
- **Zero-Copy**: Graph transformations avoid data copying
- **Lazy Allocation**: Allocate only when needed

### Generated Code Level
- **Stack Allocation**: For small tensors
- **Arena Allocation**: For temporary buffers
- **Pooling**: Reuse buffers across operations

## Error Handling

Consistent error handling using `thiserror`:

```rust
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("...")]
    SpecificError(String),
}
```

Propagate errors with context using `anyhow`.

## Testing Strategy

### Unit Tests
- Per-module tests in each crate
- Operation correctness
- Shape inference
- Optimization passes

### Integration Tests
- End-to-end compilation
- Runtime execution
- Backend validation

### Property Tests
- Graph transformations preserve semantics
- Optimization correctness

### Benchmarks
- Operation performance
- Compilation time
- Generated code efficiency

## Future Directions

### Quantization
- INT8, INT4, binary weights
- Quantization-aware training integration
- Mixed precision

### Dynamic Shapes
- Runtime shape resolution
- Dynamic dispatch
- Shape constraints

### Auto-tuning
- Kernel selection based on profiling
- Hardware-specific optimization
- Adaptive execution

### Distributed Execution
- Model parallelism
- Data parallelism
- Pipeline parallelism

### Training Support
- Automatic differentiation
- Gradient computation
- Optimizer integration

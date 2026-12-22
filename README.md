# RUML

An experimental machine learning model compiler in Rust: a computation graph, an optimizer, a runtime, and a code generator that turns the graph into Rust source.

## How it fits together

| Crate | Role |
|---|---|
| `ruml-core` | Graph, operations, tensors, shapes and shape inference |
| `ruml-onnx` | Import front end |
| `ruml-optimizer` | Optimization passes at levels 0 to 3 |
| `ruml-codegen` | Code generation and target description (architecture, SIMD) |
| `ruml-backends` | CPU backend that emits Rust code |
| `ruml-runtime` | Runs a graph directly |
| `ruml-cli` | The `ruml` command |

## Status

Work in progress. The workspace compiles and the structure is in place, but these parts are not finished:

- **ONNX import is a stub.** The parser returns a built-in sample graph (Conv, ReLU, MaxPool) and does not read the input file yet.
- **Some optimizer passes are outlines.** Constant folding, operator fusion and common subexpression elimination do not transform the graph yet.
- **Generated convolution code is incomplete.** The im2col and matrix multiply steps are still to do.
- There are no GPU backends.

## Build

```bash
cargo build --release
cargo install --path crates/ruml-cli
```

## Commands

```bash
ruml info      --input model.onnx
ruml optimize  --input model.onnx --output model.json --opt-level 3
ruml compile   --input model.onnx --output model.rs --arch x86_64 --simd avx2 --opt-level 2
ruml benchmark --input model.onnx --warmup 10 --iterations 100
```

Until ONNX import is written, every command works on the sample graph.

[examples/](examples/) shows how to use the crates as a library. See [CONTRIBUTING.md](CONTRIBUTING.md) to help.

## License

MIT or Apache 2.0, at your choice.

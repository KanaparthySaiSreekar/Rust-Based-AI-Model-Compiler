//! Example of compiling a model to optimized Rust code

use ruml_backends::CpuBackend;
use ruml_codegen::{CodeGenerator, SimdISA, Target};
use ruml_onnx::OnnxParser;
use ruml_optimizer::{optimize, OptLevel};

fn main() -> anyhow::Result<()> {
    println!("RUML Model Compilation Example");
    println!("==============================\n");

    // Parse ONNX model
    println!("1. Parsing ONNX model...");
    let parser = OnnxParser::new();
    let mut graph = parser.parse_file("model.onnx")?;

    println!("   Model parsed successfully!");
    println!("   - Nodes: {}", graph.node_count());
    println!("   - Edges: {}", graph.edge_count());
    println!();

    // Optimize the graph
    println!("2. Optimizing graph...");
    println!("   Running optimization passes...");
    optimize(&mut graph, OptLevel::O3)?;
    println!("   Optimization complete!\n");

    // Setup target
    println!("3. Setting up code generation...");
    let target = Target::host().with_simd(SimdISA::AVX2);
    println!("   Target: {}", target);

    let backend = Box::new(CpuBackend::with_simd(SimdISA::AVX2));
    println!("   Backend: CPU with AVX2 SIMD\n");

    // Generate code
    println!("4. Generating optimized code...");
    let codegen = CodeGenerator::new(backend, target);
    let output = codegen.generate(&graph)?;

    // Save to file
    let output_path = "generated_model.rs";
    std::fs::write(output_path, &output.source)?;

    println!("   Code generated successfully!");
    println!("   Output saved to: {}", output_path);
    println!("   Code size: {} bytes\n", output.source.len());

    // Print a snippet of the generated code
    println!("5. Generated code preview:");
    println!("   ---");
    let lines: Vec<&str> = output.source.lines().take(20).collect();
    for line in lines {
        println!("   {}", line);
    }
    println!("   ...");
    println!("   (See {} for full code)", output_path);

    Ok(())
}

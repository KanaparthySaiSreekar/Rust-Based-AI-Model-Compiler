//! RUML Command Line Interface
//!
//! A CLI tool for compiling and optimizing AI models with Rust.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ruml_backends::CpuBackend;
use ruml_codegen::{Accelerator, Arch, CodeGenerator, OS, SimdISA, Target};
use ruml_onnx::OnnxParser;
use ruml_optimizer::{optimize, OptLevel};
use std::path::PathBuf;
use tracing::{info, Level};
use tracing_subscriber::FmtSubscriber;

#[derive(Parser)]
#[command(
    name = "ruml",
    about = "Rust AI Model Compiler & Optimization Framework",
    version,
    long_about = "A model compilation and optimization toolchain in Rust that parses neural \
                  network definitions (ONNX, PyTorch) and compiles them into highly optimized \
                  Rust code or bytecode for target hardware."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Enable verbose logging
    #[arg(short, long, global = true)]
    verbose: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Compile a model to optimized Rust code
    Compile {
        /// Input model file (ONNX format)
        #[arg(short, long)]
        input: PathBuf,

        /// Output file for generated code
        #[arg(short, long)]
        output: PathBuf,

        /// Target architecture (x86_64, aarch64, wasm32)
        #[arg(short, long, default_value = "x86_64")]
        arch: String,

        /// Target OS (linux, windows, macos)
        #[arg(long, default_value = "linux")]
        os: String,

        /// SIMD instruction set (none, avx, avx2, neon)
        #[arg(short, long, default_value = "avx2")]
        simd: String,

        /// Optimization level (0, 1, 2, 3)
        #[arg(short = 'O', long, default_value = "2")]
        opt_level: u8,

        /// Backend (cpu, cuda, metal)
        #[arg(short, long, default_value = "cpu")]
        backend: String,
    },

    /// Optimize a model graph
    Optimize {
        /// Input model file (ONNX format)
        #[arg(short, long)]
        input: PathBuf,

        /// Output file for optimized model
        #[arg(short, long)]
        output: PathBuf,

        /// Optimization level (0, 1, 2, 3)
        #[arg(short = 'O', long, default_value = "2")]
        opt_level: u8,
    },

    /// Analyze a model and print statistics
    Info {
        /// Input model file (ONNX format)
        #[arg(short, long)]
        input: PathBuf,
    },

    /// Benchmark a model
    Benchmark {
        /// Input model file (ONNX format)
        #[arg(short, long)]
        input: PathBuf,

        /// Number of warmup iterations
        #[arg(long, default_value = "10")]
        warmup: usize,

        /// Number of benchmark iterations
        #[arg(long, default_value = "100")]
        iterations: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // Setup logging
    let log_level = if cli.verbose { Level::DEBUG } else { Level::INFO };
    let subscriber = FmtSubscriber::builder()
        .with_max_level(log_level)
        .finish();
    tracing::subscriber::set_global_default(subscriber)
        .expect("Failed to set tracing subscriber");

    match cli.command {
        Commands::Compile {
            input,
            output,
            arch,
            os,
            simd,
            opt_level,
            backend,
        } => compile_command(input, output, &arch, &os, &simd, opt_level, &backend)?,

        Commands::Optimize {
            input,
            output,
            opt_level,
        } => optimize_command(input, output, opt_level)?,

        Commands::Info { input } => info_command(input)?,

        Commands::Benchmark {
            input,
            warmup,
            iterations,
        } => benchmark_command(input, warmup, iterations)?,
    }

    Ok(())
}

fn compile_command(
    input: PathBuf,
    output: PathBuf,
    arch: &str,
    os: &str,
    simd: &str,
    opt_level: u8,
    backend: &str,
) -> Result<()> {
    info!("Compiling model: {:?}", input);

    // Parse the model
    let parser = OnnxParser::new();
    let mut graph = parser
        .parse_file(&input)
        .context("Failed to parse ONNX model")?;

    info!("Model parsed successfully");
    info!("Graph: {} nodes, {} edges", graph.node_count(), graph.edge_count());

    // Optimize the graph
    let opt_level = match opt_level {
        0 => OptLevel::O0,
        1 => OptLevel::O1,
        2 => OptLevel::O2,
        3 => OptLevel::O3,
        _ => OptLevel::O2,
    };

    info!("Optimizing with level: {:?}", opt_level);
    optimize(&mut graph, opt_level).context("Failed to optimize graph")?;
    info!("Optimization complete");

    // Setup target
    let target_arch = match arch {
        "x86_64" => Arch::X86_64,
        "aarch64" => Arch::AArch64,
        "wasm32" => Arch::Wasm32,
        _ => Arch::X86_64,
    };

    let target_os = match os {
        "linux" => OS::Linux,
        "windows" => OS::Windows,
        "macos" => OS::MacOS,
        _ => OS::Linux,
    };

    let simd_isa = match simd {
        "none" => SimdISA::None,
        "avx" => SimdISA::AVX,
        "avx2" => SimdISA::AVX2,
        "avx512" => SimdISA::AVX512,
        "neon" => SimdISA::Neon,
        _ => SimdISA::AVX2,
    };

    let target = Target::new(target_arch, target_os).with_simd(simd_isa);

    info!("Target: {}", target);

    // Select backend
    let backend: Box<dyn ruml_codegen::Backend> = match backend {
        "cpu" => Box::new(CpuBackend::with_simd(simd_isa)),
        _ => {
            anyhow::bail!("Unsupported backend: {}", backend);
        }
    };

    // Generate code
    info!("Generating code...");
    let codegen = CodeGenerator::new(backend, target);
    codegen
        .generate_to_file(&graph, &output)
        .context("Failed to generate code")?;

    info!("Code generated successfully: {:?}", output);

    Ok(())
}

fn optimize_command(input: PathBuf, output: PathBuf, opt_level: u8) -> Result<()> {
    info!("Optimizing model: {:?}", input);

    // Parse the model
    let parser = OnnxParser::new();
    let mut graph = parser
        .parse_file(&input)
        .context("Failed to parse ONNX model")?;

    info!("Model parsed successfully");
    info!("Original graph: {} nodes, {} edges", graph.node_count(), graph.edge_count());

    // Optimize
    let opt_level = match opt_level {
        0 => OptLevel::O0,
        1 => OptLevel::O1,
        2 => OptLevel::O2,
        3 => OptLevel::O3,
        _ => OptLevel::O2,
    };

    optimize(&mut graph, opt_level).context("Failed to optimize graph")?;

    info!("Optimized graph: {} nodes, {} edges", graph.node_count(), graph.edge_count());

    // Serialize optimized graph metadata
    let metadata = serde_json::json!({
        "node_count": graph.node_count(),
        "edge_count": graph.edge_count(),
        "inputs": graph.inputs().len(),
        "outputs": graph.outputs().len(),
        "metadata": graph.metadata,
    });

    let json = serde_json::to_string_pretty(&metadata).context("Failed to serialize metadata")?;
    std::fs::write(&output, json).context("Failed to write output file")?;

    info!("Optimization metadata saved to: {:?}", output);

    Ok(())
}

fn info_command(input: PathBuf) -> Result<()> {
    info!("Analyzing model: {:?}", input);

    // Parse the model
    let parser = OnnxParser::new();
    let graph = parser
        .parse_file(&input)
        .context("Failed to parse ONNX model")?;

    // Print statistics
    println!("\n=== Model Information ===");
    println!("Nodes: {}", graph.node_count());
    println!("Edges: {}", graph.edge_count());
    println!("Inputs: {}", graph.inputs().len());
    println!("Outputs: {}", graph.outputs().len());

    println!("\n=== Input Nodes ===");
    for &input_idx in graph.inputs() {
        if let Some(node) = graph.node(input_idx) {
            println!("  {}", node.name());
        }
    }

    println!("\n=== Output Nodes ===");
    for &output_idx in graph.outputs() {
        if let Some(node) = graph.node(output_idx) {
            println!("  {}", node.name());
        }
    }

    println!("\n=== Operations ===");
    let mut op_counts = std::collections::HashMap::new();
    for (_, node) in graph.nodes() {
        if let ruml_core::Node::Operation(op) = node {
            *op_counts.entry(format!("{:?}", op.op_type)).or_insert(0) += 1;
        }
    }

    for (op_type, count) in op_counts.iter() {
        println!("  {}: {}", op_type, count);
    }

    Ok(())
}

fn benchmark_command(input: PathBuf, warmup: usize, iterations: usize) -> Result<()> {
    info!("Benchmarking model: {:?}", input);

    // Parse the model
    let parser = OnnxParser::new();
    let graph = parser
        .parse_file(&input)
        .context("Failed to parse ONNX model")?;

    info!("Model parsed successfully");

    // Create dummy inputs
    let mut inputs = std::collections::HashMap::new();
    for &input_idx in graph.inputs() {
        if let Some(ruml_core::Node::Input { name, info }) = graph.node(input_idx) {
            // Create dummy tensor with zeros
            if let Some(num_elements) = info.shape.num_elements() {
                let data = vec![0.0f32; num_elements];
                let tensor = ruml_core::TensorValue::from_f32(info.shape.clone(), data);
                inputs.insert(name.clone(), ruml_core::Value::Tensor(tensor));
            }
        }
    }

    let executor = ruml_runtime::Executor::new();

    // Warmup
    info!("Warming up ({} iterations)...", warmup);
    for _ in 0..warmup {
        let _ = executor.execute(&graph, inputs.clone());
    }

    // Benchmark
    info!("Running benchmark ({} iterations)...", iterations);
    let start = std::time::Instant::now();

    for _ in 0..iterations {
        let _ = executor.execute(&graph, inputs.clone());
    }

    let elapsed = start.elapsed();
    let avg_time = elapsed.as_secs_f64() / iterations as f64;

    println!("\n=== Benchmark Results ===");
    println!("Total time: {:.3}s", elapsed.as_secs_f64());
    println!("Iterations: {}", iterations);
    println!("Average time per iteration: {:.3}ms", avg_time * 1000.0);
    println!("Throughput: {:.2} inferences/sec", 1.0 / avg_time);

    Ok(())
}

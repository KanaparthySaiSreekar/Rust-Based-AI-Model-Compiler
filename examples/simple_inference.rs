//! Simple inference example using RUML runtime

use ruml_core::{Shape, TensorValue, Value};
use ruml_onnx::OnnxParser;
use ruml_runtime::Executor;
use std::collections::HashMap;

fn main() -> anyhow::Result<()> {
    println!("RUML Simple Inference Example");
    println!("==============================\n");

    // Parse ONNX model
    println!("1. Parsing model...");
    let parser = OnnxParser::new();
    let graph = parser.parse_file("model.onnx")?;

    println!("   Model loaded successfully!");
    println!("   - Nodes: {}", graph.node_count());
    println!("   - Edges: {}", graph.edge_count());
    println!();

    // Create executor
    println!("2. Creating executor...");
    let executor = Executor::new();
    println!("   Executor ready!\n");

    // Prepare inputs
    println!("3. Preparing inputs...");
    let mut inputs = HashMap::new();

    // Create a dummy input tensor (1x3x224x224 for typical image models)
    let input_data = vec![0.5f32; 1 * 3 * 224 * 224];
    let input_tensor = TensorValue::from_f32(Shape::from(vec![1, 3, 224, 224]), input_data);

    inputs.insert("input".to_string(), Value::Tensor(input_tensor));
    println!("   Input prepared!\n");

    // Run inference
    println!("4. Running inference...");
    let start = std::time::Instant::now();
    let outputs = executor.execute(&graph, inputs)?;
    let elapsed = start.elapsed();

    println!("   Inference complete in {:.2}ms\n", elapsed.as_secs_f64() * 1000.0);

    // Print outputs
    println!("5. Results:");
    for (name, value) in outputs {
        match value {
            Value::Tensor(tensor) => {
                println!("   Output '{}': shape={}, dtype={}",
                    name, tensor.shape, tensor.dtype);
            }
            _ => {
                println!("   Output '{}': {:?}", name, value);
            }
        }
    }

    Ok(())
}

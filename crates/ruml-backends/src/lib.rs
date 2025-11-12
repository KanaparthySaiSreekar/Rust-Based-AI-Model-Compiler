//! Backend implementations for RUML code generation
//!
//! This crate provides concrete backend implementations:
//! - CPU with SIMD (AVX, AVX2, AVX-512, Neon)
//! - GPU backends (CUDA, Metal, Vulkan)
//! - WebGPU for browser deployment

pub mod cpu;

pub use cpu::CpuBackend;

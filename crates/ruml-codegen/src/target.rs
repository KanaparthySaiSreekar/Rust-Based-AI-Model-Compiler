//! Target platform definitions

use serde::{Deserialize, Serialize};
use std::fmt;

/// Target architecture
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Arch {
    X86_64,
    AArch64,
    Wasm32,
    Wasm64,
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Arch::X86_64 => write!(f, "x86_64"),
            Arch::AArch64 => write!(f, "aarch64"),
            Arch::Wasm32 => write!(f, "wasm32"),
            Arch::Wasm64 => write!(f, "wasm64"),
        }
    }
}

/// Target operating system
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OS {
    Linux,
    Windows,
    MacOS,
    iOS,
    Android,
    Wasm,
}

impl fmt::Display for OS {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OS::Linux => write!(f, "linux"),
            OS::Windows => write!(f, "windows"),
            OS::MacOS => write!(f, "macos"),
            OS::iOS => write!(f, "ios"),
            OS::Android => write!(f, "android"),
            OS::Wasm => write!(f, "wasm"),
        }
    }
}

/// Hardware accelerator type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Accelerator {
    None,
    CUDA,
    Metal,
    Vulkan,
    OpenCL,
    WebGPU,
}

impl fmt::Display for Accelerator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Accelerator::None => write!(f, "none"),
            Accelerator::CUDA => write!(f, "cuda"),
            Accelerator::Metal => write!(f, "metal"),
            Accelerator::Vulkan => write!(f, "vulkan"),
            Accelerator::OpenCL => write!(f, "opencl"),
            Accelerator::WebGPU => write!(f, "webgpu"),
        }
    }
}

/// SIMD instruction set
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SimdISA {
    None,
    SSE2,
    SSE4_2,
    AVX,
    AVX2,
    AVX512,
    Neon,
}

impl fmt::Display for SimdISA {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimdISA::None => write!(f, "none"),
            SimdISA::SSE2 => write!(f, "sse2"),
            SimdISA::SSE4_2 => write!(f, "sse4.2"),
            SimdISA::AVX => write!(f, "avx"),
            SimdISA::AVX2 => write!(f, "avx2"),
            SimdISA::AVX512 => write!(f, "avx512"),
            SimdISA::Neon => write!(f, "neon"),
        }
    }
}

/// Target platform specification
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Target {
    pub arch: Arch,
    pub os: OS,
    pub accelerator: Accelerator,
    pub simd: SimdISA,
}

impl Target {
    /// Creates a new target
    pub fn new(arch: Arch, os: OS) -> Self {
        Self {
            arch,
            os,
            accelerator: Accelerator::None,
            simd: SimdISA::None,
        }
    }

    /// Creates a target with SIMD support
    pub fn with_simd(mut self, simd: SimdISA) -> Self {
        self.simd = simd;
        self
    }

    /// Creates a target with accelerator support
    pub fn with_accelerator(mut self, accelerator: Accelerator) -> Self {
        self.accelerator = accelerator;
        self
    }

    /// Returns the current host target
    pub fn host() -> Self {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        return Self::new(Arch::X86_64, OS::Linux)
            .with_simd(SimdISA::AVX2);

        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        return Self::new(Arch::X86_64, OS::Windows)
            .with_simd(SimdISA::AVX2);

        #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
        return Self::new(Arch::X86_64, OS::MacOS)
            .with_simd(SimdISA::AVX2);

        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        return Self::new(Arch::AArch64, OS::Linux)
            .with_simd(SimdISA::Neon);

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        return Self::new(Arch::AArch64, OS::MacOS)
            .with_simd(SimdISA::Neon);

        #[cfg(target_arch = "wasm32")]
        return Self::new(Arch::Wasm32, OS::Wasm);

        // Fallback
        #[cfg(not(any(
            all(target_arch = "x86_64", target_os = "linux"),
            all(target_arch = "x86_64", target_os = "windows"),
            all(target_arch = "x86_64", target_os = "macos"),
            all(target_arch = "aarch64", target_os = "linux"),
            all(target_arch = "aarch64", target_os = "macos"),
            target_arch = "wasm32"
        )))]
        return Self::new(Arch::X86_64, OS::Linux);
    }

    /// Converts to a target triple string
    pub fn to_triple(&self) -> TargetTriple {
        TargetTriple(format!("{}-{}", self.arch, self.os))
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-{}", self.arch, self.os)?;
        if self.accelerator != Accelerator::None {
            write!(f, "-{}", self.accelerator)?;
        }
        if self.simd != SimdISA::None {
            write!(f, "+{}", self.simd)?;
        }
        Ok(())
    }
}

/// Target triple (arch-os-vendor format)
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TargetTriple(pub String);

impl fmt::Display for TargetTriple {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

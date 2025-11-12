# Contributing to RUML

Thank you for your interest in contributing to the Rust AI Model Compiler (RUML)! This document provides guidelines for contributing to the project.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/your-username/Rust-Based-AI-Model-Compiler.git
   cd Rust-Based-AI-Model-Compiler
   ```
3. **Create a branch** for your changes:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Development Setup

### Prerequisites
- Rust 1.70 or later
- Cargo
- Git

### Building the Project

```bash
# Build all crates
cargo build

# Build in release mode
cargo build --release

# Build specific crate
cargo build -p ruml-core
```

### Running Tests

```bash
# Run all tests
cargo test

# Run tests for specific crate
cargo test -p ruml-core

# Run tests with output
cargo test -- --nocapture
```

### Code Formatting and Linting

```bash
# Format code
cargo fmt

# Check formatting
cargo fmt -- --check

# Run clippy
cargo clippy -- -D warnings
```

## Project Structure

```
crates/
  ruml-core/       - Core IR and data structures
  ruml-onnx/       - ONNX parser
  ruml-optimizer/  - Graph optimization passes
  ruml-codegen/    - Code generation framework
  ruml-backends/   - Backend implementations
  ruml-runtime/    - Runtime execution engine
  ruml-cli/        - Command-line interface

examples/          - Example code
docs/              - Documentation
```

## How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- Clear description of the bug
- Steps to reproduce
- Expected behavior
- Actual behavior
- System information (OS, Rust version)
- Relevant code snippets or error messages

### Suggesting Features

For feature requests, please create an issue with:
- Clear description of the feature
- Use case and motivation
- Proposed implementation (optional)
- Impact on existing functionality

### Code Contributions

#### Areas Needing Help

- **Backend Implementations**: CUDA, Metal, Vulkan backends
- **Model Parsers**: PyTorch, TensorFlow Lite support
- **Optimization Passes**: New optimization algorithms
- **Operations**: Additional operation implementations
- **Testing**: More comprehensive test coverage
- **Documentation**: Improving docs and examples
- **Benchmarks**: Performance benchmarks

#### Pull Request Process

1. **Write clean, documented code**
   - Follow Rust naming conventions
   - Add doc comments for public APIs
   - Include inline comments for complex logic

2. **Add tests**
   - Unit tests for new functionality
   - Integration tests for end-to-end features
   - Ensure all tests pass: `cargo test`

3. **Update documentation**
   - Update README if needed
   - Add/update doc comments
   - Update ARCHITECTURE.md for significant changes

4. **Format and lint**
   ```bash
   cargo fmt
   cargo clippy -- -D warnings
   ```

5. **Create a pull request**
   - Clear title and description
   - Reference related issues
   - Explain what changed and why
   - Include test results

6. **Code review**
   - Address review comments
   - Keep the PR focused and manageable
   - Be responsive to feedback

## Code Style

### Rust Style Guidelines

- Follow the [Rust Style Guide](https://doc.rust-lang.org/1.0.0/style/)
- Use `rustfmt` for automatic formatting
- Maximum line length: 100 characters
- Use meaningful variable names
- Prefer explicit types when it improves clarity

### Documentation

- All public APIs must have doc comments
- Use `///` for doc comments
- Include examples in doc comments when helpful:
  ```rust
  /// Parses an ONNX model from a file.
  ///
  /// # Examples
  ///
  /// ```
  /// let parser = OnnxParser::new();
  /// let graph = parser.parse_file("model.onnx")?;
  /// ```
  pub fn parse_file<P: AsRef<Path>>(&self, path: P) -> Result<ComputeGraph> {
      // ...
  }
  ```

### Error Handling

- Use `Result<T, Error>` for fallible operations
- Use `thiserror` for error types
- Provide context with error messages
- Use `anyhow` for application-level errors

### Testing

- Test file names should match source file names
- Use descriptive test names: `test_matmul_shape_inference`
- Use assertion macros: `assert_eq!`, `assert!`, `assert_matches!`
- Group related tests in modules

## Commit Messages

Follow the [Conventional Commits](https://www.conventionalcommits.org/) format:

```
<type>(<scope>): <subject>

<body>

<footer>
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting)
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

Examples:
```
feat(codegen): add CUDA backend support

Implement CUDA code generation backend with kernel fusion
and memory optimization.

Closes #123
```

```
fix(optimizer): correct constant folding for broadcasted operations

The constant folding pass was incorrectly handling operations with
broadcasted inputs. This fix ensures proper shape handling.

Fixes #456
```

## Release Process

(For maintainers)

1. Update version numbers in `Cargo.toml` files
2. Update CHANGELOG.md
3. Create a git tag: `git tag -a v0.1.0 -m "Release v0.1.0"`
4. Push tag: `git push origin v0.1.0`
5. Create GitHub release
6. Publish to crates.io: `cargo publish`

## Community

- Be respectful and inclusive
- Help others learn and grow
- Provide constructive feedback
- Follow the [Rust Code of Conduct](https://www.rust-lang.org/policies/code-of-conduct)

## Questions?

If you have questions, feel free to:
- Open an issue for discussion
- Reach out to maintainers
- Check existing documentation

Thank you for contributing to RUML!

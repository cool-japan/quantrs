# QuantRS2: Rust Quantum Computing Framework

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/cool-japan/quantrs)

| Crate | Crate Version | Python Package | Documentation |
|-------|--------------|---------------|---------------|
| **quantrs2-core** | [![Crates.io](https://img.shields.io/crates/v/quantrs2-core.svg)](https://crates.io/crates/quantrs2-core) | | [![Documentation](https://docs.rs/quantrs2-core/badge.svg)](https://docs.rs/quantrs2-core) |
| **quantrs2-circuit** | [![Crates.io](https://img.shields.io/crates/v/quantrs2-circuit.svg)](https://crates.io/crates/quantrs2-circuit) | | [![Documentation](https://docs.rs/quantrs2-circuit/badge.svg)](https://docs.rs/quantrs2-circuit) |
| **quantrs2-sim** | [![Crates.io](https://img.shields.io/crates/v/quantrs2-sim.svg)](https://crates.io/crates/quantrs2-sim) | | [![Documentation](https://docs.rs/quantrs2-sim/badge.svg)](https://docs.rs/quantrs2-sim) |
| **quantrs2-device** | [![Crates.io](https://img.shields.io/crates/v/quantrs2-device.svg)](https://crates.io/crates/quantrs2-device) | | [![Documentation](https://docs.rs/quantrs2-device/badge.svg)](https://docs.rs/quantrs2-device) |
| **quantrs2-ml** | [![Crates.io](https://img.shields.io/crates/v/quantrs2-ml.svg)](https://crates.io/crates/quantrs2-ml) | | [![Documentation](https://docs.rs/quantrs2-ml/badge.svg)](https://docs.rs/quantrs2-ml) |
| **quantrs2-anneal** | [![Crates.io](https://img.shields.io/crates/v/quantrs2-anneal.svg)](https://crates.io/crates/quantrs2-anneal) | | [![Documentation](https://docs.rs/quantrs2-anneal/badge.svg)](https://docs.rs/quantrs2-anneal) |
| **quantrs2-tytan** | [![Crates.io](https://img.shields.io/crates/v/quantrs2-tytan.svg)](https://crates.io/crates/quantrs2-tytan) | | [![Documentation](https://docs.rs/quantrs2-tytan/badge.svg)](https://docs.rs/quantrs2-tytan) |
| **quantrs2-py** | | [![PyPI](https://img.shields.io/pypi/v/quantrs2.svg)](https://pypi.org/project/quantrs2/) | |
| **quantrs2-symengine-pure** | [![Crates.io](https://img.shields.io/crates/v/quantrs2-symengine-pure.svg)](https://crates.io/crates/quantrs2-symengine-pure) | | [![Documentation](https://docs.rs/quantrs2-symengine-pure/badge.svg)](https://docs.rs/quantrs2-symengine-pure) |
| **quantrs2-examples** | [![Crates.io](https://img.shields.io/crates/v/quantrs2-examples.svg)](https://crates.io/crates/quantrs2-examples) | | [![Documentation](https://docs.rs/quantrs2-examples/badge.svg)](https://docs.rs/quantrs2-examples) |

QuantRS2 (`/kwɒntərz tu:/`) is a comprehensive Rust-based quantum computing framework that provides a modular, high-performance toolkit for quantum simulation, algorithm development, and hardware interaction.

**Current Version**: v0.2.2 (released 2026-12-14)

**Project Stats**: 1,027,547 total LoC | 837,964 Rust LoC across 2,765 files | 5,810 tests passing (0 failures, 74 skipped)

### Crate Survey

| Crate | Public APIs | Stubs | Status |
|-------|-------------|-------|--------|
| quantrs2-core | 4,820 | 0 | Alpha |
| quantrs2-circuit | 2,004 | 0 | Alpha |
| quantrs2-sim | 3,527 | 0 | Alpha |
| quantrs2-device | 8,732 | 0 | Alpha |
| quantrs2-ml | 4,223 | 0 | Alpha |
| quantrs2-anneal | 3,895 | 0 | Alpha |
| quantrs2-tytan | 2,567 | 0 | Alpha |
| quantrs2-py | 282 | 0 | Alpha |
| quantrs2-symengine-pure | 333 | 0 | Alpha |
| quantrs2-examples | - | - | Alpha |

## Features

- **Pure Rust**: No C/C++/Fortran libraries to install. With default features, every published crate except `quantrs2-tytan` compiles no C code. The HTTPS clients — built unconditionally in `quantrs2-tytan` (and so in the Python bindings), and behind the optional cloud features of `quantrs2-device` and `quantrs2-anneal` — use reqwest's rustls stack, whose crypto provider compiles the bundled C library `aws-lc-sys` (tracked in [TODO.md](TODO.md))
- **Type-Safe Quantum Circuits**: Using Rust's const generics for compile-time verification of qubit counts and operations
- **High Performance**: Leveraging SIMD, multi-threading, tensor networks, and optional GPU acceleration for efficient simulation
- **SciRS2 Integration**: Deep integration with Scientific Rust (SciRS2) for enhanced numerical computing, memory management, and SIMD operations
- **OxiBLAS Backend**: Pure Rust BLAS implementation replacing OpenBLAS dependencies
- **Multiple Paradigms**: Support for both gate-based quantum computing and quantum annealing
- **Hardware Connectivity**: Connect to real quantum devices from IBM, Azure Quantum, and other platforms
- **Comprehensive Gate Set**: Includes all standard gates plus S/T-dagger, Square root of X, and controlled variants
- **Realistic Noise Models**: Simulate quantum hardware with configurable noise channels (bit flip, phase flip, depolarizing, amplitude/phase damping) and IBM device-specific T1/T2 relaxation models
- **Quantum Error Correction**: Protect quantum information with error correction codes (bit flip code, phase flip code, Shor code, 5-qubit perfect code)
- **Tensor Network Simulation**: Memory-efficient simulation of quantum circuits with limited entanglement, featuring specialized contraction path optimization for QFT, QAOA, and other common circuit patterns with benchmarking tools to evaluate performance gains
- **Stabilizer Simulation**: Efficient O(n²) simulation of Clifford circuits using tableau representation, ideal for quantum error correction
- **Quantum Algorithms**: Built-in implementations of QAOA, Grover's search, QFT, QPE, and simplified Shor's algorithm
- **Circuit Optimization**: Comprehensive optimization framework with gate fusion, peephole optimization, and hardware-aware compilation
- **IBM Quantum Integration**: Connect to real IBM quantum hardware with authentication, circuit transpilation, job submission, and result processing
- **Zero-Cost Abstractions**: Maintaining Rust's performance while providing intuitive quantum programming interfaces
- **Quality Code**: Follows modern Rust best practices with no compiler warnings or deprecation issues

## Project Structure

QuantRS2 is organized as a workspace with 11 crates:

- **[quantrs2-core](core/README.md)**: Core types, traits, and abstractions shared across the ecosystem
- **[quantrs2-circuit](circuit/README.md)**: Quantum circuit representation and DSL
- **[quantrs2-sim](sim/README.md)**: Quantum simulators (state-vector and tensor-network)
- **[quantrs2-anneal](anneal/README.md)**: Quantum annealing support and D-Wave integration
- **[quantrs2-device](device/README.md)**: Remote quantum hardware connections (IBM Quantum and other providers)
- **[quantrs2-ml](ml/README.md)**: Quantum machine learning including QNNs, GANs, and specialized HEP classifiers
- **[quantrs2-py](py/README.md)**: Python bindings with PyO3
- **[quantrs2-tytan](tytan/README.md)**: High-level quantum annealing library
- **quantrs2-symengine-pure**: Pure Rust symbolic computation engine (no C++ dependencies)
- **[quantrs2-examples](examples/README.md)**: Example programs and demonstrations

## Getting Started

First, add QuantRS2 to your project:

```toml
[dependencies]
quantrs2-core = "0.2.3"
quantrs2-circuit = "0.2.3"
quantrs2-sim = "0.2.3"
```

### Creating a Bell State

```rust
use quantrs2_circuit::builder::Circuit;
use quantrs2_sim::statevector::StateVectorSimulator;

fn main() {
    // Create a circuit with 2 qubits
    let mut circuit = Circuit::<2>::new();

    // Build a Bell state circuit: H(0) followed by CNOT(0, 1)
    circuit.h(0).unwrap()
           .cnot(0, 1).unwrap();

    // Run the circuit on the state vector simulator
    let simulator = StateVectorSimulator::new();
    let result = circuit.run(simulator).unwrap();

    // Print the resulting probabilities
    for (i, prob) in result.probabilities().iter().enumerate() {
        let bits = format!("{:02b}", i);
        println!("|{}⟩: {:.6}", bits, prob);
    }
}
```

### Creating a Superposition State

```rust
use quantrs2_circuit::builder::Circuit;
use quantrs2_sim::statevector::StateVectorSimulator;

fn main() {
    // Create a circuit with 3 qubits
    let mut circuit = Circuit::<3>::new();

    // Apply Hadamard gates to all qubits to create superposition
    circuit.h(0).unwrap()
           .h(1).unwrap()
           .h(2).unwrap();

    // Run the circuit
    let simulator = StateVectorSimulator::new();
    let result = circuit.run(simulator).unwrap();

    // Each basis state should have equal probability (1/8)
    for (i, prob) in result.probabilities().iter().enumerate() {
        let bits = format!("{:03b}", i);
        println!("|{}⟩: {:.6}", bits, prob);
    }
}
```

## Examples

Check out the `examples` directory for more quantum algorithms and demonstrations:

- Bell states and entanglement
- Quantum teleportation
- Extended gate set examples (S/T-dagger, √X, controlled gates)
- Noisy quantum simulation with various error channels
- Realistic IBM hardware noise models
- Advanced noise effects on complex quantum algorithms
- Quantum error correction (bit flip code, phase flip code, 5-qubit perfect code)
- Grover's search algorithm
- Quantum Fourier transform
- VQE (Variational Quantum Eigensolver)
- Tensor network optimization benchmarks (comparing different contraction strategies for QFT and QAOA)
- IBM Quantum hardware connectivity examples
- Quantum annealing optimization problems:
  - Maximum Cut (MaxCut)
  - Graph Coloring
  - Traveling Salesman Problem (TSP)
  - 3-Rooks problem

### Running Examples

The examples are divided into two categories:

1. **Quantum Annealing Examples** (no special dependencies):
   ```bash
   # Run MaxCut example
   cargo run --bin max_cut

   # Run Graph Coloring example
   cargo run --bin graph_coloring

   # Run Traveling Salesman example
   cargo run --bin traveling_salesman
   ```

2. **Quantum Simulation Examples** (require the `simulation` feature):
   ```bash
   # Run Bell State example
   cargo run --features simulation --bin bell_state

   # Run optimized simulator example
   cargo run --features simulation --bin optimized_sim_small

   # Run GPU-accelerated simulator example
   cargo run --features simulation,gpu --bin gpu_simulation

   # Run extended gates example
   cargo run --features simulation --bin extended_gates

   # Run noisy simulator examples
   cargo run --features simulation --bin noisy_simulator
   cargo run --features simulation --bin extended_gates_with_noise

   # Run IBM Quantum integration examples
   cargo run --features simulation,ibm --bin ibm_quantum_hello

   # Run quantum error correction examples
   cargo run --features simulation --bin error_correction
   cargo run --features simulation --bin phase_error_correction
   cargo run --features simulation --bin five_qubit_code
   cargo run --features simulation --bin error_correction_comparison

   # Run tensor network simulator examples
   cargo run --features simulation --bin tensor_network_sim
   cargo run --features simulation --bin tensor_network_optimization
   ```

Note: Simulation examples require additional dependencies including linear algebra libraries.

## Performance

QuantRS2 is designed for high performance quantum simulation:

- Efficiently simulates up to 30+ qubits on standard hardware
- Parallel execution via SciRS2 parallel_ops
- Optional GPU acceleration with WGPU
- Memory-efficient algorithms for large qubit counts (25+)
- Multiple simulation backends:
  - State vector simulator for general-purpose circuits
  - Tensor network simulator for circuits with limited entanglement
  - Automatic selection based on circuit structure
- Optimized contraction paths for tensor networks to minimize computational cost

### Benchmark Results

**Core Gate Operations** (measured on Apple Silicon):

| Qubits | Hadamard | CNOT | Fidelity |
|--------|----------|------|----------|
| 4 | 57 ns | 100 ns | 158 ns |
| 6 | 143 ns | 298 ns | 491 ns |
| 8 | 339 ns | 847 ns | 989 ns |
| 10 | 1.09 µs | 2.52 µs | 3.01 µs |
| 12 | 3.88 µs | 9.34 µs | 13.9 µs |

**Circuit Patterns**:
- Bell State: 12.2 µs
- GHZ 5-qubit: 13.1 µs
- QFT 5-qubit: 14.3 µs

**Specialized Simulator** (8 qubits, 20 gates):
- Base simulator: 2434 ms
- Specialized simulator: 0.6 ms (**4000x speedup**)

Run benchmarks with:
```bash
cargo bench -p quantrs2-core
cargo bench -p quantrs2-circuit
```

## What's New in v0.2.2

- **Security hardening of untrusted-input parsers**: OpenQASM 2.0/3.0, Stim, PennyLane JSON, the symengine-pure parser/serializer and the Tytan problem DSL now return errors instead of overflowing the stack, panicking, or allocating without bound (see [CHANGELOG.md](CHANGELOG.md)).
- **`quantrs2` facade**: the `device` and `full` features compile again.
- **Dependency updates**: SciRS2 0.6.6, PyO3 0.30.1 (Python bindings now target abi3-py39, minimum Python 3.9).

## Roadmap

See [TODO.md](TODO.md) for the development roadmap and upcoming features.

## Development

### Code Quality

The QuantRS2 project maintains high code quality standards:

- All code compiles with zero warnings when using `cargo clippy -- -D warnings`
- Modern Rust APIs are used throughout with SciRS2 integration
- CI checks enforce compilation without warnings
- Dead code is appropriately marked with `#[allow(dead_code)]` for future API stability

### Build Requirements

For normal builds:
```bash
cargo build
```

For a completely warning-free build:
```bash
cargo clippy --all -- -D warnings
```

#### Building on macOS (Apple Silicon)

QuantRS2 builds on macOS (both Intel and Apple Silicon) with the Rust toolchain and the Xcode command-line tools:

```bash
cargo build --release
```

No C/C++ libraries need to be installed; the only C code in the default build is `aws-lc-sys`, which the HTTPS client of `quantrs2-tytan` pulls in and which is built from bundled sources with the Xcode C compiler (see [docs/MACOS_BUILD_GUIDE.md](docs/MACOS_BUILD_GUIDE.md)). The project uses:
- **OxiBLAS**: Pure Rust BLAS implementation (no OpenBLAS/LAPACK)
- **SciRS2**: Pure Rust scientific computing library
- **quantrs2-symengine-pure**: Pure Rust symbolic computation

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. Before submitting, please ensure:

1. Your code passes all tests and builds without warnings
2. You've added appropriate comments and documentation
3. You've updated any relevant examples

## Optional Features

QuantRS2 provides several optional features:

- **parallel**: Enables parallel execution using Rayon (enabled by default)
- **gpu**: Enables GPU acceleration using WGPU
- **ibm**: Enables IBM Quantum hardware integration
- **dwave**: Enables D-Wave quantum annealing integration with symbolic problem formulation (Pure Rust)

To use these features, add them to your dependencies:

```toml
[dependencies]
quantrs2-sim = { version = "0.2.3", features = ["parallel", "gpu"] }
quantrs2-device = { version = "0.2.3", features = ["ibm"] }
```

### GPU Acceleration

The `gpu` feature enables GPU-accelerated quantum simulation using WGPU:

```toml
[dependencies]
quantrs2-sim = { version = "0.2.3", features = ["gpu"] }
```

This requires a WGPU-compatible GPU (most modern GPUs). The GPU acceleration implementation uses compute shaders to parallelize quantum operations, providing significant speedup for large qubit counts.

Use the `GpuStateVectorSimulator` to run circuits on the GPU:

```rust
use quantrs2_circuit::prelude::*;
use quantrs2_sim::gpu::GpuStateVectorSimulator;

async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Check if GPU acceleration is available
    if GpuStateVectorSimulator::is_available() {
        // Create a GPU simulator
        let simulator = GpuStateVectorSimulator::new().await?;

        // Create and run a circuit
        let circuit = Circuit::<10>::new().h(0).cnot(0, 1);
        let result = simulator.run(&circuit);

        // Process results
        println!("Result: {:?}", result);
    } else {
        println!("GPU acceleration not available");
    }

    Ok(())
}
```

For synchronous code, you can use the blocking constructor:

```rust
let simulator = GpuStateVectorSimulator::new_blocking()?;
```

The GPU simulator provides significant performance benefits for circuits with more than 10 qubits, often achieving 10-100x speedups over CPU simulation for large circuits (20+ qubits).

### IBM Quantum Integration

The `ibm` feature enables connection to IBM Quantum hardware:

```toml
[dependencies]
quantrs2-device = { version = "0.2.3", features = ["ibm"] }
```

To use IBM Quantum, you'll need an IBM Quantum account and API token. Use the token to authenticate:

```rust
use quantrs2_device::{create_ibm_client, create_ibm_device};

async fn run() {
    let token = "your_ibm_quantum_token";
    let device = create_ibm_device(token, "ibmq_qasm_simulator", None).await.unwrap();

    // Check device properties
    let properties = device.properties().await.unwrap();
    println!("Device properties: {:?}", properties);

    // Execute circuits...
}
```

### D-Wave Integration

The `dwave` feature enables symbolic problem formulation for quantum annealing:

```toml
[dependencies]
quantrs2-tytan = { version = "0.2.3", features = ["dwave"] }
```

QuantRS2 uses a **Pure Rust** symbolic computation engine (`quantrs2-symengine-pure`), eliminating all C/C++ dependencies for symbolic math operations. No external library installation required.

## Testing

### Recommended Test Commands

For most development and CI purposes, use:

```bash
# Basic functionality testing
cargo test --features "parallel"

# Standard development testing with visualization
cargo test --features "parallel,scirs,plotters"
```

### Platform-Specific Notes

#### macOS and Linux

`--all-features` builds and tests on macOS and Linux. On Linux, install a C compiler, Python 3 with its development files (for the Python bindings) and an OpenCL ICD loader and driver (for the `gpu` feature of `quantrs2-tytan`) first — see [docs/LINUX_BUILD_GUIDE.md](docs/LINUX_BUILD_GUIDE.md):

```bash
# Linux: sudo apt-get install -y build-essential python3 python3-dev ocl-icd-opencl-dev pocl-opencl-icd
cargo test --all-features

# Or for specific feature sets
cargo test --features "parallel,scirs,plotters"
```

#### Feature-Specific Testing

- **GPU features**: Require compatible hardware (WGPU-supported GPU)
- **IBM Quantum**: Requires valid API credentials for integration tests

## Community

- [CONTRIBUTING.md](CONTRIBUTING.md) - Development workflow, coding policies, and how to submit pull requests
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) - Standards for respectful participation in the project
- [SECURITY.md](SECURITY.md) - How to report security vulnerabilities responsibly

### Tutorials

Learn by example in `py/python/quantrs2/tutorials/`:

| # | Tutorial | Topic |
|---|----------|-------|
| 01 | `01_bell_state` | Bell state preparation and measurement |
| 02 | `02_vqe_h2` | VQE for H2 ground state energy |
| 03 | `03_qaoa_maxcut` | QAOA for Max-Cut optimization |
| 04 | `04_qec_surface_code` | QEC surface code threshold simulation |
| 05 | `05_qubo_sampling` | QUBO sampling with multiple samplers |
| 06 | `06_3d_state_visualization` | 3D quantum state visualization |
| 07 | `07_parameterized_circuits` | Parameterized circuits and gradients |
| 08 | `08_error_mitigation` | Probabilistic error cancellation |

Run any tutorial with: `python -m quantrs2.tutorials.01_bell_state`

## License

This project is licensed under the [Apache License, Version 2.0](../LICENSE).
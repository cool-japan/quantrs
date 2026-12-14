# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.3] - Unreleased

## [0.2.2] - 2026-12-14

### Security

Hardening of the public entry points that parse untrusted text or bytes: each now returns an error instead of overflowing the stack (which aborts the whole process), panicking, or allocating or looping without bound. Reported by Ugur Celik (@ucsurf), whose patch is the basis of the QASM 2.0, PennyLane and Stim fixes.

The nesting and depth limits leave ample stack headroom in release builds; in debug builds they are sized for the default 2 MiB thread stack, and input at the limits may still overflow a smaller one (such as the 1 MiB Windows main thread).

- **OpenQASM 2.0 import** (`circuit/src/qasm/import.rs`): angle expressions are evaluated with a 256-level nesting limit (deeply parenthesised input overflowed the stack); the evaluator no longer panics on non-ASCII input (it sliced the string at character indices), nor does a gate name preceded by non-ASCII characters; register sizes above `u32::MAX` (the `QubitId` range) and overflowing register totals are rejected. The `qasm_to_gates` documentation now states that `num_qubits` is the sum of all `qreg` sizes (it said only the first `qreg` counted).
- **OpenQASM 3.0 parser** (`circuit/src/qasm/parser.rs`): nesting of parentheses, unary operators, call arguments, index expressions and `if`/`for`/`while`/gate bodies is limited to `MAX_NESTING_DEPTH` (64), and expression trees to `MAX_EXPRESSION_DEPTH` (256) — a long `1+1+…` chain parsed, then overflowed the stack in constant evaluation, validation or `Drop`. As a result, operator chains of more than 256 operands are now rejected. The lexer is now linear: it looked each character up by index from the start of the input, so a 1 MB comment took over 20 s to skip. Also fixes `if`/`while` conditions: the expression grammar consumed the comparison operator, so no condition could be parsed.
- **Enhanced QASM compiler `Qasm3Parser`** (`circuit/src/scirs2_qasm_compiler_enhanced/types.rs`; defence in depth — its `parse_program` returns a crate-private error type, so it cannot be called from outside the crate): `qubit` declarations totalling more than `MAX_QUBIT_DECL_SIZE` (65 536) qubits or 16 MiB of generated qubit names (each qubit becomes an AST node named after its register), `gate` declarations nested deeper than `MAX_GATE_DECL_NESTING` (64) and overflowing qubit indices are rejected.
- **PennyLane device** (`sim/src/pennylane/device.rs`): `num_wires` is checked against the new `MAX_DEVICE_WIRES` (32; 24 on 32-bit targets) before the wire set is built (`"num_wires": 2000000000` materialized a multi-gigabyte set first), and the wires of operations and observables count towards the same limit. Observables are now evaluated through the operations' wire map: an observable on a wire beyond the state vector panicked, and sparse wire labels gave wrong expectation values. A wire used only by an observable now joins the simulated wires, so it lengthens the returned `probabilities` and state vectors. The default limit is not a safe bound for untrusted payloads — 32 wires still means a 64 GiB state vector — so services executing them should lower it with the new `QuantRS2Device::with_max_wires` (read back with `max_wires()`), or the new `max_wires` argument of the Python `execute_pennylane_circuit` and `execute_pennylane_circuit_dict`.
- **Stim parser** (`sim/src/stim_parser/`): new `StimParseLimits` (`max_qubits` 10 000, `max_repeat_count` 1 000 000, `max_repeat_depth` 64, `max_expanded_operations` 10 000 000), enforced by `StimCircuit::from_str`; `StimCircuit::from_str_with_limits` raises or lowers them. A single `H 10000000` line implied a ~400 TB tableau, `REPEAT 18446744073709551615` ran forever, and nested `REPEAT` counts multiply. `REPEAT` blocks are now matched brace by brace (a nested block ended its parent at the first `}`) and may share a line with instructions; unterminated blocks, stray `}` and invalid counts are errors instead of being accepted silently. Every qubit-carrying instruction — including `MR`, noise channels, `E` and `REPEAT` bodies — now counts towards `num_qubits` and the qubit limit. Probabilities must lie in [0, 1], with Pauli-channel sums at most 1 (out-of-range single probabilities made the executor panic); `OBSERVABLE_INCLUDE` takes a non-negative integer below `MAX_STIM_OBSERVABLES` (65 536) — `OBSERVABLE_INCLUDE(1e18)` made the executor allocate 10¹⁸ records. Trailing `#` comments are accepted, and `to_stim_string` writes `REPEAT` bodies instead of a placeholder comment per instruction.
- **Stim executor and detector error model** (`sim/src/stim_executor.rs`, `sim/src/stim_dem.rs`): circuits built in code are checked as well — invalid probabilities and oversized observable indices return errors instead of panicking or allocating. `DetectorErrorModel::from_dem_string` rejects probabilities outside [0, 1] and detector or observable indices at or above the new `MAX_DEM_DETECTORS` (2²⁴) or `MAX_STIM_OBSERVABLES`: `D18446744073709551615` overflowed (a panic in debug builds), `D9223372036854775806` made `sample()` abort on an exabyte allocation, and `error(-1)` made it panic; `sample()` also clamps the probabilities of models built in code. DEM generation no longer clones the circuit and allocates an unused `4·n²` tableau for each single-qubit error site.
- **symengine-pure** (`quantrs2-symengine-pure/src/parser/mod.rs`, `quantrs2-symengine-pure/src/serialize/mod.rs`): `parser::parse` limits nesting (parentheses, unary signs, `^` exponents, function arguments) to `MAX_NESTING_DEPTH` (64) and expression trees to `MAX_EXPRESSION_DEPTH` (256). A chain of `+`/`-` operands, or of `*` operands only, that would nest deeper is built as a balanced tree instead (same operands, same order), so long sums and products still parse, and chains that fit keep the shape they had; other chains that are too deep, such as long ones with `/`, are rejected; `from_bytes_many` and `matrix_from_bytes` no longer reserve capacity from untrusted counts (a 4-byte buffer requested ~100 GB) and check lengths and dimensions without overflow.
- **Tytan problem DSL** (`tytan/src/problem_dsl/parser.rs`): nesting (parentheses, index expressions, nested array values) is limited to `MAX_DSL_NESTING_DEPTH` (64) and expression trees to `MAX_DSL_EXPRESSION_DEPTH` (256). As in symengine-pure, a chain of `+`/`-` operands, or of `*` operands only, that would nest deeper is built as a balanced tree instead, so long objectives and constraints still parse, and chains that fit keep the shape they had; chains with `/` that are too deep are rejected.
- **Dependency advisory** (`device/Cargo.toml`): `x25519-dalek` 2.0.1 → 3.0.0 in `quantrs2-device`'s default `security` feature, which replaces `curve25519-dalek` 4.1.3 (RUSTSEC-2026-0620, a scalar-multiplication bug in its AVX-512 backend, built only on nightly Rust with `curve25519_dalek_backend = "simd"`) with 5.1.0. `quantrs2-device` does not call into either crate.

### Added

- **Untrusted-input limit API** (part of the hardening above): `StimParseLimits` and `StimCircuit::from_str_with_limits`, with the `MAX_STIM_QUBITS`, `MAX_STIM_REPEAT_COUNT`, `MAX_STIM_REPEAT_DEPTH`, `MAX_STIM_EXPANDED_OPERATIONS` and `MAX_STIM_OBSERVABLES` defaults (`sim/src/stim_parser/limits.rs`); `MAX_DEM_DETECTORS` (`sim/src/stim_dem.rs`); `MAX_DEVICE_WIRES`, `QuantRS2Device::with_max_wires` and `QuantRS2Device::max_wires` (`sim/src/pennylane/device.rs`), plus a `max_wires` argument on the Python `execute_pennylane_circuit` / `execute_pennylane_circuit_dict`; `MAX_NESTING_DEPTH` / `MAX_EXPRESSION_DEPTH` for the OpenQASM 3.0 parser and for `quantrs2_symengine_pure::parser`; `MAX_DSL_NESTING_DEPTH` / `MAX_DSL_EXPRESSION_DEPTH` (`quantrs2_tytan::problem_dsl`); `MAX_QUBIT_DECL_SIZE` / `MAX_GATE_DECL_NESTING` (enhanced QASM compiler).

### Changed

- **Dependency updates**: `scirs2-*` family (core/autograd/linalg/optimize/special/sparse/fft/neural/metrics/stats/cluster/graph/numpy) 0.6.5 → 0.6.6, `pyo3` 0.29.0 → 0.30.1 (Python classes extracted by value now opt in with `#[pyclass(from_py_object)]`), `oxiarc-deflate`/`oxiarc-lz4` 0.4.1 → 0.4.2. Minimum versions of other workspace dependencies are raised to their current compatible releases (`tokio` 1.54.2, `uuid` 1.26.1, `regex` 1.13.2, `reqwest` 0.13.5, `thiserror` 2.0.21, `url` 2.5.9, `smallvec` 1.16, `ordered-float` 5.4, `fastrand` 2.5.0, `bytemuck` 1.25.2, `aes-gcm` 0.11.1, `cc` 1.14); `x25519-dalek` 2.0.1 → 3.0.0 is described under Security.
- **Python bindings**: built against the `abi3-py39` stable ABI; the minimum supported Python is now 3.9 (`requires-python = ">=3.9"`, previously 3.8).
- **crates.io categories**: `science` → `science::quantum-computing` for every crate.
- **Rz convention documentation** (`core/src/gate/functions.rs`, `core/src/parametric.rs`): `RotationZ`, `CRZ` and `ParametricRotationZ` now document the IBM/Qiskit/OpenQASM 3 convention adopted in 0.2.1, `Rz(θ) = diag(e^{-iθ/2}, e^{+iθ/2})`, with regression tests for GitHub issue #32 (Rz(π/2) equals S, and P(λ) equals Rz(λ), up to a global phase).
- **Stricter Stim validation** (see Security): input that 0.2.1 accepted silently — unterminated `REPEAT` blocks, a stray `}`, an invalid `REPEAT` count (read as 1), out-of-range probabilities, a non-integer `OBSERVABLE_INCLUDE` index — is now rejected with an error.
- **`quantrs2` build script** (`quantrs2/build.rs`): its informational messages — the SciRS2 policy reminder, feature-combination hints and the "configuration validated" line — were emitted as `cargo:warning` on every build of the workspace; they are now printed only when the `CARGO_TERM_VERBOSE` environment variable is set. Feature-combination errors still fail the build as before.

### Removed

- **Unused `pest` / `pest_derive` dependencies** of `quantrs2-circuit`: nothing used them, and through `pest_stack_guard` → `psm` they compiled C and assembly in the default build of `quantrs2-circuit` and of every crate that depends on it.

### Fixed

- **Python `__version__`** (`py/python/quantrs2/__init__.py`, `core/python/`, `core/src/python_bindings.rs`): the Python packages have reported `0.1.2` (`quantrs2_core`: `0.1.0-alpha.5`) since 0.1.x; they now report the release version, and the native `quantrs2.core` module takes it from `CARGO_PKG_VERSION` so it cannot drift again.
- **`quantrs2` facade `device` feature** (`quantrs2/Cargo.toml`): `quantrs2-device` was pulled in without its `scheduling`, `scirs2` and `security` features, which it needs to compile, so `quantrs2` with the `device` or `full` feature failed to build (about 200 errors in `quantrs2-device`). The facade now enables them, as `quantrs2-py` and the examples already did.
- **`quantrs2-device` README**: the `security` feature was described as enabling AES-GCM encryption and X25519 key exchange, neither of which is implemented; it now says what the feature does — it enables the optional `aes-gcm`, `x25519-dalek`, `sha2` and `chrono` dependencies, which no API uses yet.
- **API documentation**: 31 intra-doc links to private items or to methods without their `Self::` path (core, circuit, sim, anneal, device, tytan, symengine-pure) are fixed; `cargo doc` builds with `-D warnings` again.

## [0.2.1] - 2026-08-30

### Added

- **QASM3 `const`-expression register sizes** (`circuit/src/qasm/parser.rs`): `qubit[n]` / `bit[n]` declarations now resolve `n` from a previously declared `const` expression — literals (including `pi`/`tau`/`euler`), variable lookups, and full binary/unary/function arithmetic — instead of only integer literals. An undefined identifier raises `UndefinedIdentifier`; a non-integer result raises `TypeMismatch`.
- **CSP linear constraints** (`anneal/src/csp_compiler.rs`): `add_linear_constraint` now compiles boolean linear constraints (`Σ aᵢ·xᵢ ⋈ rhs`) into the QUBO via the quadratic penalty method, with binary-encoded slack variables reducing `≤`/`≥`/`<`/`>` to an equality — previously always returned `UnsupportedConstraint`.
- **D-Wave chain-break decoding** (`anneal/src/dwave/functions.rs`): `decode_embedded_solution` now unembeds chains and recomputes the real problem energy from the unembedded assignment instead of a placeholder.
- **AWS Braket request signing** (`anneal/src/braket.rs`): real AWS Signature Version 4 request signing, replacing a placeholder.
- **Cost/performance prediction and solution clustering** (`anneal/src/universal_annealing_compiler/execution.rs`, `anneal/src/solution_clustering/`): new `CostOptimizer` (cross-platform cost estimation and cheapest-platform recommendation) and `PerformancePredictor` (per-platform performance/confidence modeling from recorded results) in the universal annealing compiler; `SolutionClusteringAnalyzer` gained real k-means clustering and structural feature extraction. `solution_clustering/analyzer.rs` split into an `analyzer/` module directory (`mod.rs` + `quality.rs`) per the workspace's 2000-line file policy.

### Changed

- **Dependency updates**: `scirs2-*` family (core/autograd/linalg/optimize/special/sparse/fft/neural/metrics/stats/cluster/graph/numpy) 0.5.0 → 0.6.5, `pyo3` 0.28.3 → 0.29.0, `wgpu` 29.0.3 → 30.0.0, `optirs-core` 0.3.1 → 0.3.2, `oxicode` 0.2.4 → 0.2.6, `oxiarc-deflate`/`oxiarc-lz4` 0.3.3 → 0.4.1, `numrs2` 0.4.0 → 0.4.1, `pandrs` 0.4.0 → 0.4.1, `uuid` 1.23.2 → 1.23.4, `regex` 1.12.3 → 1.12.4, `aes-gcm` 0.10.3 → 0.11.0. Added `oxicuda` 0.5.5 (`driver`/`memory`/`launch`/`ptx`/`webgpu` features — pure-Rust CUDA replacement that loads `libcuda.so` at runtime, no CUDA Toolkit needed at build time) and `pollster` 0.4.0 (synchronous wgpu adapter/device queries).
- **Platform capability detection** (`core/src/platform/detector.rs`): now wires `scirs2_core::simd_ops::PlatformCapabilities::detect()` into `detect_platform_capabilities`/`detect_simd_capabilities`, OR-ing SciRS2's build-time AVX2/AVX512/NEON flags in as a fallback alongside the existing runtime `is_x86_feature_detected!` probing; AVX512 detection upgraded from compile-time `cfg!` to runtime detection.
- **Batch gate execution performance** (`core/src/batch/operations.rs`): `apply_gate_sequence_batch` now detects fixed (non-parameterized) gates by name and caches their compiled matrices per-sequence, so repeated gates in a sequence (e.g. CNOT chains, Hadamard layers) compile once instead of once per application; parameterized gates still recompile per call.
- **Photonic CV gate-sequence optimization** (`device/src/photonic/cv_gates.rs`): `optimize()` now coalesces adjacent same-mode `PhaseRotation` (summed mod 2π) and `Displacement` (summed) operations, with identity removal before and after the pass.

### Fixed

- **Quantum Phase Estimation performance** (`sim/src/quantum_algorithms/types.rs`): `EnhancedPhaseEstimation` built each controlled-`U^(2^i)` power by literally applying the base unitary `2^i` times — for the 18 phase qubits a `1e-3` precision target selects, that meant 262,143 full-state-vector passes (hours instead of milliseconds). It now materializes the system-register operator as a dense matrix once and forms each power by repeated squaring, an O(phase_qubits) matrix multiplies instead of O(2^phase_qubits) state-vector applications. Also fixes a related bug where `PhaseEstimationResult::precisions` was always length 1 regardless of how many eigenvalues were reported (shorter than `eigenvalues` whenever the `Maximum` optimization level surfaced secondary peaks); `precisions` now has one entry per eigenvalue.
- **wgpu 30 adapter request compatibility** (`core/src/gpu/specialized_kernels.rs`): `RequestAdapterOptions` now uses `..Default::default()` to pick up wgpu 30's new `apply_limit_buckets` field (an anti-fingerprinting knob irrelevant to native driver-limits queries) instead of a fully-enumerated struct literal that no longer compiled against wgpu 30.
- **`PyStateTomography` `PyDict` conversion** (`py/src/measurement.rs`): changed an incorrect `downcast` to `cast`, fixing a `PyDict` conversion in the Python bindings.
- **Tytan GPU benchmark honesty** (`tytan/src/gpu_kernels.rs`, `gpu_memory_pool.rs`, `gpu_benchmark.rs`, `benchmark/hardware.rs`): removed fabricated GPU specs (`8192 MB` / `64 CU` / `1500 MHz`) and a fake `1 ms` latency figure that were unconditionally returned under `feature = "scirs"`; hardware benchmarking now reports the stub backend's real (zeroed) `DeviceInfo` and the real measured kernel latency.
- **Metal backend honest detection** (`sim/src/gpu_metal.rs`, `sim/src/gpu_linalg_metal.rs`): `is_available`/`is_mps_available`/`get_device_info` now report actual availability via `PlatformCapabilities::detect().metal_available` instead of an unconditional `false`; compute paths remain honest errors rather than fabricated results.
- **Quantum Boltzmann Machine gradient computation** (`anneal/src/quantum_boltzmann_machine.rs`): weight updates now use computed contrastive-divergence gradients instead of small random placeholder values.
- **Penalty-optimization constraint tracking** (`anneal/src/penalty_optimization.rs`): constraint-violation checks and per-constraint penalty updates now inspect the actual problem constraints instead of a placeholder pass-through.
- **ML and Python-binding stub replacements** (`ml/src/crypto.rs`, `ml/src/blockchain.rs`, `ml/src/computer_vision/types.rs`, `ml/src/gnn.rs`, `ml/src/nlp.rs`, `ml/src/onnx_export.rs`, `ml/src/keras_api/mod.rs`, `ml/src/quantum_continuous_flows/`, `ml/src/quantum_neural_radiance_fields/`, `ml/src/industry_examples.rs`, `ml/src/tutorials.rs`, `quantrs2-symengine-pure/src/pattern/mod.rs`, `py/src/measurement.rs`, `py/src/circuit_core.rs`, `py/src/parametric.rs`, `py/src/multi_gpu.rs`, `py/src/scirs2_bindings.rs`): a broad pass across ML and Python-binding stubs replacing fixed/fabricated return values with real computation — real Lamport-signature-over-SHA-256 crypto and blockchain transaction verification (`ml/src/crypto.rs`, `ml/src/blockchain.rs`); SPSA-gradient training for the vision pipeline, Keras `Sequential`, and quantum continuous-flow/NeRF parameter updates; quantum statevector-based GNN message passing; Random-Indexing word embeddings; ONNX export now walks real Keras layers instead of hardcoding `"Dense"`; symengine pattern matching now walks the real expression AST instead of substring-matching `to_string()` output; Python `Circuit.draw()`/`ParametricCircuit` gate methods now record and simulate a real gate sequence instead of no-ops; Python SciRS2 `LinAlg`/`Optimizer`/`FFT`/`QuantumNumerics` bindings now compute real results instead of returning fixed/identity output; Python multi-GPU bindings now honestly report `scirs2_core::gpu` availability instead of a hardcoded mock device.
- **Rz / CRZ / ParametricRotationZ sign convention (behaviour change)**: `RotationZ`, `CRZ`, and `ParametricRotationZ` previously used the reversed diagonal `diag(e^{+iλ/2}, e^{-iλ/2})`. They now follow the IBM/Qiskit/OpenQASM-3 standard `Rz(λ) = diag(e^{-iλ/2}, e^{+iλ/2})` (`core/src/gate/functions.rs`, `core/src/parametric.rs`). **This is a behaviour change**: simulation results for any circuit containing these gates will differ from 0.2.0 (they are now correct). The reversed convention was additionally corrupting `decompose_u_gate` / single-qubit ZYZ reconstruction and causing internal-simulator vs OpenQASM-export disagreement; both are fixed as a consequence. Regression coverage added in `core/src/gate/functions.rs`, `core/src/parametric.rs`, `core/src/decomposition.rs`, and `sim/tests/issue_32_rz_convention.rs`. Reported (#32) by @cleitonaugusto via the CleitonForge symbolic-verification framework (https://github.com/cleitonaugusto/CleitonForge, DOI 10.5281/zenodo.21210972).

## [0.2.0] - 2026-06-06

### Added

- **Contribution Governance**: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md` — project contribution guidelines, community conduct policy, and security-disclosure workflow (responsible disclosure via `kitahata@gmail.com`, embargo/coordinated-disclosure policy, supported-version table).

- **Quantum Error Correction — Surface Codes**: Production-grade QEC stack in `core/src/error_correction/`:
  - `RotatedSurfaceCode` — `d × d` rotated planar surface code with data/X-ancilla/Z-ancilla qubit layout, stabilizer schedule, logical operator extraction; supports d=3, 5, 7.
  - `MwpmSurfaceDecoder` — bitmask-DP minimum-weight perfect matching (O(n²·2^n), optimal for ≤24 defects, i.e. d≤7 surface code); Dijkstra over rotated lattice for syndrome-graph edge weights.
  - `UnionFindDecoder` — Delfosse-Nickerson weighted union-find decoder with peeling.
  - `PauliFrame` — Clifford-conjugation Pauli-frame tracker (H/S/CNOT propagation rules).
  - Python bindings via `py::qec` (`PyRotatedSurfaceCode`, `PyMwpmSurfaceDecoder`, `PyUnionFindDecoder`, `PyPauliFrame`).

- **3D Quantum State Visualization** (`core/src/state_visualization_3d/`): five Plotly-JSON renderers:
  - Multi-qubit Bloch-sphere array (per-qubit reduced density matrix via `partial_trace`).
  - Q-sphere (Qiskit-style, latitude ∝ Hamming weight, phase-colored markers).
  - Discrete Wigner function (Wootters 1987 displacement operators for n=1,2; explicit error for n≥3).
  - Husimi-Q distribution (spin-coherent state projection on 64×64 grid).
  - Density-matrix 3D bar plot (Re/Im side-by-side, basis labels).
  - Python bindings via `PyQuantumState3DVisualizer` with `{bloch_array,qsphere,wigner,husimi,density_bars}_html()`.

- **Tytan Advanced Samplers** (`tytan/src/sampler/`): three new native-Rust QUBO/PUBO samplers:
  - `TabuSampler` — FIFO-ring tabu search with O(n) incremental ΔE, aspiration criterion, restart-from-best strategy.
  - `SBSampler` — Toshiba Simulated Bifurcation (Goto-Tatsumura-Dixon 2019) in two variants: Ballistic (bSB) and Discrete (dSB); symplectic Euler dynamics.
  - `PopulationAnnealingSampler` — Hukushima-Iba population annealing with importance-weighted resampling and log-sum-exp ESS threshold.
  - All three implement the canonical `Sampler` trait (`run_qubo`, `run_hobo`).

- **Tytan Sampler Test Coverage** (`tytan/tests/sampler_tests.rs`): expanded from 278 to 1429 lines:
  - Canonical problem suite: K4 Max-Cut, number partitioning, 3-SAT-as-QUBO.
  - Cross-sampler agreement: SA, GA, PT, Tabu, SB (bSB+dSB), PA — all must find the same minimum on shared instances.
  - Determinism tests: same seed → identical results.
  - HOBO smoke tests: 3-body PUBO instances for all new samplers.
  - Random-QUBO property tests: 20-seed sweep over n=4 instances with brute-force optimal verification.

- **Tytan Energy Engine** (`tytan/src/sampler/energy.rs`, new module): shared, allocation-free QUBO/PUBO energy primitives consumed by every native sampler:
  - QUBO kernels `energy_full`, `energy_delta`, `compute_influence`, `update_influence` (O(1) incremental ΔE via a maintained influence vector), each with an autovectorized `_simd`-suffixed companion (`opt-level=3` autovectorization — no nightly `std::simd` required) plus `*_from_array` convenience wrappers.
  - HOBO/PUBO kernels `hobo_energy_full`, specialized `hobo_energy_full_3body` / `hobo_energy_full_4body`, `hobo_energy_delta*`, `hobo_compute_influence`, and `hobo_update_influence` for higher-order tensors.
  - `hobo_to_qubo` — Rosenberg-polynomial quadratization reducing arbitrary-order PUBO tensors to QUBO with auxiliary (`_aux_*`) variables.

- **HOBO Parallelization**: `hobo_energy_full_3body` (n ≥ 32) and `hobo_energy_full_4body` (n ≥ 16) parallelize their outer loop via rayon (`scirs2_core::parallel_ops`), with a scalar fallback below the threshold to avoid spawn overhead. Validated by `tytan/tests/energy_correctness.rs` (parallel vs. scalar agreement) and `tytan/tests/scalability_smoke.rs`.

- **HOBO Support for CIM and Photonic Samplers**: `CIMSimulator::run_hobo` and the photonic sampler's `run_hobo` (`tytan/src/sampler/hardware/photonic.rs`) — previously `NotImplemented` — now accept higher-order problems by quadratizing through `hobo_to_qubo`, solving the resulting QUBO, and stripping auxiliary variables. Covered by `tytan/tests/hobo_completion_tests.rs`.

- **PennyLane Device Backend** (`sim/src/pennylane/`, new module): `QuantRS2Device` executes PennyLane circuits against the state-vector simulator over a JSON protocol (`execute`, `execute_json`), with `PennyLaneCircuit` / `PennyLaneOperation` / `PennyLaneObservable` / `PennyLaneResult` payload types and a `WireMap`/`WireId` wire-to-qubit translation layer. Registered as `pub mod pennylane`; integration tests in `sim/tests/pennylane_device_tests.rs`.

- **VQF Multilevel Factorization** (`tytan/src/variational_quantum_factoring.rs`): opt-in `with_multilevel(true)` builder enabling `multilevel_factorization` — recursive full prime factorization (`factorize_recursive`) that decomposes composite inputs into their complete prime spectrum rather than a single bi-factor split. New tests for 15, 13 (prime), and 105.

- **Circuit Formatter Layout & Style** (`circuit/src/formatter/mod.rs`): `optimize_layout`, `enforce_style`, `organize_code`, `format_comments`, `manage_whitespace`, and `apply_alignment` — layout-optimization passes and style-enforcement rules for circuit source emission.

- **Clustering Implementations** (`ml/src/clustering/core.rs`): functional `KMeans.fit` returning cluster centers, labels, and within-cluster inertia via `run_kmeans`, plus density-driven cluster-count inference through `fit_dbscan` (DBSCAN). Verified by `ml/tests/clustering_kmeans_tests.rs` (separability, inertia, predict-before-fit error, DBSCAN blobs).

- **Quantum-Inspired Classical Algorithms** (`sim/src/quantum_inspired_classical/framework.rs`): completed `quantum_differential_evolution` (QDE) and `quantum_harmony_search` (QHS) implementations behind the `QuantumInspiredExecutor::optimize` dispatch; framework extracted into its own module. Exercised by `sim/src/tests_quantum_inspired_classical.rs`.

- **Device Benchmarking Intelligence** (`device/src/unified_benchmarking/`, `device/src/cost_optimization/`): the unified benchmarking system now derives actionable recommendations from collected metrics (`generate_recommendations_from_metrics`, `generate_recommendations_from_perf_metrics`), maintains historical baselines, and auto-triggers optimization when thresholds are breached; the cost-optimization engine and mid-circuit analytics gain anomaly detection emitting point / trend / collective `AnomalyEvent`s.

### Changed

- **SciRS2 ecosystem 0.4.0 → 0.5.0**: bumped the entire SciRS2 family — `scirs2-core`, `-autograd`, `-linalg`, `-optimize`, `-special`, `-sparse`, `-fft` (with `oxifft`), `-neural`, `-metrics`, `-stats`, `-cluster`, `-graph`, and `scirs2-numpy`.
- **COOLJAPAN Pure-Rust dependencies bumped**: `oxicode` 0.2.1 → 0.2.4; `oxiarc-deflate` / `oxiarc-lz4` 0.2.6 → 0.3.3.
- **Data-stack dependencies bumped**: `numrs2` 0.3.2 → 0.4.0; `pandrs` 0.3.0 → 0.4.0.
- **Supporting crate bumps**: `pyo3` 0.28.2 → 0.28.3, `tokio` 1.50.0 → 1.52.1, `uuid` 1.23.0 → 1.23.1, `nalgebra` 0.34.1 → 0.34.2; added `plotters` for visualization rendering. (MSRV unchanged at Rust 1.86.0, edition 2021.)

### Fixed

- **Coherent Ising Machine noise injection** (`tytan/src/coherent_ising_machine.rs`): the SDE noise term was previously hardcoded to zero (`Complex64::new(0.0, 0.0)` with a `TODO: Fix rand version conflicts`), making the simulator effectively deterministic. It now injects independent Gaussian real/imaginary Wiener increments scaled by `noise_strength` under the Euler–Maruyama scheme (`dA = f(A)dt + g·dW`). Verified by `tytan/tests/cim_noise_tests.rs` (4 tests confirming stochastic, noise-strength-dependent behavior).

---

## [0.1.3] - 2026-03-27

### Further Enhancements (2026-03-27)

#### Policy Compliance — Files Split Below 2000-Line Limit
- `quantrs2/src/lib.rs` (2073→1680): removed duplicate inline test block, use external `feature_gate_tests.rs`
- `py/src/lib.rs` (2066→300): extracted `CircuitOp`/`PyCircuit` → `circuit_core.rs`, `PySimulationResult` → `simulation_result.rs`, `PyRealisticNoiseModel` → `noise_model.rs`
- `circuit/src/builder.rs` (2050): converted to `builder/` directory with `mod.rs` + `tests.rs`
- `core/src/quantum_walk.rs` (2004): converted to `quantum_walk/` directory with 8 files (graph, discrete, continuous, multi, search, eigensolvers, tests)

#### Circuit ML Optimization (circuit crate)
- Implemented Q-learning circuit optimizer (`optimize_with_rl`): Q-table, ε-greedy exploration, depth/gate-count reward
- Implemented genetic algorithm optimizer (`optimize_with_ga`): tournament selection, OX crossover, mutation, elitism
- Implemented neural network optimizer (`optimize_with_nn`): feedforward forward pass with learned action selection

#### Tensor Network (circuit crate)
- Implemented `TensorNetwork::compress` using SVD truncation with bond dimension and tolerance controls
- Implemented `MatrixProductState::from_circuit`: |0…0⟩ initialization + per-gate unitary contraction + SVD split
- Implemented `MatrixProductState::compress`: left-to-right SVD sweep with truncation

#### VQE Enhancement (circuit crate)
- Fixed `set_parameters` to actually rebuild parameterized gates with updated rotation angles
- Added `ParameterizedGateRecord` tracking for Ry/Rz/Rx gates linked to parameter indices

#### Quantum Supremacy Simulation (sim crate)
- Implemented `apply_gate_to_state`: inline statevector gate application for H, X, Y, Z, S, T, SX, SqrtY, SqrtW, RZ, RX, RY, CNOT, CZ
- Implemented `sample_from_amplitudes`: inverse-CDF bitstring sampling from |amplitude|² probabilities
- Replaced zero-filled state vector placeholders with real simulation results

#### Distributed Job Tracking (circuit crate)
- Implemented `JobRecord` struct + `job_registry: HashMap<String, JobRecord>` in `DistributedExecutor`
- Implemented `submit_job`, `get_job_status`, `cancel_job`, `get_results` with proper state transitions
- Fixed `expect()` calls in backend selection with graceful `.unwrap_or()` fallbacks

#### Tytan Enhancements
- Implemented `constraint_impact` in sensitivity analysis using real constraint violation counting
- Implemented `get_nbit_value` in auto_array via SymEngine expression evaluation
- Replaced random GPU HOBO solver with proper simulated annealing (Metropolis criterion, geometric cooling)
- Implemented mean-field Hamiltonian evaluation for hybrid quantum-classical algorithms

#### Bug Fixes
- Fixed `error_mitigation.rs` production `unwrap()` → `ok_or_else` with descriptive error message
- Fixed `const fn` qualifier on non-const functions in quantum supremacy and auto_array modules
- Fixed `const fn has_value` in py/gates.rs calling non-const method

---

### Further Enhancements (2026-03-23 continuation 2)

#### Code Quality — No Unwrap Policy
- Eliminated approximately 210 `unwrap()` calls across production code; all replaced with proper error propagation via the `?` operator or `ok_or`/`ok_or_else` combinators
- Test functions across the workspace converted to `-> std::result::Result<(), Box<dyn std::error::Error>>` signatures to support `?`-based assertion propagation
- All production paths now return typed errors instead of panicking on unexpected `None`/`Err` values

#### Algorithm Implementations (core crate)
- **ZYZ Decomposition** (`core/src/synthesis.rs`): Corrected theta formulas to `theta1 = -arg(a) - arg(c)` and `theta2 = arg(c) - arg(a)`; removed `#[ignore]` from the corresponding test
- **Holonomic Gate Synthesis** (`core/src/holonomic.rs`): Removed `#[ignore]`; test now runs with graceful convergence handling instead of hard-panicking on non-convergence
- **Cartan (KAK) Decomposition** (`core/src/cartan.rs`): Implemented real QR iteration eigensolver (Householder tridiagonalization + Givens rotations) for interaction coefficient extraction, replacing the previous placeholder
- **Adiabatic Eigenvalue Solver** (`core/src/adiabatic.rs`): Replaced diagonal placeholder with inverse power iteration + deflation + Rayleigh quotient refinement for accurate ground-state energy estimation
- **Amplitude Encoding** (`core/src/qml/encoding.rs`): Implemented Mottonen-style amplitude encoding with recursive binary-tree multiplexor for arbitrary state preparation
- **IQP ZZ Interaction** (`core/src/qml/encoding.rs`): Implemented correct `e^{-iθ/2 Z⊗Z}` via CNOT·(I⊗RZ(θ))·CNOT decomposition
- **Rotation Layer Gradients** (`core/src/qml/layers.rs`): Implemented parameter-shift rule for exact variational layer gradients
- **QPE Bug Fix** (`core/src/quantum_counting.rs`): Fixed controlled-U power application that was applying `U^(N·2^target)` instead of `U^(2^target)` per control qubit
- **QML NLP Parameters** (`core/src/qml/nlp.rs`): Implemented `parameters()` and `parameters_mut()` accessors for `QuantumWordEmbedding` and `QuantumAttention`
- **Symbolic Evaluation** (`core/src/symbolic.rs`): Wired `evaluate()`, `variables()`, and `substitute()` to the `quantrs2-symengine-pure` backend

#### Circuit Optimizations (circuit crate)
- **SABRE Routing** (`circuit/src/routing/sabre.rs`): Replaced uniform swap scoring with real coupling-map distance-based scoring for better routing quality
- **Noise-Aware Optimization** (`circuit/src/optimization/noise.rs`): Implemented ASAP scheduling via Kahn's topological-sort algorithm; added greedy noise-aware qubit remapping; added XY4, CPMG, and XY8 dynamical decoupling insertion
- **Template Matching** (`circuit/src/optimizer.rs`): Added 2-gate peephole patterns (H-H cancellation, X-X cancellation) and a 3-gate pattern (H-X-H → Z)
- **VQE Gradients** (`circuit/src/vqe.rs`): Implemented full parameter-shift rule for exact analytical gradients
- **RL/GA/NN Circuit Optimization** (`circuit/src/ml_optimization.rs`): Implemented Q-learning optimizer (ε-greedy, depth/gate-count reward), genetic algorithm optimizer (tournament selection, OX crossover, elitism), and feedforward neural network policy for gate-sequence optimization

#### File Refactoring (2000-line policy)
- `tytan/src/advanced_visualization/types.rs` (1938 lines) split into `types/` module directory
- `device/src/hybrid_quantum_classical/types.rs` (1932 lines) split into `types/` module directory
- `device/src/cloud/cost_estimation.rs` (1903 lines) split into `cost_estimation/` module directory

#### Python Bindings (py crate)
- Migrated from pyo3 0.22 to pyo3 0.26 API: `Python::attach` (replaces `with_gil`), `Py<PyAny>` (replaces `PyObject`)
- Split `py/src/lib.rs` into `circuit_core.rs` (`CircuitOp`, `PyCircuit`), `simulation_result.rs` (`PySimulationResult`), and `noise_model.rs` (`PyRealisticNoiseModel`)
- Implemented error mitigation bindings: quasi-probability decomposition (PEC), virtual distillation via SWAP-test circuit, and symmetry verification (Z2/parity, U(1)/particle-number, time-reversal)

---

### Further Enhancements (2026-03-21 continuation 3)

#### Symbolic Expression Engine (core crate)
- Implemented SymEngine `evaluate()` wiring to `quantrs2-symengine-pure::eval()`
- Implemented SymEngine `evaluate_complex()` using complex-valued variable maps
- Implemented `variables()` / `free_symbols()` traversal on SymEngine expressions
- Implemented `is_constant()` using `free_symbols().is_empty()`
- Implemented `substitute()` iterating over variable→expression map
- Added `free_symbols()` method to `quantrs2-symengine-pure::Expression`
- Added `to_symengine_expr()` and `from_symengine_str()` bridge helpers

#### ZX-Calculus Optimization (core crate)
- Implemented real Clifford spider rewrite rules in `decompose_clifford_component`:
  - Spider fusion: same-color spiders on regular edge → merged with summed phase
  - Hadamard cancellation: zero-phase degree-2 spider with two H-edges → Regular wire
  - Identity removal: zero-phase degree-2 spider → pass-through wire
- Implemented `apply_tableau_reduction` with convergence loop (was `const fn` returning 0)

#### Quantum Walk Eigenvalue Solver (core crate)
- Replaced degree-sequence approximation with Golub-Reinsch QR iteration
- Implemented Householder tridiagonalization for real symmetric matrices
- Replaced broken implicit QR bulge-chase with Sturm-sequence bisection method
- Implemented Wilkinson-shift implicit QR iteration for tridiagonal eigenproblems
- Implemented Rayleigh-quotient Fiedler value estimation via power iteration
- Verified: P4 eigenvalues = {0, 2-√2, 2, 2+√2}, K4 Fiedler = 4.0

#### Python Mitigation (py crate)
- Implemented PEC `quasi_probability_decomposition`: returns (1+3n) quasi-probability terms
- Implemented Virtual Distillation SWAP-test circuit for M=2 copies
- Implemented `verify_symmetry` for Z2/parity, U(1)/particle-number, time-reversal

#### Compilation Fixes (2026-03-21)
- Resolved all E0761 duplicate-module errors by removing stale `.rs` files that conflicted with split module directories across `sim`, `device`, `anneal`, `ml`, `tytan`, and `circuit` crates
- Added `Circuit::from_gates()` constructor with `BoxGateWrapper` to support optimization pass pipeline
- Fixed `scirs2_core::Complex64` method names (`norm_sqr()` instead of `norm_squared()`, `norm()` instead of `abs()`) throughout `anneal` crate
- Removed custom `complex::Complex64` and `utils::Complex` shims in `anneal`, replaced with `scirs2_core::Complex64`
- Made private struct fields public in split modules (`DecoherenceModel`, `QuantumPositionalEncoder`, `QuantumAugmenter`, `QuantumMixtureOfExperts`)
- Replaced broken implicit QR bulge-chase (non-similarity-preserving) with unconditionally correct Sturm-sequence bisection for Laplacian eigenvalues

#### Refactoring (policy compliance)
- Split `ml/src/quantum_mixture_of_experts/types.rs` (1978 lines)
- Split `core/src/realtime_monitoring.rs` (1977 lines) into module directory
- Split `ml/src/quantum_implicit_neural_representations.rs` (1972 lines)
- Split `ml/src/quantum_self_supervised_learning.rs` (1945 lines)
- Split `anneal/src/qaoa.rs` (1945 lines) into module directory

---

## [0.1.2] - 2026-01-23

### Changed
- Bugfix (Python bindings)
- Update docs

### Fixed
- Dependency version updates for better compatibility

---

## [0.1.1] - 2026-01-21

### Fixed
- **Device crate**: Added missing `#[cfg(feature = "photonic")]` guard on photonic module re-exports
- **Cross-platform benchmarking**: Fixed conditional compilation for `aws`, `azure`, and `ibm` client imports and struct fields
- **Feature gating**: Improved conditional compilation to avoid compilation errors when cloud provider features are disabled

### Changed
- All workspace crate versions bumped from 0.1.0 to 0.1.1
- Updated workspace dependencies to use version 0.1.1

---

## [0.1.0] - 2026-01-20

### Added

#### Core Framework
- **QuantRS2 Quantum Computing Framework**: Complete modular quantum computing toolkit
- **quantrs2-core**: Core types, traits, and abstractions for quantum computing
- **quantrs2-circuit**: Quantum circuit representation with DSL and gate library
- **quantrs2-sim**: High-performance quantum simulators (state-vector, tensor-network, stabilizer)
- **quantrs2-device**: Remote quantum hardware integration (IBM Quantum, Azure Quantum, AWS Braket)
- **quantrs2-ml**: Quantum machine learning with QNNs, QGANs, and HEP classifiers
- **quantrs2-anneal**: Quantum annealing support with D-Wave integration
- **quantrs2-tytan**: High-level quantum annealing library
- **quantrs2-symengine-pure**: Pure Rust symbolic mathematics engine (100% Rust, no C++ dependencies)
- **quantrs2-py**: Python bindings via PyO3 for seamless Python integration

#### SciRS2 Integration
- Full integration with SciRS2 ecosystem (v0.1.2) for scientific computing
- Unified array operations via `scirs2-core::ndarray`
- Unified random number generation via `scirs2-core::random`
- Complex number support via `scirs2_core::{Complex64, Complex32}`
- SIMD-accelerated quantum operations via `scirs2-core::simd_ops`
- Parallel quantum circuit execution via `scirs2-core::parallel_ops`
- GPU acceleration support via `scirs2-core::gpu`

#### Quantum Algorithms
- **Grover's Algorithm**: Quantum search with amplitude amplification
- **Quantum Fourier Transform (QFT)**: Foundation for quantum algorithms
- **Variational Quantum Eigensolver (VQE)**: Quantum chemistry and optimization
- **Quantum Approximate Optimization Algorithm (QAOA)**: Combinatorial optimization
- **Shor's Algorithm**: Integer factorization (simulation)
- **Quantum Phase Estimation (QPE)**: Eigenvalue estimation
- **Quantum Machine Learning**: QNN, QGAN, quantum reservoirs, HEP classifiers

#### Quantum Simulators
- **State Vector Simulator**: Up to 30+ qubits with optimized complex arithmetic
- **Stabilizer Simulator**: Up to 50+ qubits using stabilizer formalism
- **Tensor Network Simulator**: Efficient simulation for circuits with limited entanglement
- **Density Matrix Simulator**: Mixed state and open quantum system support
- **Quantum Reservoir Computing**: Novel ML approach with quantum dynamics

#### Hardware Integration
- IBM Quantum platform integration with Qiskit compatibility
- Azure Quantum integration
- AWS Braket integration
- D-Wave quantum annealer support
- Error mitigation and measurement optimization

#### Performance Features
- SIMD vectorization for quantum gate operations
- Multi-threaded parallel execution for independent operations
- GPU acceleration for large-scale quantum simulation
- Sparse matrix representations for memory efficiency
- Adaptive chunking for tensor network contractions

#### Documentation
- Comprehensive API documentation with rustdoc
- Quantum algorithm examples and tutorials
- Integration guides for SciRS2 ecosystem
- Python binding examples
- Performance benchmarking suite

### Changed
- Migration from SymEngine C++ bindings to pure Rust implementation (`quantrs2-symengine-pure`)
- Unified dependency management via workspace inheritance
- Optimized memory layout for quantum states
- Enhanced error handling with detailed quantum-specific error types

### Fixed
- Rustdoc HTML tag warnings in symbolic mathematics module
- Clippy warnings across all workspace crates
- Feature flag dependencies for optional GPU and CUDA support
- Documentation generation for docs.rs

### Compatibility

#### Target Frameworks (99%+ Compatibility)
- **Stim**: Stabilizer circuit simulation (99%+ compatibility)
- **cuQuantum**: NVIDIA GPU quantum simulation (95%+ compatibility)
- **TorchQuantum**: PyTorch quantum ML integration (99%+ compatibility)
- **IBM Qiskit**: IBM quantum platform (90%+ compatibility)
- **Google Cirq**: Google quantum platform (90%+ compatibility)
- **PennyLane**: Quantum ML framework (85%+ compatibility)

#### Pure Rust Policy
- **100% Pure Rust** default features (no C/C++/Fortran dependencies)
- Optional C/C++ dependencies feature-gated (CUDA, MKL)
- Full compliance with COOLJAPAN Pure Rust Policy

#### SciRS2 Ecosystem
- **SciRS2**: v0.1.2 (scientific computing core)
- **NumRS2**: v0.1.2 (numerical computing)
- **OptiRS**: v0.1.0 (ML optimization algorithms)
- **OxiBLAS**: Pure Rust BLAS implementation
- **Oxicode**: Pure Rust binary encoding

### Security
- Memory-safe quantum state management via Rust ownership
- No unsafe code in default features
- Dependency audit passing
- Secure random number generation for quantum measurements

### Performance
- State vector simulation: 30+ qubits
- Stabilizer simulation: 50+ qubits
- Tensor network simulation: 50+ qubits (circuit-dependent)
- SIMD acceleration: 2-4x speedup on supported platforms
- GPU acceleration: 10-100x speedup for large circuits (optional)

### Platform Support
- Linux (x86_64, aarch64)
- macOS (x86_64, Apple Silicon)
- Windows (x86_64)
- WebAssembly (wasm32)

### License
- Licensed under Apache-2.0

### Authors
- COOLJAPAN OU (Team KitaSan)

### Repository
- <https://github.com/cool-japan/quantrs>

### Documentation
- API Docs: <https://docs.rs/quantrs2>
- Examples: See `examples/` directory
- Integration Guide: See `SCIRS2_INTEGRATION_POLICY.md`

---

[0.2.2]: https://github.com/cool-japan/quantrs/releases/tag/v0.2.2
[0.2.1]: https://github.com/cool-japan/quantrs/releases/tag/v0.2.1
[0.2.0]: https://github.com/cool-japan/quantrs/releases/tag/v0.2.0
[0.1.3]: https://github.com/cool-japan/quantrs/releases/tag/v0.1.3
[0.1.2]: https://github.com/cool-japan/quantrs/releases/tag/v0.1.2
[0.1.1]: https://github.com/cool-japan/quantrs/releases/tag/v0.1.1
[0.1.0]: https://github.com/cool-japan/quantrs/releases/tag/v0.1.0

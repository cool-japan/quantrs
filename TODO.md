# QuantRS2 Roadmap

## Current Version: 0.2.3

## v0.2.3 (in progress, branch: 0.2.3)

## v0.2.2 (released 2026-12-14)

- [x] **Security hardening of untrusted-input parsers** — OpenQASM 2.0 import, OpenQASM 3.0 parser (nesting/expression depth limits, linear lexer, `if`/`while` condition fix), enhanced QASM compiler, PennyLane device (`MAX_DEVICE_WIRES`, `with_max_wires`), Stim parser/executor/DEM (`StimParseLimits`, `from_str_with_limits`), symengine-pure parser/serializer, and Tytan problem DSL now return errors instead of stack overflow, panic, or unbounded allocation.
- [x] **`quantrs2` facade `device` feature** — `quantrs2-device` is now pulled in with its `scheduling`, `scirs2` and `security` features, so `device` and `full` build again.
- [x] **Python `__version__`** — Python packages report the release version (native module reads `CARGO_PKG_VERSION`).
- [x] **x25519-dalek advisory** — `x25519-dalek` 2.0.1 → 3.0.0 (replaces `curve25519-dalek` 4.1.3, RUSTSEC-2026-0620).
- [x] **rustdoc link fixes** — 31 intra-doc links fixed; `cargo doc` builds with `-D warnings`.
- [x] **`quantrs2-device` README** — `security` feature description corrected.
- [x] **Unused `pest` / `pest_derive` removed from `quantrs2-circuit`** — they pulled `psm` (C and assembly) into the default build.
- [x] **Quiet `quantrs2` build script** — informational `cargo:warning` lines only with `CARGO_TERM_VERBOSE`.
- [x] **Dependency updates** — SciRS2 0.6.6, pyo3 0.30.1 (abi3-py39, Python >= 3.9), oxiarc 0.4.2, raised minimum versions of other workspace dependencies.

### Discovered follow-ups (2026-12-14)

- [ ] **QASM 2.0 import** — multiple `qreg`s map to overlapping `QubitId`s; multi-line `gate` definitions fail to import.
- [ ] **QASM 3.0 parser** — operator chains longer than 256 operands are rejected (symengine-pure and the Tytan DSL build balanced trees instead).
- [ ] **Stim** — `QUBIT_COORDS` takes the qubit from its parenthesised argument (Stim puts the coordinates there); `DetectorErrorModel::from_circuit` is still a stub.
- [ ] **PennyLane** — circuits needing more than 10 wires cannot use the `DynamicCircuit` path (11 wires unsupported).
- [ ] **symengine-pure** — `to_bytes`/`from_bytes` is lossy for compound expressions.
- [ ] **Tytan DSL** — the lexer rejects `=`; constraint lists fail across newlines; the `sum`/`forall` examples do not parse; penalty cross-terms are only expanded for Variable×Variable (constraints with more than 2 terms are incomplete).
- [ ] **`quantrs2-device` features** — does not compile without its default `scheduling`/`scirs2`/`security` features (the facade, py and examples now enable them explicitly); its `security` feature enables `aes-gcm`/`x25519-dalek`, which no code uses.
- [ ] **Pure Rust default build of `quantrs2-tytan`** — tytan depends on `reqwest` unconditionally (the `sampler::hardware` clients), and reqwest's `rustls` feature uses the `aws-lc-rs` crypto provider, so tytan's default build compiles C (`aws-lc-sys`). Making the HTTP clients an off-by-default feature changes the default API, so it belongs in a minor release. (`quantrs2-device` and `quantrs2-anneal` use reqwest only behind their off-by-default cloud features.)
- [ ] **Leftover macOS link directives** — `sim/build.rs` links the Accelerate framework and `libc++`, `core/build.rs` links `libc++`, and the `circuit`/`tytan`/`examples` build scripts set `CXXFLAGS`; nothing calls into them since the C SymEngine/OpenBLAS dependencies were removed.
- [ ] **Unused dependencies** — cargo-machete reports unused dependencies in core, circuit, ml, tytan, device, py and examples; `py/wasm/` has a Cargo.toml but no sources, and the `npm-publish.yml` workflow, which builds it with wasm-pack on every release tag, has failed on each one since at least v0.1.3 (`failed to parse manifest at py/wasm/Cargo.toml`: it inherits `version.workspace` without being a workspace member).
- [ ] **Slow tests** — `ml/tests/qml_core_regression.rs` (minutes in debug builds under load) and `circuit` `solovay_kitaev` tests (~100 s).
- [ ] **Dependencies** — unmaintained dependencies (chrono, chrono-tz, ttf-parser, unsafe-libyaml) are ignored in `deny.toml` with reasons; 58 dependencies have newer (some major) releases not taken in 0.2.2.
- [ ] **`quantrs2_sim::telemetry::benchmark_telemetry`** — writes its export to `./test_telemetry_export` in the caller's working directory, so the `sim` test that calls it writes into the source tree; the 1.2 MB `sim/test_telemetry_export/telemetry.json` it produced is tracked in git and shipped in the `quantrs2-sim` package. Export to a directory under `std::env::temp_dir()` instead and remove the tracked file.
- [ ] **Stale `Recent Updates` sections in crate docs** — the `Recent Updates (vX.Y.Z)` sections of the `lib.rs` crate docs (`quantrs2`, `anneal`, `circuit`, `device`, `ml`, `py`, `tytan`) get a new version heading each cycle, but their bullets still describe 0.1.x work (e.g. "SciRS2 v0.5.0", "119+ tests"); rewrite them from the CHANGELOG or drop them.
- [ ] **Leftover files in published packages** — `anneal/src/comprehensive_integration_testing.rs.backup`, the `*.rs.disabled` / `*.rs.ignore` tests and benches of `device`, `ml` and `tytan`, and the `test_*.py` scripts at the top of `core` are packaged; add `exclude` (or `include`) lists. Not packaged but tracked in git: the compiled `examples/src/bin/ultrathink_simple_demo` (Mach-O executable) and `py/.coverage`.

## v0.2.1 (released 2026-08-30)

### Stub-resolution cycle (2026-06-21)

- [x] **A. SciRS2 platform detection** (`core/src/platform/detector.rs`) — wired `scirs2_core::simd_ops::PlatformCapabilities::detect()` into `detect_platform_capabilities`/`detect_simd_capabilities`. Kept superior runtime `is_x86_feature_detected!` probing; OR-in SciRS2's build-time AVX2/AVX512/NEON flags as fallback, upgraded AVX512 from compile-time `cfg!` to runtime detection; unknown-arch branch now uses SciRS2's summary. Both TODOs removed. Verified: `core` lib builds clean.
- [x] **B. Batch-optimized gate detection** (`core/src/batch/operations.rs`) — `apply_gate_sequence_batch` now detects fixed (non-parameterized) gates by `GateOp::name()` and caches their compiled matrices per-sequence (CNOT chains / Hadamard layers compile once); parameterized gates recompile per call. Added `is_fixed_single_qubit_gate`/`is_fixed_two_qubit_gate`/`compile_single_qubit_matrix`/`compile_two_qubit_matrix`. Verified: `test_apply_gate_sequence_batch_matches_manual` (optimized vs naive equivalence over H/CNOT-chain/RZ) passes.
- [x] **C. QASM constant register sizes** (`circuit/src/qasm/parser.rs`) — `SymbolType::Constant(f64)` now carries the evaluated value; added `eval_const_expr` (literals incl. pi/tau/euler, `Variable` lookup, full `Binary`/`Unary`/`Function` arithmetic) + `resolve_register_size`. `qubit[n]`/`bit[n]` resolve `n` from prior `const`; undefined → `UndefinedIdentifier`, non-integer → `TypeMismatch`. Verified: 3 new tests pass (`const n = 5` → 5-qubit reg; `2+3` arithmetic; undefined errors).
- [x] **D. CV gate-sequence optimization** (`device/src/photonic/cv_gates.rs`) — `optimize()` now coalesces adjacent same-mode `PhaseRotation` (sum θ mod 2π) and `Displacement` (sum α) in a forward pass, with identity removal before and after (extracted to `remove_identities`). Verified with `--features "photonic,ibm"`: 4 new tests pass (π/2+π/2→π; D(α)·D(−α) cancels; D(1)·D(2)=D(3); different modes stay separate).
- [x] **E. Scheduling public-API test refactor** (`device/tests/advanced_scheduling_tests.rs`) — replaced the 6 commented-out internal-access TODOs with assertions through `register_backend`/`get_available_backends_debug`. Accounts for `create_test_scheduler` pre-registering 3 backends. Verified: all 6 scheduling tests pass.
- [x] **F. tytan GPU stub-backend honesty** (`tytan/src/gpu_kernels.rs`, `gpu_memory_pool.rs`, `gpu_benchmark.rs`, `benchmark/hardware.rs`) — removed **fabricated** GPU specs (`8192 MB`/`64 CU`/`1500 MHz`) and fake `1 ms` latency. `benchmark/hardware.rs` now reports the backend's *actual* `DeviceInfo` (zeros for the stub) and propagates the real `measure_kernel_latency`. `gpu_benchmark.rs` uses a separate minimal local `GpuContext` whose `new(0)` always succeeds — so the old code *always* returned the fabricated string under `feature=scirs`; now honestly reports specs unavailable. `compile_kernel`/`free_raw` placeholders replaced with honest stub-contract docs. Verified: `tytan --features scirs` builds + clippy clean.
- [x] **G. Metal backend honest detection** (`sim/src/gpu_metal.rs`, `gpu_linalg_metal.rs`) — `is_available`/`is_mps_available`/`get_device_info` now report truth via `scirs2_core::simd_ops::PlatformCapabilities::detect().metal_available` instead of bare `false`. Module/method TODO markers converted to honest "scaffolding — not implemented" docs; compute paths still return honest errors. Verified: `sim` lib builds + clippy clean.

**Verification status (2026-06-21):** all 7 tasks built, tested, and clippy-clean. core+circuit (`--all-targets`), device (`--features photonic,ibm --all-targets`), sim (`--all-targets`), tytan (`--features scirs`) all green. Full workspace `cargo build` green. Targeted tests: B (1), C (3), D (4), E (6) all pass.

- [x] **Bonus: fixed pre-existing `sim` test-target breakage** (from the CUDA commit, blocked `cargo nextest run -p quantrs2-sim` and clippy `--all-targets`): missing `FPGAStats` import in `fpga_acceleration/functions.rs` tests; `opencl_amd_backend.rs`/`tpu_acceleration.rs` tests matched on `Result` requiring the simulator `Ok` type to be `Debug` — switched to matching `result.err()`. Verified: 9 sim tests pass, `sim --all-targets` clippy clean.

### Discovered follow-ups (2026-06-21)

- [ ] **Photonic feature cannot compile standalone** — `device/src/photonic/device.rs` (and 8 other backend modules: aws/azure/ibm/neutral_atom/topological/honeywell/rigetti/continuous_variable) impl the **async** `QuantumDevice`/`CircuitExecutor` trait, but that trait variant is gated `#[cfg(feature = "ibm")]` in `device/src/lib.rs:353,385` (sync variant otherwise). So `--features photonic` (or aws/azure/etc.) alone fails with E0195/E0277; only works combined with `ibm`. Fix: gate the async traits on the union of all async-backend features (or an internal `_async_device` feature each enables). Out of scope for the stub cycle — needs testing across every backend feature combination.

## v0.2.0 (released 2026-06-06, branch: 0.2.0)

- [x] **Build fix** — removed broken `serialization` feature from scirs2-core in workspace `Cargo.toml`; this feature transitively pulled `oxiarc-lz4/zstd 0.2.8` which referenced `oxiarc_core::cancel`/`progress` paths that don't exist in `oxiarc-core 0.3.0`, blocking the entire workspace from compiling.
- [x] **HOBO energy library** (`tytan/src/sampler/energy.rs`) — unified 3-body and 4-body PUBO energy evaluation with early-out pruning; wired into `PopulationAnnealing`, `SimulatedAnnealing`, and `GASampler` replacing per-sampler incomplete implementations. See [tytan/TODO.md](tytan/TODO.md) for full design notes.
- [x] **Clippy fixes** — `manual_checked_ops` in `sim/src/cuda/kernels.rs`, `map_unwrap_or` in `quantrs2/src/diagnostics.rs`.
- [x] **CIM stochastic noise** (`tytan/src/coherent_ising_machine.rs`) — replaced hardcoded zero noise with Euler-Maruyama Gaussian increments via `scirs2_core::random::RandNormal`. CIM now converges stochastically as designed.
- [x] **HOBO 3/4-body parallelization** (`tytan/src/sampler/energy.rs`) — outer-loop `into_par_iter` for n≥32 (3-body) / n≥16 (4-body) with scalar fallback for small tensors.
- [x] **ML k-means clustering** (`ml/src/clustering/core.rs`) — replaced placeholder `fit`/`predict` with Lloyd's algorithm and k-means++ greedy initialization. Real inertia = sum of squared within-cluster distances. DBSCAN path uses iterative union-find.
- [x] **Quantum Differential Evolution + Quantum Harmony Search** (`sim/src/quantum_inspired_classical/types.rs`) — replaced `NotImplemented` stubs with DE/rand/1/bin + quantum tunneling, and HS harmony memory + quantum pitch adjustment respectively. 73 new tests added workspace-wide; total 5267 tests pass.
- [x] **Classical QAOA + Classical VQE + Quantum Ant Colony** (`sim/src/quantum_inspired_classical/framework.rs`) — replaced `NotImplemented` stubs with sinusoidal gamma/beta schedule (QAOA), coordinate-descent parameter-shift (VQE), and 10-level pheromone roulette with quantum interference (ACO). Signatures updated from `&self` to `&mut self`.
- [x] **Quantum-inspired framework completions** (`sim/src/quantum_inspired_classical/framework.rs`) — `train_ml_model` (linear W·x+b SGD + tunneling perturbations), `sample` (Metropolis-Hastings MCMC with quantum jump proposals + full `SampleStatistics`), `solve_linear_algebra` (Gauss-Seidel for complex A·x=b), `solve_graph_problem` (greedy graph coloring + max-cut with quantum tunneling + BFS `GraphMetrics`).
- [x] **Device noise characterization stubs** (`device/src/scirs2_noise_characterization_enhanced/impls.rs`) — `calculate_error_bars` (Wald 95% CI), `calculate_fit_confidence_interval` (residual SE on decay-constant fit). Crosstalk mitigation (`device/src/advanced_crosstalk_mitigation/prediction.rs`) — bootstrap fallbacks for Bayesian/ensemble/dropout uncertainty; Adams-MacKay BOCPD changepoint detection with NIG prior; exponential-smoothing + ARIMA fallbacks for deep learning forecasting stubs.
- [x] **`quantum_inspired_classical/types.rs` refactoring** — split 2529-line file into `types.rs` (734 lines, data structures), `framework.rs` (1711 lines, `impl QuantumInspiredFramework`), and `extra_types.rs` (103 lines, `QuantumInspiredUtils`). Total 5270 tests pass.
- [x] **VQA objective evaluator stubs** (`device/src/vqa_support/objectives.rs`) — implemented TSP/MIS/Portfolio/custom cost functions (graph-aware), `simulate_circuit_exact` (RY product statevector), finite/central/forward/natural/automatic gradient methods (self-referential via `self.evaluate()`), and all evaluation types: cost (Z expectation), classification (cross-entropy), regression (MSE), fidelity (state overlap), expectation value (parity). Gradient methods changed from static `fn` to `&self` for function-evaluation access.
- [x] **JIT compiler multi-qubit stubs** (`sim/src/jit_compilation/compiler.rs`) — `apply_multi_qubit_gate`: controlled-gate expansion for 3+ qubits via 4×4 matrix on first two targets; `extract_gates_from_instructions`: graceful handling of `FusedOperation`/`Prefetch`/`Barrier` instructions; `TensorContraction`/`SparseOperation` in `execute_matrix_operations`: matrix application via existing single/two-qubit primitives.
- [x] **Hardware HOBO quadratization** (`tytan/src/sampler/hardware/{fpga,nec,hitachi,fujitsu}.rs`, `tytan/src/sampler/energy.rs`) — `hobo_to_qubo`: Rosenberg quadratization reducing 3-body PUBO to QUBO with auxiliary variables and penalty terms (P = (1 + max|T|) × n). Hardware samplers now call `hobo_to_qubo` + `run_qubo`, then strip `_aux_` entries from result assignments.
- [x] **execute_vqa gradient-descent loop** (`device/src/vqa_support/mod.rs`) — replaced async placeholder with synchronous gradient-descent loop: `evaluate()` → track best → `compute_gradient()` → `params -= grad * 0.01`; `analyze_convergence` statistics; `VQAResult` with full history. Step size 0.01 with configurable max_iterations and convergence_tolerance.
- [x] **Error mitigation Lagrange extrapolation** (`sim/src/error_mitigation.rs`) — replaced Richardson extrapolation fallback for degree > 2 with full Lagrange polynomial interpolation at x=0: `L(0) = Σ_i y_i * Π_{j≠i}(-x_j) / (x_i - x_j)`. Handles arbitrary noise scaling points beyond linear/quadratic Richardson.
- [x] **STIM REPEAT block parser** (`sim/src/stim_parser/types.rs`, `functions.rs`) — rewrote `StimCircuit::from_str` to handle multi-line `REPEAT N { … }` blocks via peekable line iterator with brace-terminated body accumulation. Recursive `from_str` call on the body; `parse_repeat` now returns `Repeat { count, instructions: body }` for single-line forms instead of `NotImplemented`.
- [x] **Cache-optimized two-qubit gate** (`sim/src/cache_optimized_layouts.rs`) — implemented `apply_two_qubit_gate_cache_optimized`: iterates over |00⟩ corner states, applies logical↔physical qubit permutation, extracts and updates 4 amplitudes `[|00⟩, |01⟩, |10⟩, |11⟩]` using the 4×4 gate matrix. Cache-friendly access pattern exploiting layout metadata.
- [x] **BBM92 and SARG04 QKD protocols** (`ml/src/crypto.rs`) — implemented `bbm92_protocol` (entanglement-based, ~50% key retention via basis sifting on maximally entangled Bell pairs) and `sarg04_protocol` (BB84 variant with unambiguous state discrimination, ~25% key retention via USD conclusive-measurement filter). Dispatch wired in `run_qkd`.

## Completed in v0.1.3 (2026-03-27)

- [x] ZYZ decomposition fix (`core/src/synthesis.rs`)
- [x] Holonomic gate synthesis fix (`core/src/holonomic.rs`)
- [x] KAK/Cartan decomposition real eigensolver (`core/src/cartan.rs`)
- [x] Adiabatic eigenvalue solver (inverse power iteration + deflation) (`core/src/adiabatic.rs`)
- [x] QPE bug fix — controlled-U power application (`core/src/quantum_counting.rs`)
- [x] No-unwrap policy compliance — ~210 `unwrap()` calls eliminated across production code
- [x] QML encoding: Mottonen amplitude encoding + IQP ZZ interaction (`core/src/qml/encoding.rs`)
- [x] QML layer gradients: parameter-shift rule (`core/src/qml/layers.rs`)
- [x] QML NLP `parameters()` / `parameters_mut()` accessors (`core/src/qml/nlp.rs`)
- [x] License standardized to Apache-2.0 only (COOLJAPAN Policy 2026+)
- [x] SciRS2 upgraded from 0.3.4 → 0.4.0
- [x] PyO3 0.28.2 compatibility fixes (`PyObject`→`Py<PyAny>`, `with_gil`→`attach_unchecked`)
- [x] Circuit ML optimization (Q-learning, genetic algorithm, neural network optimizers)
- [x] Tensor network enhancements (SVD compress, MPS `from_circuit`, MPS compress)
- [x] VQE enhancement (`set_parameters` fix, `ParameterizedGateRecord`)
- [x] Quantum supremacy simulation
- [x] SABRE routing, noise-aware optimization
- [x] ZX-calculus optimization (Clifford spider rewrite rules)
- [x] Quantum walk eigenvalue solver
- [x] Python mitigation bindings (PEC, virtual distillation, symmetry verification)
- [x] Dependencies upgraded (wgpu 29.0.1, uuid 1.23.0)
- [x] All subcrate README.md and Cargo.toml metadata completed

## 1.0 Release Goals

- [x] Finalize public API for 1.0 release (completed 2026-04-28)
  - **Goal:** Concrete 1.0 API surface hardening: (a) add `#[non_exhaustive]` to all public enums/structs likely to gain variants; (b) fix naming-convention violations across the workspace; (c) audit and annotate `quantrs2/src/lib.rs` re-exports with doc comments and `#[doc(hidden)]` where appropriate; (d) add crate-level `//!` rustdoc to every `lib.rs` that lacks one; (e) ensure all `pub use` re-exports in the top-level aggregator crate have accompanying documentation.
  - **Design:** Error enum sweep across core/sim/anneal/tytan/circuit/ml/device — add `#[non_exhaustive]` to extensible enums. Naming audit via clippy. Crate `//!` sweep for core/sim/anneal/circuit/ml/device. `quantrs2/src/lib.rs` audit with `#[doc(hidden)]` on internal-but-pub items.
  - **Files:** `quantrs2/src/lib.rs`, `core/src/lib.rs`, `sim/src/lib.rs`, `anneal/src/lib.rs`, `tytan/src/lib.rs`, `circuit/src/lib.rs`, `ml/src/lib.rs`, `device/src/lib.rs` — targeted attribute + doc additions. No new files.
  - **Prerequisites:** None.
  - **Tests:** `cargo clippy --all-features --all-targets -- -D warnings` green. `cargo doc --no-deps -p quantrs2` zero warnings.
  - **Risk:** `#[non_exhaustive]` may break exhaustive `match` in tests — add wildcard arms where needed.
- [x] Complete documentation for all public interfaces (completed 2026-04-28)
  - **Goal:** Zero rustdoc warnings workspace-wide. Every `pub fn`, `pub struct`, `pub enum`, and `pub trait` across all 10 crates must have at least one `///` doc line. Top 10 most-used public APIs per crate get runnable `# Examples` blocks.
  - **Design:** Per-crate grep for bare `pub` items without preceding `///`. Add missing doc comments and `//!` module-level blocks. Add compilable `# Examples` for the 10 most-important types/functions per crate.
  - **Files:** Doc-comment additions across all module source files. No new files.
  - **Prerequisites:** Item 1 (API finalization) — complete first to stabilize the pub surface.
  - **Tests:** `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace` zero warnings. `cargo test --doc --workspace --all-features` all examples pass.
  - **Risk:** Large mechanical scope — hundreds of pub items; mitigated by systematic per-crate approach.
- [x] Add comprehensive examples for all major features (completed 2026-04-28)
  - **Goal:** 15 runnable `examples/*.rs` binaries across 6 crates (core, sim, anneal, tytan, circuit, ml), each 100–200 lines demonstrating a key capability. Runnable via `cargo run --example <name> -p quantrs2-<crate>`.
  - **Design:** core (bell_pair, grover_search, quantum_phase_estimation), sim (state_vector_demo, mps_ghz, noisy_circuit), anneal (ising_ground_state, max_cut_annealing), tytan (number_partition, max_cut_qubo, knapsack_pubo), circuit (compile_and_route, zx_optimize), ml (qnn_xor, amplitude_encoding).
  - **Files:** 15 new `examples/*.rs` across 6 crates (~2500 LoC). Modify each crate's `Cargo.toml` for `[[example]]` stanzas as needed.
  - **Prerequisites:** None — uses stable existing APIs only.
  - **Tests:** All 15 examples run exit-0 via `cargo run --example <name> -p quantrs2-<crate> --all-features`.
  - **Risk:** Examples may expose latent API bugs — fix any found rather than working around them.
- [x] Add contribution guidelines

## SymEngine Integration (quantrs2-symengine-pure — 5,739 LoC, 333 public APIs)

- [x] Complete SymEngine pure-Rust implementation (parser, eval, diff, simplify, quantum, matrix)
- [x] Complete the patching of the `symengine` crate → replaced with `symengine-pure`
- [x] Fix type and function reference issues → pure-Rust rewrite, no C/Fortran deps
- [x] Test compatibility with the D-Wave system

## Module-Specific Roadmaps

- [quantrs2-tytan](tytan/TODO.md)
- [quantrs2-py](py/TODO.md)

## Stubs to implement (added 2026-06-12 by /cooljapan-stub-check)

Resolved 2026-06-21 in the [Stub-resolution cycle](#stub-resolution-cycle-2026-06-21) above (8 of 10):

- [x] `quantrs-sim`: `gpu_metal.rs` → **Task G** (honest scirs2-backed Metal detection; compute path stays honest-error, not fabricated)
- [x] `quantrs-sim`: `gpu_linalg_metal.rs` → **Task G**
- [x] `quantrs-tytan`: `gpu_kernels.rs`/`gpu_memory_pool.rs`/`gpu_benchmark.rs`/`benchmark/hardware.rs` → **Task F** (removed fabricated GPU specs; honest stub-contract)
- [x] `quantrs-device`: `photonic/cv_gates.rs:613` → **Task D** (phase-rotation/displacement coalescing)
- [x] `quantrs-device`: `tests/advanced_scheduling_tests.rs` → **Task E** (public-API refactor; source API already existed)
- [x] `quantrs-core`: `batch/operations.rs:365` → **Task B** (name-based fixed-gate detection + matrix cache)
- [x] `quantrs-core`: `platform/detector.rs:9,52` → **Task A** (scirs2 `PlatformCapabilities` integration)
- [x] `quantrs-circuit`: `qasm/parser.rs:585,651` → **Task C** (constant register-size resolution)

Remaining (2 of 10) — genuinely blocked on external GPU APIs; current code is **honest** (returns errors / caches), not fabricated:

- [ ] `quantrs-ml`: `gpu_backend_impl.rs:147` — Re-implement parameter application when GPU API is updated. **Blocked:** the entire GPU simulation path is intentionally disabled in beta.1 (`execute_circuit_typed` returns `MLError::NotSupported` before reaching the parameter code). Honest today; re-enable once the scirs2-core GPU sim/write-back API stabilizes — the parameter-application TODO is downstream of that.
- [ ] `quantrs-core`: `gpu/scirs2_adapter.rs:293` — Use SciRS2 kernel compilation when its API is available. **Blocked:** `compile_kernel` honestly caches kernel source and returns `Ok`; `register_compiled_kernel` (line 737) is already a real in-process registry. No SciRS2 GPU-kernel *compiler* API exists yet to delegate to. Honest today; no action until SciRS2 exposes one.

---

## Stubs to implement (added 2026-06-22 by /cooljapan-stub-check)

- [ ] **quantrs** `quantrs-py`: `py/src/circuit_core.rs:652` — `TODO`: `Implement GPU-based noise simulation`
  - **Priority:** P2  **Scope:** medium  **Cross-project:** none
  - **Approach:** In `simulate_with_noise`, when `use_gpu` and a GPU is present, route the advanced noise model through the existing GPU statevector backend (apply noise channels as Kraus-op statevector updates on-device) instead of the current `println!` + CPU fallback.
  - **Risk:** GPU statevector path is intentionally disabled in beta.1 elsewhere (see `ml/gpu_backend_impl.rs`); this is only fully realizable once the on-device statevector write-back API stabilizes, so it may stay CPU-fallback until then.
- [ ] **quantrs** `quantrs-tytan`: `tytan/tests/compile_tests.rs:165` — `TODO`: `This test needs to be rewritten to use expressions instead of raw matrix`
  - **Priority:** P2  **Scope:** small  **Cross-project:** none
  - **Approach:** Re-enable the commented-out `test_compile_matrix_input` by constructing the 3x3 QUBO via the expression/`SymbolBuilder` API rather than a raw `Array2`, then assert the compiled model matches the expected linear/quadratic terms.
  - **Risk:** Gated behind `#[cfg(feature = "dwave")]`; verify the expression API exposes equivalent symmetric quadratic-term construction.
- [ ] **quantrs** `quantrs-core`: `core/src/quantum_counting.rs:7` — `TODO`: `current implementations are simplified versions; full implementations` (module-level)
  - **Priority:** P2  **Scope:** large  **Cross-project:** OxiFFT
  - **Approach:** Replace the simplified quantum-counting/amplitude-estimation routines with full QPE-backed implementations (proper inverse-QFT phase register, eigenphase extraction) so counts derive from estimated amplitudes rather than the approximation.
  - **Risk:** Large algorithmic surface; needs careful QPE/iQFT correctness and may lean on OxiFFT for the transform. Low confidence this is a single-pass change — likely multi-step.

### Known external-blocked placeholders (not actionable)

- `ml/src/gpu_backend_impl.rs:147` — re-implement parameter application when GPU API updated. The whole GPU sim path returns `MLError::NotSupported` (disabled in beta.1) before reaching this code; blocked on scirs2-core GPU sim/write-back API. (Already tracked in the 2026-06-21 cycle.)
- `core/src/gpu/scirs2_adapter.rs:293` — `compile_kernel` honestly caches source; no SciRS2 GPU-kernel compiler API to delegate to yet.
- `core/src/gpu/scirs2_adapter.rs:722` — `register_quantum_kernel` already keeps a real in-process `OnceLock` registry; the TODO only concerns delegating to a not-yet-existing SciRS2 kernel-registry API.
- `core/src/optimization/compression.rs:266` — Tucker decomposition splits real/imag because `scirs2-linalg` Tucker is Float-only; blocked on an upstream `scirs2-linalg` Complex-Tucker request (cross-project, upstream).
- `device/src/crosstalk.rs:25` — `scirs2_signal` not yet available; honest pending-dependency note.

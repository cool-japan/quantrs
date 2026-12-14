# Building and Testing QuantRS2 on macOS

This document covers platform-specific information for building and testing QuantRS2 on macOS (verified on Apple Silicon). A default build needs nothing beyond the Rust toolchain and the Xcode command line tools. It is pure Rust except for `aws-lc-sys`, the C crypto library behind the HTTPS client of `quantrs2-tytan`, which is built from bundled sources with the Xcode C compiler.

## Prerequisites

- Rust toolchain, version 1.86.0 or newer (`rust-version` in the root `Cargo.toml`), e.g. via [rustup](https://rustup.rs).
- Xcode command line tools (C compiler and linker): `xcode-select --install`.

No SymEngine, GMP, MPFR, libclang or OpenBLAS installation is needed. The C SymEngine bindings are gone; symbolic maths uses the pure-Rust `quantrs2-symengine-pure` (facade feature `symengine`, also used by the `dwave` feature of `quantrs2-tytan`).

## Build Configuration

Several `build.rs` files contain macOS-specific settings:

- `sim/build.rs` links the `Accelerate` framework and `c++` on macOS.
- `core/build.rs` links `c++` on macOS.
- `circuit/build.rs`, `tytan/build.rs` and `examples/build.rs` set a `CXXFLAGS` environment variable.

Both libraries ship with macOS, so nothing has to be installed. No QuantRS2 code calls into Accelerate or C++ (there are no `extern "C"` blocks or `#[link]` attributes in the crates); these directives are leftovers from the earlier C SymEngine/OpenBLAS era and are harmless.

## Testing

On 2026-12-14, on macOS (Apple Silicon), both of the following passed:

```bash
cargo nextest run --workspace                  # default features: 5,545 passed, 73 skipped
cargo nextest run --workspace --all-features   # all features:     5,810 passed, 74 skipped
```

`--all-features` is therefore supported on macOS.

### Optional features

- **`dwave`** (`quantrs2-tytan`): pure Rust (uses `quantrs2-symengine-pure`); no C++ toolchain setup.
- **`gpu`** (`quantrs2-tytan`): uses the `ocl` crate and links the OpenCL framework, which ships with macOS. Tests that need a compatible GPU may fail on systems without one.
- **Python bindings** (`quantrs2-py`, and the `python` feature of `quantrs2-core`; pyo3 with `abi3-py39`): need a Python 3.9 or newer interpreter at build time. Wheels are built with maturin (`py/pyproject.toml`).

## Troubleshooting

1. **GPU test failures:** expected on systems without compatible GPU hardware or OpenCL support.
2. **`no Python 3.x interpreter found` (from the `pyo3-ffi` build script):** install Python 3.9 or newer, or build without the Python bindings (e.g. skip `quantrs2-py` and the `python` feature).
3. **Stale build artifacts:** try `cargo clean` and rebuild.

## CI/CD Considerations

For continuous integration on macOS, run the same commands as above (`cargo nextest run --workspace`, optionally with `--all-features`; requires cargo-nextest).

## Performance Notes

- GPU features require compatible hardware and drivers.
- SciRS2 integration provides additional performance optimizations when enabled.

## Getting Help

If you encounter platform-specific build issues:

1. Verify that the Xcode command line tools are installed: `xcode-select --install`.
2. Verify the Rust toolchain meets the minimum version above.
3. Open an issue with the full build log.

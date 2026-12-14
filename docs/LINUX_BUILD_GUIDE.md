# Building QuantRS2 on Linux

The commands below use Debian/Ubuntu package names. A default build is pure Rust except for `aws-lc-sys`, the C crypto library behind the HTTPS client of `quantrs2-tytan`, so it needs a C compiler.

## 1. Prerequisites

- Rust toolchain, version 1.86.0 or newer (`rust-version` in the root `Cargo.toml`; edition 2021), e.g. via [rustup](https://rustup.rs).
- A C compiler (`build-essential`). The HTTPS client (`reqwest` with `rustls`, crypto provider `aws-lc-rs`) compiles `aws-lc-sys`, and `quantrs2-tytan` depends on `reqwest` unconditionally.

```bash
sudo apt-get update
sudo apt-get install -y build-essential
```

No SymEngine, GMP, MPFR, libclang or bindgen setup is needed. The C SymEngine bindings crate (`quantrs2-symengine-sys`) no longer exists; symbolic maths uses the pure-Rust `quantrs2-symengine-pure`.

## 2. Build and test

```bash
cargo build --workspace
cargo nextest run --workspace      # requires cargo-nextest
```

## 3. Additional requirements for `--all-features`

`cargo build --workspace --all-features` also builds the optional parts below.

- Python bindings (`quantrs2-py`, and the `python` feature of `quantrs2-core`; pyo3 with `abi3-py39`): Python 3.9 or newer and its development files.
  ```bash
  sudo apt-get install -y python3 python3-dev
  ```
  Without Python, the `pyo3-ffi` build script fails with `no Python 3.x interpreter found`.
- OpenCL GPU samplers (`gpu` feature of `quantrs2-tytan`, via the `ocl` crate): an OpenCL ICD loader at build time and an OpenCL driver at run time.
  ```bash
  sudo apt-get install -y ocl-icd-opencl-dev   # build time
  sudo apt-get install -y pocl-opencl-icd      # CPU driver; or install your GPU vendor's ICD
  ```
  Without the loader, linking fails with `cannot find -lOpenCL`.

## 4. Python wheel

`py/pyproject.toml` uses `maturin` as its build backend:

```bash
pip install maturin
cd py
maturin build --release        # wheel is written to target/wheels
# or: maturin develop --release  (install into the active virtualenv)
```

## 5. Common errors

| Error | Cause and fix |
|---|---|
| `no Python 3.x interpreter found` | Install `python3` and `python3-dev` |
| `cannot find -lOpenCL` | Install `ocl-icd-opencl-dev`, or build without the `gpu` feature |
| `linker cc not found` / `aws-lc-sys` build failure | Install `build-essential` |

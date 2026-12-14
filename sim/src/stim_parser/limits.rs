//! Resource limits for parsing untrusted Stim circuit text.
//!
//! A few bytes of Stim text can describe an enormous amount of work: a single
//! large qubit index makes the executor allocate a dense `4·n²`-byte
//! stabilizer tableau, and nested `REPEAT` blocks multiply their counts.
//! [`StimCircuit::from_str`](super::StimCircuit::from_str) therefore applies
//! the default [`StimParseLimits`]; use
//! [`StimCircuit::from_str_with_limits`](super::StimCircuit::from_str_with_limits)
//! to raise or lower them.

/// Default for [`StimParseLimits::max_qubits`].
pub const MAX_STIM_QUBITS: usize = 10_000;

/// Default for [`StimParseLimits::max_repeat_count`].
pub const MAX_STIM_REPEAT_COUNT: usize = 1_000_000;

/// Default for [`StimParseLimits::max_repeat_depth`].
pub const MAX_STIM_REPEAT_DEPTH: usize = 64;

/// Default for [`StimParseLimits::max_expanded_operations`].
pub const MAX_STIM_EXPANDED_OPERATIONS: usize = 10_000_000;

/// Bound on observable indices (`OBSERVABLE_INCLUDE(k)` needs `k` below it).
///
/// The executor keeps one record for every index up to the largest one used.
pub const MAX_STIM_OBSERVABLES: usize = 1 << 16;

/// Resource limits applied while parsing Stim circuit text.
///
/// The limits bound the size of the parsed circuit, not the time it takes to
/// simulate: the cost of each gate and measurement grows with the number of
/// qubits. Services that execute untrusted circuits should lower the limits
/// to fit their own budget.
///
/// ```
/// use quantrs2_sim::stim_parser::{StimCircuit, StimParseLimits};
///
/// let mut limits = StimParseLimits::default();
/// limits.max_qubits = 100;
/// assert!(StimCircuit::from_str_with_limits("H 99", &limits).is_ok());
/// assert!(StimCircuit::from_str_with_limits("H 100", &limits).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct StimParseLimits {
    /// Largest number of qubits the circuit may use.
    ///
    /// That is one more than its largest qubit index, counted across every
    /// instruction, including those inside `REPEAT` blocks.
    pub max_qubits: usize,
    /// Largest count of a single `REPEAT` block.
    pub max_repeat_count: usize,
    /// Deepest nesting of `REPEAT` blocks.
    pub max_repeat_depth: usize,
    /// Largest number of operations the circuit expands to.
    ///
    /// Counts every instruction target (qubit, qubit pair, measurement-record
    /// target, Pauli target or coordinate; at least one per instruction) and
    /// every `REPEAT` iteration, once for each time its enclosing blocks
    /// repeat.
    pub max_expanded_operations: usize,
}

impl StimParseLimits {
    /// The default limits.
    pub const fn new() -> Self {
        Self {
            max_qubits: MAX_STIM_QUBITS,
            max_repeat_count: MAX_STIM_REPEAT_COUNT,
            max_repeat_depth: MAX_STIM_REPEAT_DEPTH,
            max_expanded_operations: MAX_STIM_EXPANDED_OPERATIONS,
        }
    }
}

impl Default for StimParseLimits {
    fn default() -> Self {
        Self::new()
    }
}

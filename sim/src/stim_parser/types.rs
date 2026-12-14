//! Auto-generated module
//!
//! 🤖 Generated with [SplitRS](https://github.com/cool-japan/splitrs)

use crate::error::{Result, SimulatorError};
use crate::stabilizer::StabilizerGate;

use std::collections::HashMap;

use super::limits::StimParseLimits;
use super::text_parser::parse_stim_text;

/// Pauli operator type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauliType {
    I,
    X,
    Y,
    Z,
}
/// Stim circuit representation
#[derive(Debug, Clone)]
pub struct StimCircuit {
    /// Instructions in the circuit
    pub instructions: Vec<StimInstruction>,
    /// Number of qubits (inferred from max qubit index)
    pub num_qubits: usize,
    /// Metadata/comments
    pub metadata: Vec<String>,
}
impl StimCircuit {
    /// Create new empty Stim circuit
    pub fn new() -> Self {
        Self {
            instructions: Vec::new(),
            num_qubits: 0,
            metadata: Vec::new(),
        }
    }
    /// Add an instruction.
    ///
    /// `num_qubits` grows to cover every qubit the instruction (or, for
    /// `REPEAT`, its body) acts on.
    pub fn add_instruction(&mut self, instruction: StimInstruction) {
        self.num_qubits = self.num_qubits.max(instruction.qubit_bound());
        self.instructions.push(instruction);
    }
    /// Parse from Stim format string, enforcing the default limits.
    ///
    /// See [`StimParseLimits`].
    ///
    /// # Errors
    ///
    /// Returns an error for malformed input — unknown instructions, invalid
    /// arguments or probabilities, unbalanced `REPEAT` blocks — and for input
    /// exceeding the default limits.
    pub fn from_str(s: &str) -> Result<Self> {
        Self::from_str_with_limits(s, &StimParseLimits::default())
    }
    /// Parse from Stim format string, enforcing `limits`.
    ///
    /// Each line holds one instruction; `REPEAT <count> {` opens a block
    /// that the matching `}` closes, and blocks nest. Text after `#` is a
    /// comment; whole-line comments outside blocks are also kept in
    /// [`StimCircuit::metadata`].
    ///
    /// # Errors
    ///
    /// Returns an error for malformed input, and
    /// [`SimulatorError::InvalidInput`] for input exceeding `limits`.
    pub fn from_str_with_limits(s: &str, limits: &StimParseLimits) -> Result<Self> {
        parse_stim_text(s, limits)
    }
    /// Get all gates (excluding measurements, resets, comments)
    pub fn gates(&self) -> Vec<StabilizerGate> {
        self.instructions
            .iter()
            .filter_map(|inst| match inst {
                StimInstruction::SingleQubitGate { gate_type, qubit } => {
                    Some(gate_type.to_stabilizer_gate(*qubit))
                }
                StimInstruction::TwoQubitGate {
                    gate_type,
                    control,
                    target,
                } => Some(gate_type.to_stabilizer_gate(*control, *target)),
                _ => None,
            })
            .collect()
    }
    /// Get measurement instructions
    pub fn measurements(&self) -> Vec<(MeasurementBasis, Vec<usize>)> {
        self.instructions
            .iter()
            .filter_map(|inst| match inst {
                StimInstruction::Measure { basis, qubits } => Some((*basis, qubits.clone())),
                _ => None,
            })
            .collect()
    }
    /// Get reset instructions
    pub fn resets(&self) -> Vec<Vec<usize>> {
        self.instructions
            .iter()
            .filter_map(|inst| match inst {
                StimInstruction::Reset { qubits } => Some(qubits.clone()),
                _ => None,
            })
            .collect()
    }
    /// Convert to Stim format string
    pub fn to_stim_string(&self) -> String {
        let mut output = String::new();
        // An explicit stack instead of recursion: REPEAT blocks of circuits
        // built in code may nest arbitrarily deep.
        let mut blocks = vec![self.instructions.iter()];
        while let Some(block) = blocks.last_mut() {
            let Some(instruction) = block.next() else {
                blocks.pop();
                if !blocks.is_empty() {
                    output.push_str(&STIM_INDENT.repeat(blocks.len() - 1));
                    output.push_str("}\n");
                }
                continue;
            };
            output.push_str(&STIM_INDENT.repeat(blocks.len() - 1));
            match instruction {
                StimInstruction::SingleQubitGate { gate_type, qubit } => {
                    let gate_name = match gate_type {
                        SingleQubitGateType::H => "H",
                        SingleQubitGateType::S => "S",
                        SingleQubitGateType::SDag => "S_DAG",
                        SingleQubitGateType::SqrtX => "SQRT_X",
                        SingleQubitGateType::SqrtXDag => "SQRT_X_DAG",
                        SingleQubitGateType::SqrtY => "SQRT_Y",
                        SingleQubitGateType::SqrtYDag => "SQRT_Y_DAG",
                        SingleQubitGateType::X => "X",
                        SingleQubitGateType::Y => "Y",
                        SingleQubitGateType::Z => "Z",
                    };
                    output.push_str(&format!("{} {}\n", gate_name, qubit));
                }
                StimInstruction::TwoQubitGate {
                    gate_type,
                    control,
                    target,
                } => {
                    let gate_name = match gate_type {
                        TwoQubitGateType::CNOT => "CNOT",
                        TwoQubitGateType::CZ => "CZ",
                        TwoQubitGateType::CY => "CY",
                        TwoQubitGateType::SWAP => "SWAP",
                    };
                    output.push_str(&format!("{} {} {}\n", gate_name, control, target));
                }
                StimInstruction::Measure { basis, qubits } => {
                    let measure_name = match basis {
                        MeasurementBasis::Z => "M",
                        MeasurementBasis::X => "MX",
                        MeasurementBasis::Y => "MY",
                    };
                    output.push_str(&format!(
                        "{} {}\n",
                        measure_name,
                        qubits
                            .iter()
                            .map(|q| q.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::Reset { qubits } => {
                    output.push_str(&format!(
                        "R {}\n",
                        qubits
                            .iter()
                            .map(|q| q.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::Comment(comment) => {
                    output.push_str(&format!("# {}\n", comment));
                }
                StimInstruction::Tick => {
                    output.push_str("TICK\n");
                }
                StimInstruction::Detector {
                    coordinates,
                    record_targets,
                } => {
                    output.push_str("DETECTOR");
                    for coord in coordinates {
                        output.push_str(&format!(" {}", coord));
                    }
                    for target in record_targets {
                        output.push_str(&format!(" rec[{}]", target));
                    }
                    output.push('\n');
                }
                StimInstruction::ObservableInclude {
                    observable_index,
                    record_targets,
                } => {
                    output.push_str(&format!("OBSERVABLE_INCLUDE({})", observable_index));
                    for target in record_targets {
                        output.push_str(&format!(" rec[{}]", target));
                    }
                    output.push('\n');
                }
                StimInstruction::MeasureReset { basis, qubits } => {
                    let measure_name = match basis {
                        MeasurementBasis::Z => "MR",
                        MeasurementBasis::X => "MRX",
                        MeasurementBasis::Y => "MRY",
                    };
                    output.push_str(&format!(
                        "{} {}\n",
                        measure_name,
                        qubits
                            .iter()
                            .map(|q| q.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::Depolarize1 {
                    probability,
                    qubits,
                } => {
                    output.push_str(&format!(
                        "DEPOLARIZE1({}) {}\n",
                        probability,
                        qubits
                            .iter()
                            .map(|q| q.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::Depolarize2 {
                    probability,
                    qubit_pairs,
                } => {
                    output.push_str(&format!("DEPOLARIZE2({})", probability));
                    for (q1, q2) in qubit_pairs {
                        output.push_str(&format!(" {} {}", q1, q2));
                    }
                    output.push('\n');
                }
                StimInstruction::XError {
                    probability,
                    qubits,
                } => {
                    output.push_str(&format!(
                        "X_ERROR({}) {}\n",
                        probability,
                        qubits
                            .iter()
                            .map(|q| q.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::YError {
                    probability,
                    qubits,
                } => {
                    output.push_str(&format!(
                        "Y_ERROR({}) {}\n",
                        probability,
                        qubits
                            .iter()
                            .map(|q| q.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::ZError {
                    probability,
                    qubits,
                } => {
                    output.push_str(&format!(
                        "Z_ERROR({}) {}\n",
                        probability,
                        qubits
                            .iter()
                            .map(|q| q.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::PauliChannel1 { px, py, pz, qubits } => {
                    output.push_str(&format!(
                        "PAULI_CHANNEL_1({},{},{}) {}\n",
                        px,
                        py,
                        pz,
                        qubits
                            .iter()
                            .map(|q| q.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::PauliChannel2 {
                    probabilities,
                    qubit_pairs,
                } => {
                    output.push_str(&format!(
                        "PAULI_CHANNEL_2({})",
                        probabilities
                            .iter()
                            .map(|p| p.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    ));
                    for (q1, q2) in qubit_pairs {
                        output.push_str(&format!(" {} {}", q1, q2));
                    }
                    output.push('\n');
                }
                StimInstruction::CorrelatedError {
                    probability,
                    targets,
                } => {
                    output.push_str(&format!("E({})", probability));
                    for target in targets {
                        let pauli_char = match target.pauli {
                            PauliType::I => 'I',
                            PauliType::X => 'X',
                            PauliType::Y => 'Y',
                            PauliType::Z => 'Z',
                        };
                        output.push_str(&format!(" {}{}", pauli_char, target.qubit));
                    }
                    output.push('\n');
                }
                StimInstruction::ElseCorrelatedError {
                    probability,
                    targets,
                } => {
                    output.push_str(&format!("ELSE_CORRELATED_ERROR({})", probability));
                    for target in targets {
                        let pauli_char = match target.pauli {
                            PauliType::I => 'I',
                            PauliType::X => 'X',
                            PauliType::Y => 'Y',
                            PauliType::Z => 'Z',
                        };
                        output.push_str(&format!(" {}{}", pauli_char, target.qubit));
                    }
                    output.push('\n');
                }
                StimInstruction::ShiftCoords { shifts } => {
                    output.push_str(&format!(
                        "SHIFT_COORDS {}\n",
                        shifts
                            .iter()
                            .map(|s| s.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::QubitCoords { qubit, coordinates } => {
                    output.push_str(&format!(
                        "QUBIT_COORDS({}) {}\n",
                        qubit,
                        coordinates
                            .iter()
                            .map(|c| c.to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                StimInstruction::Repeat {
                    count,
                    instructions,
                } => {
                    output.push_str(&format!("REPEAT {} {{\n", count));
                    blocks.push(instructions.iter());
                }
            }
        }
        output
    }
    /// Get circuit statistics
    pub fn statistics(&self) -> CircuitStatistics {
        let mut num_gates = 0;
        let mut num_measurements = 0;
        let mut num_resets = 0;
        let mut gate_counts = std::collections::HashMap::new();
        for instruction in &self.instructions {
            match instruction {
                StimInstruction::SingleQubitGate { gate_type, .. } => {
                    num_gates += 1;
                    *gate_counts.entry(format!("{:?}", gate_type)).or_insert(0) += 1;
                }
                StimInstruction::TwoQubitGate { gate_type, .. } => {
                    num_gates += 1;
                    *gate_counts.entry(format!("{:?}", gate_type)).or_insert(0) += 1;
                }
                StimInstruction::Measure { qubits, .. } => {
                    num_measurements += qubits.len();
                }
                StimInstruction::Reset { qubits } => {
                    num_resets += qubits.len();
                }
                _ => {}
            }
        }
        CircuitStatistics {
            num_qubits: self.num_qubits,
            num_gates,
            num_measurements,
            num_resets,
            gate_counts,
        }
    }
}
/// Indentation of one `REPEAT` nesting level in [`StimCircuit::to_stim_string`].
const STIM_INDENT: &str = "    ";
/// Pauli target for correlated errors
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PauliTarget {
    pub pauli: PauliType,
    pub qubit: usize,
}
/// Stim instruction type
#[derive(Debug, Clone, PartialEq)]
pub enum StimInstruction {
    /// Single-qubit gate
    SingleQubitGate {
        gate_type: SingleQubitGateType,
        qubit: usize,
    },
    /// Two-qubit gate
    TwoQubitGate {
        gate_type: TwoQubitGateType,
        control: usize,
        target: usize,
    },
    /// Measurement
    Measure {
        basis: MeasurementBasis,
        qubits: Vec<usize>,
    },
    /// Reset operation
    Reset { qubits: Vec<usize> },
    /// Comment (ignored during execution)
    Comment(String),
    /// Barrier/tick (for timing information)
    Tick,
    /// Detector annotation for error correction
    /// DETECTOR [coords...] rec[-1] rec[-2] ...
    Detector {
        coordinates: Vec<f64>,
        record_targets: Vec<i32>,
    },
    /// Observable annotation for logical observables
    /// OBSERVABLE_INCLUDE(k) rec[-1] rec[-2] ...
    ObservableInclude {
        observable_index: usize,
        record_targets: Vec<i32>,
    },
    /// Measure and reset to |0⟩
    /// MR q1 q2 ...
    MeasureReset {
        basis: MeasurementBasis,
        qubits: Vec<usize>,
    },
    /// Single-qubit depolarizing noise
    /// DEPOLARIZE1(p) q1 q2 ...
    Depolarize1 {
        probability: f64,
        qubits: Vec<usize>,
    },
    /// Two-qubit depolarizing noise
    /// DEPOLARIZE2(p) q1 q2 q3 q4 ...
    Depolarize2 {
        probability: f64,
        qubit_pairs: Vec<(usize, usize)>,
    },
    /// X error (bit flip)
    /// X_ERROR(p) q1 q2 ...
    XError {
        probability: f64,
        qubits: Vec<usize>,
    },
    /// Y error (bit-phase flip)
    /// Y_ERROR(p) q1 q2 ...
    YError {
        probability: f64,
        qubits: Vec<usize>,
    },
    /// Z error (phase flip)
    /// Z_ERROR(p) q1 q2 ...
    ZError {
        probability: f64,
        qubits: Vec<usize>,
    },
    /// Pauli channel (single qubit)
    /// PAULI_CHANNEL_1(px, py, pz) q1 q2 ...
    PauliChannel1 {
        px: f64,
        py: f64,
        pz: f64,
        qubits: Vec<usize>,
    },
    /// Pauli channel (two qubits)
    /// PAULI_CHANNEL_2(p_IX, p_IY, ..., p_ZZ) q1 q2
    PauliChannel2 {
        probabilities: Vec<f64>,
        qubit_pairs: Vec<(usize, usize)>,
    },
    /// Correlated error
    /// CORRELATED_ERROR(p) X1 Y2 Z3 ... or shorthand: E(p) X1 Y2 Z3 ...
    CorrelatedError {
        probability: f64,
        targets: Vec<PauliTarget>,
    },
    /// Else correlated error (conditional on previous E not triggering)
    /// ELSE_CORRELATED_ERROR(p) X1 Y2 Z3 ...
    ElseCorrelatedError {
        probability: f64,
        targets: Vec<PauliTarget>,
    },
    /// Shift coordinate system
    /// SHIFT_COORDS [dx, dy, dz, ...]
    ShiftCoords { shifts: Vec<f64> },
    /// Qubit coordinates
    /// QUBIT_COORDS(q) x y z ...
    QubitCoords { qubit: usize, coordinates: Vec<f64> },
    /// Repeat block
    /// REPEAT N { ... }
    Repeat {
        count: usize,
        instructions: Vec<StimInstruction>,
    },
}
impl StimInstruction {
    /// One more than the largest qubit index this instruction acts on,
    /// including the body of a `REPEAT` block (0 if it acts on none).
    pub(super) fn qubit_bound(&self) -> usize {
        let mut bound = 0;
        // Iterative walk: REPEAT blocks may nest arbitrarily deep.
        let mut pending = vec![self];
        while let Some(instruction) = pending.pop() {
            match instruction {
                Self::Repeat { instructions, .. } => pending.extend(instructions),
                other => bound = bound.max(other.own_qubit_bound()),
            }
        }
        bound
    }
    /// [`Self::qubit_bound`] for one instruction, ignoring `REPEAT` bodies.
    fn own_qubit_bound(&self) -> usize {
        let after = |qubit: usize| qubit.saturating_add(1);
        let max_of = |qubits: &[usize]| qubits.iter().copied().max().map_or(0, after);
        let max_of_pairs = |pairs: &[(usize, usize)]| {
            pairs
                .iter()
                .map(|&(first, second)| first.max(second))
                .max()
                .map_or(0, after)
        };
        match self {
            Self::SingleQubitGate { qubit, .. } => after(*qubit),
            Self::TwoQubitGate {
                control, target, ..
            } => after((*control).max(*target)),
            Self::Measure { qubits, .. }
            | Self::Reset { qubits }
            | Self::MeasureReset { qubits, .. }
            | Self::Depolarize1 { qubits, .. }
            | Self::XError { qubits, .. }
            | Self::YError { qubits, .. }
            | Self::ZError { qubits, .. }
            | Self::PauliChannel1 { qubits, .. } => max_of(qubits),
            Self::Depolarize2 { qubit_pairs, .. } | Self::PauliChannel2 { qubit_pairs, .. } => {
                max_of_pairs(qubit_pairs)
            }
            Self::CorrelatedError { targets, .. } | Self::ElseCorrelatedError { targets, .. } => {
                targets
                    .iter()
                    .map(|target| target.qubit)
                    .max()
                    .map_or(0, after)
            }
            // QUBIT_COORDS is metadata: its parenthesised argument is not a
            // qubit the circuit acts on.
            Self::Comment(_)
            | Self::Tick
            | Self::Detector { .. }
            | Self::ObservableInclude { .. }
            | Self::ShiftCoords { .. }
            | Self::QubitCoords { .. }
            | Self::Repeat { .. } => 0,
        }
    }
    /// Number of targets this instruction carries (qubits, both qubits of
    /// each pair, record and Pauli targets, coordinates); `REPEAT` bodies are
    /// not included.
    pub(super) fn target_count(&self) -> usize {
        match self {
            Self::SingleQubitGate { .. } => 1,
            Self::TwoQubitGate { .. } => 2,
            Self::Measure { qubits, .. }
            | Self::Reset { qubits }
            | Self::MeasureReset { qubits, .. }
            | Self::Depolarize1 { qubits, .. }
            | Self::XError { qubits, .. }
            | Self::YError { qubits, .. }
            | Self::ZError { qubits, .. }
            | Self::PauliChannel1 { qubits, .. } => qubits.len(),
            Self::Depolarize2 { qubit_pairs, .. } | Self::PauliChannel2 { qubit_pairs, .. } => {
                qubit_pairs.len().saturating_mul(2)
            }
            Self::CorrelatedError { targets, .. } | Self::ElseCorrelatedError { targets, .. } => {
                targets.len()
            }
            Self::Detector {
                coordinates,
                record_targets,
            } => coordinates.len().saturating_add(record_targets.len()),
            Self::ObservableInclude { record_targets, .. } => record_targets.len(),
            Self::ShiftCoords { shifts } => shifts.len(),
            Self::QubitCoords { coordinates, .. } => coordinates.len(),
            Self::Comment(_) | Self::Tick | Self::Repeat { .. } => 0,
        }
    }
}
/// Single-qubit Clifford gate types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleQubitGateType {
    H,
    S,
    SDag,
    SqrtX,
    SqrtXDag,
    SqrtY,
    SqrtYDag,
    X,
    Y,
    Z,
}
impl SingleQubitGateType {
    /// Convert to stabilizer gate
    pub fn to_stabilizer_gate(self, qubit: usize) -> StabilizerGate {
        match self {
            Self::H => StabilizerGate::H(qubit),
            Self::S => StabilizerGate::S(qubit),
            Self::SDag => StabilizerGate::SDag(qubit),
            Self::SqrtX => StabilizerGate::SqrtX(qubit),
            Self::SqrtXDag => StabilizerGate::SqrtXDag(qubit),
            Self::SqrtY => StabilizerGate::SqrtY(qubit),
            Self::SqrtYDag => StabilizerGate::SqrtYDag(qubit),
            Self::X => StabilizerGate::X(qubit),
            Self::Y => StabilizerGate::Y(qubit),
            Self::Z => StabilizerGate::Z(qubit),
        }
    }
}
/// Two-qubit Clifford gate types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoQubitGateType {
    CNOT,
    CZ,
    CY,
    SWAP,
}
impl TwoQubitGateType {
    /// Convert to stabilizer gate
    pub fn to_stabilizer_gate(self, control: usize, target: usize) -> StabilizerGate {
        match self {
            Self::CNOT => StabilizerGate::CNOT(control, target),
            Self::CZ => StabilizerGate::CZ(control, target),
            Self::CY => StabilizerGate::CY(control, target),
            Self::SWAP => StabilizerGate::SWAP(control, target),
        }
    }
}
/// Measurement basis
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeasurementBasis {
    Z,
    X,
    Y,
}
/// Circuit statistics
#[derive(Debug, Clone)]
pub struct CircuitStatistics {
    pub num_qubits: usize,
    pub num_gates: usize,
    pub num_measurements: usize,
    pub num_resets: usize,
    pub gate_counts: std::collections::HashMap<String, usize>,
}
/// Error type helper for parsing
#[derive(Debug, Clone, Copy)]
pub(super) enum ErrorType {
    X,
    Y,
    Z,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stim_input_resource_bounds() {
        // H 10000000 used to imply a 10_000_001-qubit circuit and a ~400 TB
        // 4n² tableau allocation downstream; REPEAT usize::MAX used to run
        // effectively forever.
        assert!(StimCircuit::from_str("H 10000000").is_err());
        assert!(StimCircuit::from_str("REPEAT 18446744073709551615 { H 0 }").is_err());
        // Inputs within the bounds still parse.
        assert!(StimCircuit::from_str("REPEAT 2 {\nREPEAT 3 {\nH 0\n}\n}\n").is_ok());
    }
}

//! Line-oriented Stim text parser with real `REPEAT` block nesting.
//!
//! Blocks are tracked on an explicit stack rather than by recursion, and every
//! instruction is checked against [`StimParseLimits`] as soon as it is read,
//! so hostile input is rejected before it can allocate or expand much.

use crate::error::{Result, SimulatorError};

use super::functions::{parse_instruction, parse_repeat_header};
use super::limits::StimParseLimits;
use super::types::{StimCircuit, StimInstruction};

/// A `REPEAT` block whose closing `}` has not been read yet.
struct OpenBlock {
    count: usize,
    /// How many times each instruction of the body runs: the product of the
    /// counts of this block and all enclosing blocks (saturating).
    multiplier: usize,
    /// Line of the `REPEAT` header, for error messages.
    line_number: usize,
    instructions: Vec<StimInstruction>,
}

struct TextParser<'l> {
    limits: &'l StimParseLimits,
    circuit: StimCircuit,
    open_blocks: Vec<OpenBlock>,
    expanded_operations: usize,
    line_number: usize,
}

/// Parse Stim circuit text, enforcing `limits`.
pub(super) fn parse_stim_text(text: &str, limits: &StimParseLimits) -> Result<StimCircuit> {
    let mut parser = TextParser {
        limits,
        circuit: StimCircuit::new(),
        open_blocks: Vec::new(),
        expanded_operations: 0,
        line_number: 0,
    };
    for (index, line) in text.lines().enumerate() {
        parser.line_number = index + 1;
        parser.line(line)?;
    }
    parser.finish()
}

impl TextParser<'_> {
    fn line(&mut self, line: &str) -> Result<()> {
        let line = line.trim();
        if line.is_empty() {
            return Ok(());
        }
        if let Some(comment) = line.strip_prefix('#') {
            // A comment inside a REPEAT body is still an instruction the
            // executor steps over on every iteration.
            self.charge(self.multiplier())?;
            let comment = comment.trim().to_string();
            if self.open_blocks.is_empty() {
                self.circuit.metadata.push(comment.clone());
            }
            self.push(StimInstruction::Comment(comment));
            return Ok(());
        }
        // Anything after `#` is a trailing comment.
        let mut rest = line.find('#').map_or(line, |start| &line[..start]);
        // `{` and `}` may share a line with instructions: `REPEAT 2 { H 0 }`.
        while let Some(position) = rest.find(['{', '}']) {
            let before = rest[..position].trim();
            let opens = rest.as_bytes()[position] == b'{';
            rest = &rest[position + 1..];
            if opens {
                self.open_block(before)?;
            } else {
                self.statement(before)?;
                self.close_block()?;
            }
        }
        self.statement(rest.trim())
    }

    fn statement(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let instruction = parse_instruction(text).map_err(|e| {
            SimulatorError::InvalidOperation(format!("Line {}: {}", self.line_number, e))
        })?;

        let qubits = instruction.qubit_bound();
        if qubits > self.limits.max_qubits {
            return Err(self.limit_error(format!(
                "circuit implies {} qubits, exceeding the maximum of {}",
                qubits, self.limits.max_qubits
            )));
        }
        self.circuit.num_qubits = self.circuit.num_qubits.max(qubits);

        let cost = instruction.target_count().max(1);
        self.charge(cost.saturating_mul(self.multiplier()))?;
        self.push(instruction);
        Ok(())
    }

    fn open_block(&mut self, header: &str) -> Result<()> {
        let count = parse_repeat_header(header).map_err(|e| {
            SimulatorError::InvalidOperation(format!("Line {}: {}", self.line_number, e))
        })?;
        if count > self.limits.max_repeat_count {
            return Err(self.limit_error(format!(
                "REPEAT count {} exceeds the maximum of {}",
                count, self.limits.max_repeat_count
            )));
        }
        if self.open_blocks.len() >= self.limits.max_repeat_depth {
            return Err(self.limit_error(format!(
                "REPEAT blocks nested deeper than {} levels",
                self.limits.max_repeat_depth
            )));
        }
        // The loop itself runs `count` iterations every time it is reached,
        // even with an empty body.
        let parent_multiplier = self.multiplier();
        self.charge(count.max(1).saturating_mul(parent_multiplier))?;
        self.open_blocks.push(OpenBlock {
            count,
            multiplier: parent_multiplier.saturating_mul(count),
            line_number: self.line_number,
            instructions: Vec::new(),
        });
        Ok(())
    }

    fn close_block(&mut self) -> Result<()> {
        let block = self.open_blocks.pop().ok_or_else(|| {
            SimulatorError::InvalidOperation(format!(
                "Line {}: '}}' without a matching REPEAT block",
                self.line_number
            ))
        })?;
        self.push(StimInstruction::Repeat {
            count: block.count,
            instructions: block.instructions,
        });
        Ok(())
    }

    fn finish(self) -> Result<StimCircuit> {
        if let Some(block) = self.open_blocks.last() {
            return Err(SimulatorError::InvalidOperation(format!(
                "Line {}: REPEAT block is never closed (missing '}}')",
                block.line_number
            )));
        }
        Ok(self.circuit)
    }

    /// Append an instruction to the innermost open block, or to the circuit.
    fn push(&mut self, instruction: StimInstruction) {
        match self.open_blocks.last_mut() {
            Some(block) => block.instructions.push(instruction),
            None => self.circuit.instructions.push(instruction),
        }
    }

    fn multiplier(&self) -> usize {
        self.open_blocks.last().map_or(1, |block| block.multiplier)
    }

    fn charge(&mut self, operations: usize) -> Result<()> {
        self.expanded_operations = self.expanded_operations.saturating_add(operations);
        if self.expanded_operations > self.limits.max_expanded_operations {
            return Err(self.limit_error(format!(
                "circuit expands to more than {} operations",
                self.limits.max_expanded_operations
            )));
        }
        Ok(())
    }

    fn limit_error(&self, message: String) -> SimulatorError {
        SimulatorError::InvalidInput(format!("Line {}: {}", self.line_number, message))
    }
}

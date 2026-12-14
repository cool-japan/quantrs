//! Parser for `OpenQASM` 3.0

use super::ast::{
    BinaryOp, ClassicalRef, ComparisonOp, Condition, Declaration, Expression, ForLoop,
    GateDefinition, Literal, Measurement, QasmGate, QasmProgram, QasmRegister, QasmStatement,
    QubitRef, UnaryOp,
};
use std::collections::HashMap;
use std::str::FromStr;
use thiserror::Error;

/// Parser error types
#[derive(Debug, Error)]
pub enum ParseError {
    #[error("Unexpected token: {0}")]
    UnexpectedToken(String),

    #[error("Expected {expected}, found {found}")]
    ExpectedToken { expected: String, found: String },

    #[error("Invalid syntax: {0}")]
    InvalidSyntax(String),

    #[error("Undefined identifier: {0}")]
    UndefinedIdentifier(String),

    #[error("Type mismatch: {0}")]
    TypeMismatch(String),

    #[error("Invalid number: {0}")]
    InvalidNumber(String),

    #[error("Unexpected end of input")]
    UnexpectedEof,

    #[error("Version mismatch: expected 3.0, found {0}")]
    VersionMismatch(String),
}

/// Token types for lexing
#[derive(Debug, Clone, PartialEq)]
enum Token {
    // Keywords
    OpenQasm,
    Include,
    Qubit,
    Bit,
    Gate,
    Measure,
    Reset,
    Barrier,
    If,
    Else,
    For,
    While,
    In,
    Const,
    Def,
    Return,
    Delay,
    Ctrl,
    Inv,
    Pow,

    // Identifiers and literals
    Identifier(String),
    Integer(i64),
    Float(f64),
    String(String),

    // Operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Power,
    Assign,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Not,
    BitAnd,
    BitOr,
    BitXor,
    BitNot,
    Shl,
    Shr,
    Arrow,

    // Delimiters
    LeftParen,
    RightParen,
    LeftBracket,
    RightBracket,
    LeftBrace,
    RightBrace,
    Semicolon,
    Comma,
    Colon,
    Dot,

    // Special
    Eof,
}

/// Lexer for tokenizing QASM input
struct Lexer<'a> {
    input: &'a str,
    /// Byte offset of the character after `current` (always on a character
    /// boundary). A character index here made every step an O(n) scan, so
    /// lexing was quadratic in the input length.
    position: usize,
    current: Option<char>,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        let mut lexer = Lexer {
            input,
            position: 0,
            current: None,
        };
        lexer.advance();
        lexer
    }

    fn advance(&mut self) {
        self.current = self.peek();
        if let Some(ch) = self.current {
            self.position += ch.len_utf8();
        }
    }

    fn peek(&self) -> Option<char> {
        self.input
            .get(self.position..)
            .and_then(|rest| rest.chars().next())
    }

    fn skip_whitespace(&mut self) {
        while let Some(ch) = self.current {
            if ch.is_whitespace() {
                self.advance();
            } else if ch == '/' && self.peek() == Some('/') {
                // Skip line comment
                while self.current.is_some() && self.current != Some('\n') {
                    self.advance();
                }
            } else if ch == '/' && self.peek() == Some('*') {
                // Skip block comment
                self.advance(); // skip '/'
                self.advance(); // skip '*'
                while self.current.is_some() {
                    if self.current == Some('*') && self.peek() == Some('/') {
                        self.advance(); // skip '*'
                        self.advance(); // skip '/'
                        break;
                    }
                    self.advance();
                }
            } else {
                break;
            }
        }
    }

    fn read_identifier(&mut self) -> String {
        let mut result = String::new();
        while let Some(ch) = self.current {
            if ch.is_alphanumeric() || ch == '_' {
                result.push(ch);
                self.advance();
            } else {
                break;
            }
        }
        result
    }

    fn read_number(&mut self) -> Result<Token, ParseError> {
        let mut result = String::new();
        let mut has_dot = false;

        while let Some(ch) = self.current {
            if ch.is_numeric() {
                result.push(ch);
                self.advance();
            } else if ch == '.' && !has_dot && self.peek().is_some_and(char::is_numeric) {
                has_dot = true;
                result.push(ch);
                self.advance();
            } else if ch == 'e' || ch == 'E' {
                result.push(ch);
                self.advance();
                if let Some(sign_ch) = self.current {
                    if sign_ch == '+' || sign_ch == '-' {
                        result.push(sign_ch);
                        self.advance();
                    }
                }
            } else {
                break;
            }
        }

        if has_dot || result.contains('e') || result.contains('E') {
            result
                .parse::<f64>()
                .map(Token::Float)
                .map_err(|_| ParseError::InvalidNumber(result))
        } else {
            result
                .parse::<i64>()
                .map(Token::Integer)
                .map_err(|_| ParseError::InvalidNumber(result))
        }
    }

    fn read_string(&mut self) -> Result<String, ParseError> {
        let mut result = String::new();
        self.advance(); // skip opening quote

        while let Some(ch) = self.current {
            if ch == '"' {
                self.advance(); // skip closing quote
                return Ok(result);
            } else if ch == '\\' {
                self.advance();
                match self.current {
                    Some('n') => result.push('\n'),
                    Some('t') => result.push('\t'),
                    Some('r') => result.push('\r'),
                    Some('\\') => result.push('\\'),
                    Some('"') => result.push('"'),
                    _ => return Err(ParseError::InvalidSyntax("Invalid escape sequence".into())),
                }
                self.advance();
            } else {
                result.push(ch);
                self.advance();
            }
        }

        Err(ParseError::UnexpectedEof)
    }

    fn next_token(&mut self) -> Result<Token, ParseError> {
        self.skip_whitespace();

        match self.current {
            None => Ok(Token::Eof),
            Some(ch) => match ch {
                '+' => {
                    self.advance();
                    Ok(Token::Plus)
                }
                '*' => {
                    self.advance();
                    if self.current == Some('*') {
                        self.advance();
                        Ok(Token::Power)
                    } else {
                        Ok(Token::Star)
                    }
                }
                '/' => {
                    self.advance();
                    Ok(Token::Slash)
                }
                '%' => {
                    self.advance();
                    Ok(Token::Percent)
                }
                '(' => {
                    self.advance();
                    Ok(Token::LeftParen)
                }
                ')' => {
                    self.advance();
                    Ok(Token::RightParen)
                }
                '[' => {
                    self.advance();
                    Ok(Token::LeftBracket)
                }
                ']' => {
                    self.advance();
                    Ok(Token::RightBracket)
                }
                '{' => {
                    self.advance();
                    Ok(Token::LeftBrace)
                }
                '}' => {
                    self.advance();
                    Ok(Token::RightBrace)
                }
                ';' => {
                    self.advance();
                    Ok(Token::Semicolon)
                }
                ',' => {
                    self.advance();
                    Ok(Token::Comma)
                }
                ':' => {
                    self.advance();
                    Ok(Token::Colon)
                }
                '.' => {
                    self.advance();
                    Ok(Token::Dot)
                }
                '~' => {
                    self.advance();
                    Ok(Token::BitNot)
                }
                '"' => self.read_string().map(Token::String),
                '-' => {
                    self.advance();
                    if self.current == Some('>') {
                        self.advance();
                        Ok(Token::Arrow)
                    } else {
                        Ok(Token::Minus)
                    }
                }
                '=' => {
                    self.advance();
                    if self.current == Some('=') {
                        self.advance();
                        Ok(Token::Eq)
                    } else {
                        Ok(Token::Assign)
                    }
                }
                '!' => {
                    self.advance();
                    if self.current == Some('=') {
                        self.advance();
                        Ok(Token::Ne)
                    } else {
                        Ok(Token::Not)
                    }
                }
                '<' => {
                    self.advance();
                    match self.current {
                        Some('=') => {
                            self.advance();
                            Ok(Token::Le)
                        }
                        Some('<') => {
                            self.advance();
                            Ok(Token::Shl)
                        }
                        _ => Ok(Token::Lt),
                    }
                }
                '>' => {
                    self.advance();
                    match self.current {
                        Some('=') => {
                            self.advance();
                            Ok(Token::Ge)
                        }
                        Some('>') => {
                            self.advance();
                            Ok(Token::Shr)
                        }
                        _ => Ok(Token::Gt),
                    }
                }
                '&' => {
                    self.advance();
                    if self.current == Some('&') {
                        self.advance();
                        Ok(Token::And)
                    } else {
                        Ok(Token::BitAnd)
                    }
                }
                '|' => {
                    self.advance();
                    if self.current == Some('|') {
                        self.advance();
                        Ok(Token::Or)
                    } else {
                        Ok(Token::BitOr)
                    }
                }
                '^' => {
                    self.advance();
                    Ok(Token::BitXor)
                }
                _ if ch.is_alphabetic() || ch == '_' => {
                    let ident = self.read_identifier();
                    Ok(match ident.as_str() {
                        "OPENQASM" => Token::OpenQasm,
                        "include" => Token::Include,
                        "qubit" => Token::Qubit,
                        "bit" => Token::Bit,
                        "gate" => Token::Gate,
                        "measure" => Token::Measure,
                        "reset" => Token::Reset,
                        "barrier" => Token::Barrier,
                        "if" => Token::If,
                        "else" => Token::Else,
                        "for" => Token::For,
                        "while" => Token::While,
                        "in" => Token::In,
                        "const" => Token::Const,
                        "def" => Token::Def,
                        "return" => Token::Return,
                        "delay" => Token::Delay,
                        "ctrl" => Token::Ctrl,
                        "inv" => Token::Inv,
                        "pow" => Token::Pow,
                        "pi" => Token::Identifier("pi".into()),
                        "e" => Token::Identifier("e".into()),
                        "tau" => Token::Identifier("tau".into()),
                        _ => Token::Identifier(ident),
                    })
                }
                _ if ch.is_numeric() => self.read_number(),
                _ => Err(ParseError::UnexpectedToken(ch.to_string())),
            },
        }
    }
}

/// Maximum nesting depth accepted by [`QasmParser`].
///
/// Parenthesised sub-expressions, unary operators, call arguments, index
/// expressions and nested statement bodies (`if`/`for`/`while`/gate bodies)
/// count together. Deeper input is rejected with
/// [`ParseError::InvalidSyntax`] instead of overflowing the stack.
///
/// Sized so that parsing input at the limit needs about half of a 2 MiB
/// thread stack (the `std::thread` default) even in unoptimised builds.
pub const MAX_NESTING_DEPTH: usize = 64;

/// Maximum depth of a single expression tree accepted by [`QasmParser`].
///
/// A chain of left-associative binary operators (`a + b + c + …`) nests one
/// level per operator; capping the depth keeps every later recursive walk of
/// the AST (constant evaluation, validation, `Drop`) within a bounded stack —
/// at the limit, under half of a 2 MiB thread stack even in unoptimised
/// builds.
pub const MAX_EXPRESSION_DEPTH: usize = 256;

/// QASM parser
///
/// The input may be untrusted: nesting is limited by [`MAX_NESTING_DEPTH`]
/// and expression trees by [`MAX_EXPRESSION_DEPTH`].
pub struct QasmParser<'a> {
    lexer: Lexer<'a>,
    current_token: Token,
    /// Symbol table for tracking declarations
    symbols: HashMap<String, SymbolType>,
    /// Current nesting depth (see [`MAX_NESTING_DEPTH`])
    depth: usize,
}

/// Depth of an expression node whose deepest child has depth `child_depth`
/// (leaves have depth 1), rejecting trees deeper than [`MAX_EXPRESSION_DEPTH`].
fn expression_node_depth(child_depth: usize) -> Result<usize, ParseError> {
    let depth = child_depth.saturating_add(1);
    if depth > MAX_EXPRESSION_DEPTH {
        return Err(ParseError::InvalidSyntax(format!(
            "expression nested deeper than {MAX_EXPRESSION_DEPTH} levels"
        )));
    }
    Ok(depth)
}

/// Map a token to the binary operator it denotes at one precedence level.
type BinaryOperatorOf = fn(&Token) -> Option<BinaryOp>;

#[derive(Debug, Clone)]
enum SymbolType {
    QuantumRegister(usize),
    ClassicalRegister(usize),
    Gate(Vec<String>, Vec<String>), // params, qubits
    /// A `const` declaration carrying its evaluated numeric value, so later
    /// references (e.g. `qubit[n] q;`) can resolve the size.
    Constant(f64),
    Variable,
}

/// Evaluate a binary operator over two `f64` constant operands.
///
/// Comparison and logical operators return `1.0`/`0.0`; bitwise and shift
/// operators coerce their operands to `i64`.
fn eval_const_binary(op: BinaryOp, l: f64, r: f64) -> f64 {
    let bool_to_f64 = |b: bool| if b { 1.0 } else { 0.0 };
    match op {
        BinaryOp::Add => l + r,
        BinaryOp::Sub => l - r,
        BinaryOp::Mul => l * r,
        BinaryOp::Div => l / r,
        BinaryOp::Mod => l % r,
        BinaryOp::Pow => l.powf(r),
        BinaryOp::Eq => bool_to_f64((l - r).abs() < f64::EPSILON),
        BinaryOp::Ne => bool_to_f64((l - r).abs() >= f64::EPSILON),
        BinaryOp::Lt => bool_to_f64(l < r),
        BinaryOp::Le => bool_to_f64(l <= r),
        BinaryOp::Gt => bool_to_f64(l > r),
        BinaryOp::Ge => bool_to_f64(l >= r),
        BinaryOp::And => bool_to_f64(l != 0.0 && r != 0.0),
        BinaryOp::Or => bool_to_f64(l != 0.0 || r != 0.0),
        BinaryOp::Xor => bool_to_f64((l != 0.0) ^ (r != 0.0)),
        BinaryOp::BitAnd => ((l as i64) & (r as i64)) as f64,
        BinaryOp::BitOr => ((l as i64) | (r as i64)) as f64,
        BinaryOp::BitXor => ((l as i64) ^ (r as i64)) as f64,
        BinaryOp::Shl => ((l as i64) << (r as i64)) as f64,
        BinaryOp::Shr => ((l as i64) >> (r as i64)) as f64,
    }
}

/// Evaluate a unary operator over an `f64` constant operand.
fn eval_const_unary(op: UnaryOp, v: f64) -> f64 {
    match op {
        UnaryOp::Neg => -v,
        UnaryOp::Not => {
            if v == 0.0 {
                1.0
            } else {
                0.0
            }
        }
        UnaryOp::BitNot => (!(v as i64)) as f64,
        UnaryOp::Sin => v.sin(),
        UnaryOp::Cos => v.cos(),
        UnaryOp::Tan => v.tan(),
        UnaryOp::Asin => v.asin(),
        UnaryOp::Acos => v.acos(),
        UnaryOp::Atan => v.atan(),
        UnaryOp::Exp => v.exp(),
        UnaryOp::Ln => v.ln(),
        UnaryOp::Sqrt => v.sqrt(),
    }
}

/// `true` if `expr` calls a function or indexes a value anywhere in its tree.
///
/// Used to decide whether a `const` declaration that failed to fold to a
/// numeric value at parse time is deferrable to the validator's semantic
/// checks (function arity / existence, non-array indexing) rather than a
/// hard parse error.
fn expr_contains_function_or_index(expr: &Expression) -> bool {
    match expr {
        Expression::Literal(_) | Expression::Variable(_) => false,
        Expression::Binary(_, lhs, rhs) => {
            expr_contains_function_or_index(lhs) || expr_contains_function_or_index(rhs)
        }
        Expression::Unary(_, inner) => expr_contains_function_or_index(inner),
        Expression::Function(_, _) | Expression::Index(_, _) => true,
    }
}

/// Evaluate a math function call in a constant expression.
fn eval_const_function(name: &str, args: &[f64]) -> Result<f64, ParseError> {
    let arity_err = |expected: usize| {
        ParseError::InvalidSyntax(format!(
            "function '{name}' expects {expected} argument(s), got {}",
            args.len()
        ))
    };
    match name {
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "exp" | "ln" | "log2" | "log10"
        | "sqrt" | "abs" | "floor" | "ceil" | "round" => {
            if args.len() != 1 {
                return Err(arity_err(1));
            }
            let v = args[0];
            Ok(match name {
                "sin" => v.sin(),
                "cos" => v.cos(),
                "tan" => v.tan(),
                "asin" => v.asin(),
                "acos" => v.acos(),
                "atan" => v.atan(),
                "exp" => v.exp(),
                "ln" => v.ln(),
                "log2" => v.log2(),
                "log10" => v.log10(),
                "sqrt" => v.sqrt(),
                "abs" => v.abs(),
                "floor" => v.floor(),
                "ceil" => v.ceil(),
                "round" => v.round(),
                _ => unreachable!(),
            })
        }
        "pow" | "atan2" | "min" | "max" => {
            if args.len() != 2 {
                return Err(arity_err(2));
            }
            let (a, b) = (args[0], args[1]);
            Ok(match name {
                "pow" => a.powf(b),
                "atan2" => a.atan2(b),
                "min" => a.min(b),
                "max" => a.max(b),
                _ => unreachable!(),
            })
        }
        _ => Err(ParseError::InvalidSyntax(format!(
            "unknown function '{name}' in constant expression"
        ))),
    }
}

impl<'a> QasmParser<'a> {
    /// Create a new parser for the given input
    pub fn new(input: &'a str) -> Result<Self, ParseError> {
        let mut lexer = Lexer::new(input);
        let current_token = lexer.next_token()?;

        Ok(QasmParser {
            lexer,
            current_token,
            symbols: HashMap::new(),
            depth: 0,
        })
    }

    /// Run `parse` one nesting level deeper, rejecting input nested beyond
    /// [`MAX_NESTING_DEPTH`] before the recursion can exhaust the stack.
    fn nested<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        if self.depth >= MAX_NESTING_DEPTH {
            return Err(ParseError::InvalidSyntax(format!(
                "input nested deeper than {MAX_NESTING_DEPTH} levels"
            )));
        }
        self.depth += 1;
        let result = parse(self);
        self.depth -= 1;
        result
    }

    /// Parse a complete QASM program
    pub fn parse_program(&mut self) -> Result<QasmProgram, ParseError> {
        // Parse version declaration
        self.expect_token(&Token::OpenQasm)?;
        let version = self.parse_version()?;
        self.expect_token(&Token::Semicolon)?;

        // Parse includes
        let mut includes = Vec::new();
        while self.current_token == Token::Include {
            includes.push(self.parse_include()?);
        }

        // Parse declarations and statements
        let mut declarations = Vec::new();
        let mut statements = Vec::new();

        while self.current_token != Token::Eof {
            match &self.current_token {
                Token::Qubit => declarations.push(self.parse_quantum_register()?),
                Token::Bit => declarations.push(self.parse_classical_register()?),
                Token::Gate => declarations.push(self.parse_gate_definition()?),
                Token::Const => declarations.push(self.parse_constant()?),
                _ => statements.push(self.parse_statement()?),
            }
        }

        Ok(QasmProgram {
            version,
            includes,
            declarations,
            statements,
        })
    }

    fn advance(&mut self) -> Result<(), ParseError> {
        self.current_token = self.lexer.next_token()?;
        Ok(())
    }

    fn expect_token(&mut self, expected: &Token) -> Result<(), ParseError> {
        if std::mem::discriminant(&self.current_token) == std::mem::discriminant(expected) {
            self.advance()
        } else {
            Err(ParseError::ExpectedToken {
                expected: format!("{expected:?}"),
                found: format!("{:?}", self.current_token),
            })
        }
    }

    fn parse_version(&mut self) -> Result<String, ParseError> {
        match &self.current_token {
            Token::Float(v) => {
                let version = if *v == 3.0 {
                    "3.0".to_string()
                } else {
                    format!("{v}")
                };
                if !version.starts_with("3.") {
                    return Err(ParseError::VersionMismatch(version));
                }
                self.advance()?;
                Ok(version)
            }
            Token::Integer(v) if *v == 3 => {
                // Check if next token is a dot followed by a number
                self.advance()?;
                if self.current_token == Token::Dot {
                    self.advance()?;
                    if let Token::Integer(minor) = self.current_token.clone() {
                        let minor_val = minor;
                        self.advance()?;
                        Ok(format!("3.{minor_val}"))
                    } else {
                        Ok("3.0".to_string())
                    }
                } else {
                    Ok("3.0".to_string())
                }
            }
            _ => Err(ParseError::ExpectedToken {
                expected: "version number".into(),
                found: format!("{:?}", self.current_token),
            }),
        }
    }

    fn parse_include(&mut self) -> Result<String, ParseError> {
        self.expect_token(&Token::Include)?;

        match &self.current_token {
            Token::String(s) => {
                let include = s.clone();
                self.advance()?;
                self.expect_token(&Token::Semicolon)?;
                Ok(include)
            }
            _ => Err(ParseError::ExpectedToken {
                expected: "string".into(),
                found: format!("{:?}", self.current_token),
            }),
        }
    }

    fn parse_quantum_register(&mut self) -> Result<Declaration, ParseError> {
        self.expect_token(&Token::Qubit)?;

        let (size, name) = if self.current_token == Token::LeftBracket {
            // qubit[size] name format
            self.advance()?; // consume [

            let size = match &self.current_token {
                Token::Integer(n) => {
                    let size = *n as usize;
                    self.advance()?;
                    size
                }
                Token::Identifier(const_name) => {
                    // Register size given as a named `const`; resolve it.
                    let const_name = const_name.clone();
                    self.advance()?;
                    self.resolve_register_size(&const_name)?
                }
                _ => {
                    return Err(ParseError::ExpectedToken {
                        expected: "integer or identifier".into(),
                        found: format!("{:?}", self.current_token),
                    })
                }
            };

            self.expect_token(&Token::RightBracket)?;

            let name = match &self.current_token {
                Token::Identifier(s) => s.clone(),
                _ => {
                    return Err(ParseError::ExpectedToken {
                        expected: "identifier".into(),
                        found: format!("{:?}", self.current_token),
                    })
                }
            };
            self.advance()?;

            (size, name)
        } else {
            // qubit name format (single qubit)
            let name = match &self.current_token {
                Token::Identifier(s) => s.clone(),
                _ => {
                    return Err(ParseError::ExpectedToken {
                        expected: "identifier".into(),
                        found: format!("{:?}", self.current_token),
                    })
                }
            };
            self.advance()?;

            (1, name)
        };

        self.expect_token(&Token::Semicolon)?;

        // Add to symbol table
        self.symbols
            .insert(name.clone(), SymbolType::QuantumRegister(size));

        Ok(Declaration::QuantumRegister(QasmRegister { name, size }))
    }

    fn parse_classical_register(&mut self) -> Result<Declaration, ParseError> {
        self.expect_token(&Token::Bit)?;

        let (size, name) = if self.current_token == Token::LeftBracket {
            // bit[size] name format
            self.advance()?; // consume [

            let size = match &self.current_token {
                Token::Integer(n) => {
                    let size = *n as usize;
                    self.advance()?;
                    size
                }
                Token::Identifier(const_name) => {
                    // Register size given as a named `const`; resolve it.
                    let const_name = const_name.clone();
                    self.advance()?;
                    self.resolve_register_size(&const_name)?
                }
                _ => {
                    return Err(ParseError::ExpectedToken {
                        expected: "integer or identifier".into(),
                        found: format!("{:?}", self.current_token),
                    })
                }
            };

            self.expect_token(&Token::RightBracket)?;

            let name = match &self.current_token {
                Token::Identifier(s) => s.clone(),
                _ => {
                    return Err(ParseError::ExpectedToken {
                        expected: "identifier".into(),
                        found: format!("{:?}", self.current_token),
                    })
                }
            };
            self.advance()?;

            (size, name)
        } else {
            // bit name format (single bit)
            let name = match &self.current_token {
                Token::Identifier(s) => s.clone(),
                _ => {
                    return Err(ParseError::ExpectedToken {
                        expected: "identifier".into(),
                        found: format!("{:?}", self.current_token),
                    })
                }
            };
            self.advance()?;

            (1, name)
        };

        self.expect_token(&Token::Semicolon)?;

        // Add to symbol table
        self.symbols
            .insert(name.clone(), SymbolType::ClassicalRegister(size));

        Ok(Declaration::ClassicalRegister(QasmRegister { name, size }))
    }

    fn parse_gate_definition(&mut self) -> Result<Declaration, ParseError> {
        self.expect_token(&Token::Gate)?;

        let name = match &self.current_token {
            Token::Identifier(s) => s.clone(),
            _ => {
                return Err(ParseError::ExpectedToken {
                    expected: "identifier".into(),
                    found: format!("{:?}", self.current_token),
                })
            }
        };
        self.advance()?;

        // Parse parameters
        let mut params = Vec::new();
        if self.current_token == Token::LeftParen {
            self.advance()?;

            while self.current_token != Token::RightParen {
                match &self.current_token {
                    Token::Identifier(s) => {
                        params.push(s.clone());
                        self.advance()?;
                    }
                    _ => {
                        return Err(ParseError::ExpectedToken {
                            expected: "identifier".into(),
                            found: format!("{:?}", self.current_token),
                        })
                    }
                }

                if self.current_token == Token::Comma {
                    self.advance()?;
                }
            }

            self.expect_token(&Token::RightParen)?;
        }

        // Parse qubit arguments
        let mut qubits = Vec::new();
        while self.current_token != Token::LeftBrace {
            match &self.current_token {
                Token::Identifier(s) => {
                    qubits.push(s.clone());
                    self.advance()?;
                }
                _ => {
                    return Err(ParseError::ExpectedToken {
                        expected: "identifier".into(),
                        found: format!("{:?}", self.current_token),
                    })
                }
            }

            if self.current_token == Token::Comma {
                self.advance()?;
            }
        }

        // Parse body
        self.expect_token(&Token::LeftBrace)?;
        let mut body = Vec::new();

        while self.current_token != Token::RightBrace {
            body.push(self.nested(Self::parse_statement)?);
        }

        self.expect_token(&Token::RightBrace)?;

        // Add to symbol table
        self.symbols.insert(
            name.clone(),
            SymbolType::Gate(params.clone(), qubits.clone()),
        );

        Ok(Declaration::GateDefinition(GateDefinition {
            name,
            params,
            qubits,
            body,
        }))
    }

    fn parse_constant(&mut self) -> Result<Declaration, ParseError> {
        self.expect_token(&Token::Const)?;

        let name = match &self.current_token {
            Token::Identifier(s) => s.clone(),
            _ => {
                return Err(ParseError::ExpectedToken {
                    expected: "identifier".into(),
                    found: format!("{:?}", self.current_token),
                })
            }
        };
        self.advance()?;

        self.expect_token(&Token::Assign)?;

        let expr = self.parse_expression()?;

        self.expect_token(&Token::Semicolon)?;

        // Evaluate the constant now so later references (e.g. register sizes)
        // can resolve it. Constants must be expressible from previously-defined
        // constants and literals only.
        //
        // Division of labor with the validator: the parser's job is to accept
        // every *syntactically* valid program and build an AST; deeper
        // semantic checks that require a full symbol/type table -- function
        // arity, unknown function names, indexing a non-array value -- belong
        // to `QasmValidator` (see `validate_expression` /
        // `builtin_function_return_type` in validator.rs), which already
        // implements them faithfully. So when evaluation fails specifically
        // because the expression calls a function or indexes something, we
        // don't hard-fail the parse: we record the constant as non-numeric
        // (deferring the semantic error to `validate_qasm3`) instead of
        // duplicating (and risking disagreeing with) the validator's checks.
        // A constant that is malformed in a way the validator does *not*
        // re-check (e.g. referencing a genuinely undefined identifier) is
        // still a hard parse error.
        match self.eval_const_expr(&expr) {
            Ok(value) => {
                self.symbols
                    .insert(name.clone(), SymbolType::Constant(value));
            }
            Err(err) => {
                if expr_contains_function_or_index(&expr) {
                    self.symbols.insert(name.clone(), SymbolType::Variable);
                } else {
                    return Err(err);
                }
            }
        }

        Ok(Declaration::Constant(name, expr))
    }

    /// Resolve a named constant to a register size (a non-negative integer).
    ///
    /// Returns [`ParseError::UndefinedIdentifier`] if `name` was never declared
    /// (or is not a `const`), and [`ParseError::TypeMismatch`] if its value is
    /// not a finite non-negative integer.
    fn resolve_register_size(&self, name: &str) -> Result<usize, ParseError> {
        match self.symbols.get(name) {
            Some(SymbolType::Constant(value)) => {
                let value = *value;
                if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
                    return Err(ParseError::TypeMismatch(format!(
                        "constant '{name}' = {value} is not a valid register size (expected a non-negative integer)"
                    )));
                }
                Ok(value as usize)
            }
            Some(_) => Err(ParseError::TypeMismatch(format!(
                "'{name}' is not a constant and cannot be used as a register size"
            ))),
            None => Err(ParseError::UndefinedIdentifier(name.to_string())),
        }
    }

    /// Evaluate a constant expression to an `f64`.
    ///
    /// Supports numeric literals (including `pi`/`tau`/`euler`), references to
    /// previously-declared `const`s, and the standard binary/unary operators and
    /// math functions. Non-constant constructs (array indexing, unknown
    /// identifiers/functions, string literals) yield a [`ParseError`].
    fn eval_const_expr(&self, expr: &Expression) -> Result<f64, ParseError> {
        match expr {
            Expression::Literal(lit) => match lit {
                Literal::Integer(n) => Ok(*n as f64),
                Literal::Float(x) => Ok(*x),
                Literal::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
                Literal::Pi => Ok(std::f64::consts::PI),
                Literal::Tau => Ok(std::f64::consts::TAU),
                Literal::Euler => Ok(std::f64::consts::E),
                Literal::String(s) => Err(ParseError::TypeMismatch(format!(
                    "string literal \"{s}\" is not a numeric constant"
                ))),
            },
            Expression::Variable(name) => match self.symbols.get(name) {
                Some(SymbolType::Constant(value)) => Ok(*value),
                Some(_) => Err(ParseError::TypeMismatch(format!(
                    "'{name}' is not a constant and cannot appear in a constant expression"
                ))),
                None => Err(ParseError::UndefinedIdentifier(name.clone())),
            },
            Expression::Binary(op, lhs, rhs) => {
                let l = self.eval_const_expr(lhs)?;
                let r = self.eval_const_expr(rhs)?;
                Ok(eval_const_binary(*op, l, r))
            }
            Expression::Unary(op, inner) => {
                let v = self.eval_const_expr(inner)?;
                Ok(eval_const_unary(*op, v))
            }
            Expression::Function(name, args) => {
                let values: Result<Vec<f64>, ParseError> =
                    args.iter().map(|a| self.eval_const_expr(a)).collect();
                eval_const_function(name, &values?)
            }
            Expression::Index(name, _) => Err(ParseError::TypeMismatch(format!(
                "array index into '{name}' is not a constant expression"
            ))),
        }
    }

    fn parse_statement(&mut self) -> Result<QasmStatement, ParseError> {
        match &self.current_token {
            Token::Measure => self.parse_measure(),
            Token::Reset => self.parse_reset(),
            Token::Barrier => self.parse_barrier(),
            Token::If => self.parse_if(),
            Token::For => self.parse_for(),
            Token::While => self.parse_while(),
            Token::Delay => self.parse_delay(),
            Token::Identifier(_) => {
                // Could be gate application, assignment, or function call
                self.parse_identifier_statement()
            }
            Token::Ctrl | Token::Inv | Token::Pow => self.parse_modified_gate(),
            _ => Err(ParseError::UnexpectedToken(format!(
                "{:?}",
                self.current_token
            ))),
        }
    }

    // Simplified implementations for brevity - full parser would implement all methods

    fn parse_measure(&mut self) -> Result<QasmStatement, ParseError> {
        self.expect_token(&Token::Measure)?;

        let mut qubits = Vec::new();
        let mut targets = Vec::new();

        // Parse first qubit -> classical pair
        qubits.push(self.parse_qubit_ref()?);
        self.expect_token(&Token::Arrow)?;
        targets.push(self.parse_classical_ref()?);

        // Parse additional pairs
        while self.current_token == Token::Comma {
            self.advance()?;
            qubits.push(self.parse_qubit_ref()?);
            self.expect_token(&Token::Arrow)?;
            targets.push(self.parse_classical_ref()?);
        }

        self.expect_token(&Token::Semicolon)?;

        Ok(QasmStatement::Measure(Measurement { qubits, targets }))
    }

    fn parse_reset(&mut self) -> Result<QasmStatement, ParseError> {
        self.expect_token(&Token::Reset)?;

        let mut qubits = Vec::new();
        qubits.push(self.parse_qubit_ref()?);

        while self.current_token == Token::Comma {
            self.advance()?;
            qubits.push(self.parse_qubit_ref()?);
        }

        self.expect_token(&Token::Semicolon)?;

        Ok(QasmStatement::Reset(qubits))
    }

    fn parse_barrier(&mut self) -> Result<QasmStatement, ParseError> {
        self.expect_token(&Token::Barrier)?;

        let mut qubits = Vec::new();

        if self.current_token != Token::Semicolon {
            qubits.push(self.parse_qubit_ref()?);

            while self.current_token == Token::Comma {
                self.advance()?;
                qubits.push(self.parse_qubit_ref()?);
            }
        }

        self.expect_token(&Token::Semicolon)?;

        Ok(QasmStatement::Barrier(qubits))
    }

    fn parse_if(&mut self) -> Result<QasmStatement, ParseError> {
        self.expect_token(&Token::If)?;
        self.expect_token(&Token::LeftParen)?;

        let condition = self.parse_condition()?;

        self.expect_token(&Token::RightParen)?;

        let statement = Box::new(self.nested(Self::parse_statement)?);

        Ok(QasmStatement::If(condition, statement))
    }

    fn parse_for(&mut self) -> Result<QasmStatement, ParseError> {
        self.expect_token(&Token::For)?;

        let variable = match &self.current_token {
            Token::Identifier(s) => s.clone(),
            _ => {
                return Err(ParseError::ExpectedToken {
                    expected: "identifier".into(),
                    found: format!("{:?}", self.current_token),
                })
            }
        };
        self.advance()?;

        self.expect_token(&Token::In)?;
        self.expect_token(&Token::LeftBracket)?;

        let start = self.parse_expression()?;
        self.expect_token(&Token::Colon)?;
        let end = self.parse_expression()?;

        let step = if self.current_token == Token::Colon {
            self.advance()?;
            Some(self.parse_expression()?)
        } else {
            None
        };

        self.expect_token(&Token::RightBracket)?;
        self.expect_token(&Token::LeftBrace)?;

        let mut body = Vec::new();
        while self.current_token != Token::RightBrace {
            body.push(self.nested(Self::parse_statement)?);
        }

        self.expect_token(&Token::RightBrace)?;

        Ok(QasmStatement::For(ForLoop {
            variable,
            start,
            end,
            step,
            body,
        }))
    }

    fn parse_while(&mut self) -> Result<QasmStatement, ParseError> {
        self.expect_token(&Token::While)?;
        self.expect_token(&Token::LeftParen)?;

        let condition = self.parse_condition()?;

        self.expect_token(&Token::RightParen)?;
        self.expect_token(&Token::LeftBrace)?;

        let mut body = Vec::new();
        while self.current_token != Token::RightBrace {
            body.push(self.nested(Self::parse_statement)?);
        }

        self.expect_token(&Token::RightBrace)?;

        Ok(QasmStatement::While(condition, body))
    }

    fn parse_delay(&mut self) -> Result<QasmStatement, ParseError> {
        self.expect_token(&Token::Delay)?;
        self.expect_token(&Token::LeftBracket)?;

        let duration = self.parse_expression()?;

        self.expect_token(&Token::RightBracket)?;

        let mut qubits = Vec::new();

        if self.current_token != Token::Semicolon {
            qubits.push(self.parse_qubit_ref()?);

            while self.current_token == Token::Comma {
                self.advance()?;
                qubits.push(self.parse_qubit_ref()?);
            }
        }

        self.expect_token(&Token::Semicolon)?;

        Ok(QasmStatement::Delay(duration, qubits))
    }

    fn parse_identifier_statement(&mut self) -> Result<QasmStatement, ParseError> {
        let name = match &self.current_token {
            Token::Identifier(s) => s.clone(),
            _ => return Err(ParseError::InvalidSyntax("Expected identifier".into())),
        };
        self.advance()?;

        match &self.current_token {
            Token::LeftParen => {
                // Function call or gate with parameters
                self.parse_gate_or_call(name)
            }
            Token::LeftBracket | Token::Identifier(_) => {
                // Gate application
                let mut gate = QasmGate {
                    name,
                    params: Vec::new(),
                    qubits: Vec::new(),
                    control: None,
                    inverse: false,
                    power: None,
                };

                // Parse qubits
                gate.qubits.push(self.parse_qubit_ref()?);

                while self.current_token == Token::Comma {
                    self.advance()?;
                    gate.qubits.push(self.parse_qubit_ref()?);
                }

                self.expect_token(&Token::Semicolon)?;

                Ok(QasmStatement::Gate(gate))
            }
            _ => Err(ParseError::InvalidSyntax("Invalid statement".into())),
        }
    }

    fn parse_modified_gate(&mut self) -> Result<QasmStatement, ParseError> {
        let mut control = None;
        let mut inverse = false;
        let mut power = None;

        // Parse modifiers
        loop {
            match &self.current_token {
                Token::Ctrl => {
                    self.advance()?;
                    if self.current_token == Token::LeftParen {
                        self.advance()?;
                        control = Some(match &self.current_token {
                            Token::Integer(n) => *n as usize,
                            _ => {
                                return Err(ParseError::ExpectedToken {
                                    expected: "integer".into(),
                                    found: format!("{:?}", self.current_token),
                                })
                            }
                        });
                        self.advance()?;
                        self.expect_token(&Token::RightParen)?;
                    } else {
                        control = Some(1);
                    }
                }
                Token::Inv => {
                    inverse = true;
                    self.advance()?;
                }
                Token::Pow => {
                    self.advance()?;
                    self.expect_token(&Token::LeftParen)?;
                    power = Some(self.parse_expression()?);
                    self.expect_token(&Token::RightParen)?;
                }
                _ => break,
            }
        }

        // Parse gate name
        let name = match &self.current_token {
            Token::Identifier(s) => s.clone(),
            _ => {
                return Err(ParseError::ExpectedToken {
                    expected: "gate name".into(),
                    found: format!("{:?}", self.current_token),
                })
            }
        };
        self.advance()?;

        // Parse parameters if present
        let mut params = Vec::new();
        if self.current_token == Token::LeftParen {
            self.advance()?;

            while self.current_token != Token::RightParen {
                params.push(self.parse_expression()?);

                if self.current_token == Token::Comma {
                    self.advance()?;
                }
            }

            self.expect_token(&Token::RightParen)?;
        }

        // Parse qubits
        let mut qubits = Vec::new();
        qubits.push(self.parse_qubit_ref()?);

        while self.current_token == Token::Comma {
            self.advance()?;
            qubits.push(self.parse_qubit_ref()?);
        }

        self.expect_token(&Token::Semicolon)?;

        Ok(QasmStatement::Gate(QasmGate {
            name,
            params,
            qubits,
            control,
            inverse,
            power,
        }))
    }

    fn parse_gate_or_call(&mut self, name: String) -> Result<QasmStatement, ParseError> {
        self.expect_token(&Token::LeftParen)?;

        let mut args = Vec::new();

        while self.current_token != Token::RightParen {
            args.push(self.parse_expression()?);

            if self.current_token == Token::Comma {
                self.advance()?;
            }
        }

        self.expect_token(&Token::RightParen)?;

        // Check if this is followed by qubits (gate) or semicolon (function call)
        match &self.current_token {
            Token::Identifier(_) | Token::LeftBracket => {
                // Gate with parameters
                let mut qubits = Vec::new();
                qubits.push(self.parse_qubit_ref()?);

                while self.current_token == Token::Comma {
                    self.advance()?;
                    qubits.push(self.parse_qubit_ref()?);
                }

                self.expect_token(&Token::Semicolon)?;

                Ok(QasmStatement::Gate(QasmGate {
                    name,
                    params: args,
                    qubits,
                    control: None,
                    inverse: false,
                    power: None,
                }))
            }
            Token::Semicolon => {
                // Function call
                self.advance()?;
                Ok(QasmStatement::Call(name, args))
            }
            _ => Err(ParseError::InvalidSyntax(
                "Expected qubits or semicolon".into(),
            )),
        }
    }

    fn parse_qubit_ref(&mut self) -> Result<QubitRef, ParseError> {
        let register = match &self.current_token {
            Token::Identifier(s) => s.clone(),
            _ => {
                return Err(ParseError::ExpectedToken {
                    expected: "register name".into(),
                    found: format!("{:?}", self.current_token),
                })
            }
        };
        self.advance()?;

        if self.current_token == Token::LeftBracket {
            self.advance()?;

            let start = match &self.current_token {
                Token::Integer(n) => *n as usize,
                _ => {
                    return Err(ParseError::ExpectedToken {
                        expected: "integer".into(),
                        found: format!("{:?}", self.current_token),
                    })
                }
            };
            self.advance()?;

            if self.current_token == Token::Colon {
                // Slice
                self.advance()?;
                let end = match &self.current_token {
                    Token::Integer(n) => *n as usize,
                    _ => {
                        return Err(ParseError::ExpectedToken {
                            expected: "integer".into(),
                            found: format!("{:?}", self.current_token),
                        })
                    }
                };
                self.advance()?;
                self.expect_token(&Token::RightBracket)?;

                Ok(QubitRef::Slice {
                    register,
                    start,
                    end,
                })
            } else {
                // Single index
                self.expect_token(&Token::RightBracket)?;
                Ok(QubitRef::Single {
                    register,
                    index: start,
                })
            }
        } else {
            // Entire register
            Ok(QubitRef::Register(register))
        }
    }

    fn parse_classical_ref(&mut self) -> Result<ClassicalRef, ParseError> {
        let register = match &self.current_token {
            Token::Identifier(s) => s.clone(),
            _ => {
                return Err(ParseError::ExpectedToken {
                    expected: "register name".into(),
                    found: format!("{:?}", self.current_token),
                })
            }
        };
        self.advance()?;

        if self.current_token == Token::LeftBracket {
            self.advance()?;

            let start = match &self.current_token {
                Token::Integer(n) => *n as usize,
                _ => {
                    return Err(ParseError::ExpectedToken {
                        expected: "integer".into(),
                        found: format!("{:?}", self.current_token),
                    })
                }
            };
            self.advance()?;

            if self.current_token == Token::Colon {
                // Slice
                self.advance()?;
                let end = match &self.current_token {
                    Token::Integer(n) => *n as usize,
                    _ => {
                        return Err(ParseError::ExpectedToken {
                            expected: "integer".into(),
                            found: format!("{:?}", self.current_token),
                        })
                    }
                };
                self.advance()?;
                self.expect_token(&Token::RightBracket)?;

                Ok(ClassicalRef::Slice {
                    register,
                    start,
                    end,
                })
            } else {
                // Single index
                self.expect_token(&Token::RightBracket)?;
                Ok(ClassicalRef::Single {
                    register,
                    index: start,
                })
            }
        } else {
            // Entire register
            Ok(ClassicalRef::Register(register))
        }
    }

    fn parse_expression(&mut self) -> Result<Expression, ParseError> {
        self.parse_expression_with_depth().map(|(expr, _)| expr)
    }

    /// Parse an expression together with the depth of its tree.
    fn parse_expression_with_depth(&mut self) -> Result<(Expression, usize), ParseError> {
        self.parse_or_expression()
    }

    /// Parse one left-associative precedence level: `operand (op operand)*`.
    ///
    /// The chain is built iteratively, so it cannot overflow the stack here,
    /// but it nests one tree level per operator: the depth is tracked and
    /// capped at [`MAX_EXPRESSION_DEPTH`].
    fn parse_binary_level(
        &mut self,
        operand: fn(&mut Self) -> Result<(Expression, usize), ParseError>,
        operator_of: BinaryOperatorOf,
    ) -> Result<(Expression, usize), ParseError> {
        let (mut left, mut depth) = operand(self)?;

        while let Some(op) = operator_of(&self.current_token) {
            self.advance()?;
            let (right, right_depth) = operand(self)?;
            depth = expression_node_depth(depth.max(right_depth))?;
            left = Expression::Binary(op, Box::new(left), Box::new(right));
        }

        Ok((left, depth))
    }

    fn parse_or_expression(&mut self) -> Result<(Expression, usize), ParseError> {
        self.parse_binary_level(Self::parse_and_expression, |token| match token {
            Token::Or => Some(BinaryOp::Or),
            _ => None,
        })
    }

    fn parse_and_expression(&mut self) -> Result<(Expression, usize), ParseError> {
        self.parse_binary_level(Self::parse_equality_expression, |token| match token {
            Token::And => Some(BinaryOp::And),
            _ => None,
        })
    }

    fn parse_equality_expression(&mut self) -> Result<(Expression, usize), ParseError> {
        self.parse_binary_level(Self::parse_relational_expression, |token| match token {
            Token::Eq => Some(BinaryOp::Eq),
            Token::Ne => Some(BinaryOp::Ne),
            _ => None,
        })
    }

    fn parse_relational_expression(&mut self) -> Result<(Expression, usize), ParseError> {
        self.parse_binary_level(Self::parse_additive_expression, |token| match token {
            Token::Lt => Some(BinaryOp::Lt),
            Token::Le => Some(BinaryOp::Le),
            Token::Gt => Some(BinaryOp::Gt),
            Token::Ge => Some(BinaryOp::Ge),
            _ => None,
        })
    }

    fn parse_additive_expression(&mut self) -> Result<(Expression, usize), ParseError> {
        self.parse_binary_level(Self::parse_multiplicative_expression, |token| match token {
            Token::Plus => Some(BinaryOp::Add),
            Token::Minus => Some(BinaryOp::Sub),
            _ => None,
        })
    }

    fn parse_multiplicative_expression(&mut self) -> Result<(Expression, usize), ParseError> {
        self.parse_binary_level(Self::parse_unary_expression, |token| match token {
            Token::Star => Some(BinaryOp::Mul),
            Token::Slash => Some(BinaryOp::Div),
            Token::Percent => Some(BinaryOp::Mod),
            _ => None,
        })
    }

    fn parse_unary_expression(&mut self) -> Result<(Expression, usize), ParseError> {
        let op = match &self.current_token {
            Token::Minus => UnaryOp::Neg,
            Token::Not => UnaryOp::Not,
            Token::BitNot => UnaryOp::BitNot,
            _ => return self.parse_postfix_expression(),
        };
        self.advance()?;

        let (operand, operand_depth) = self.nested(Self::parse_unary_expression)?;
        let depth = expression_node_depth(operand_depth)?;
        Ok((Expression::Unary(op, Box::new(operand)), depth))
    }

    fn parse_postfix_expression(&mut self) -> Result<(Expression, usize), ParseError> {
        let (mut expr, mut depth) = self.parse_primary_expression()?;

        loop {
            match &self.current_token {
                Token::LeftBracket => {
                    self.advance()?;
                    let (index, index_depth) = self.nested(Self::parse_expression_with_depth)?;
                    self.expect_token(&Token::RightBracket)?;

                    match expr {
                        Expression::Variable(name) => {
                            expr = Expression::Index(name, Box::new(index));
                            depth = expression_node_depth(index_depth)?;
                        }
                        _ => {
                            return Err(ParseError::InvalidSyntax(
                                "Cannot index non-variable".into(),
                            ))
                        }
                    }
                }
                Token::LeftParen => {
                    // Function call
                    self.advance()?;
                    let mut args = Vec::new();
                    let mut args_depth = 0;

                    while self.current_token != Token::RightParen {
                        let (arg, arg_depth) = self.nested(Self::parse_expression_with_depth)?;
                        args_depth = args_depth.max(arg_depth);
                        args.push(arg);
                        if self.current_token == Token::Comma {
                            self.advance()?;
                        }
                    }

                    self.expect_token(&Token::RightParen)?;

                    match expr {
                        Expression::Variable(name) => {
                            expr = Expression::Function(name, args);
                            depth = expression_node_depth(args_depth)?;
                        }
                        _ => {
                            return Err(ParseError::InvalidSyntax(
                                "Cannot call non-function".into(),
                            ))
                        }
                    }
                }
                _ => break,
            }
        }

        Ok((expr, depth))
    }

    fn parse_primary_expression(&mut self) -> Result<(Expression, usize), ParseError> {
        let leaf = match &self.current_token {
            Token::Integer(n) => Expression::Literal(Literal::Integer(*n)),
            Token::Float(f) => Expression::Literal(Literal::Float(*f)),
            Token::String(s) => Expression::Literal(Literal::String(s.clone())),
            // Check for special constants
            Token::Identifier(s) => match s.as_str() {
                "pi" => Expression::Literal(Literal::Pi),
                "e" => Expression::Literal(Literal::Euler),
                "tau" => Expression::Literal(Literal::Tau),
                _ => Expression::Variable(s.clone()),
            },
            Token::LeftParen => {
                self.advance()?;
                let inner = self.nested(Self::parse_expression_with_depth)?;
                self.expect_token(&Token::RightParen)?;
                return Ok(inner);
            }
            _ => {
                return Err(ParseError::UnexpectedToken(format!(
                    "{:?}",
                    self.current_token
                )))
            }
        };
        self.advance()?;
        Ok((leaf, 1))
    }

    fn parse_condition(&mut self) -> Result<Condition, ParseError> {
        // The operands are parsed below the equality/relational precedence
        // levels: a full expression would consume the comparison operator
        // itself and leave none for the condition.
        let (left, _) = self.parse_additive_expression()?;

        let op = match &self.current_token {
            Token::Eq => ComparisonOp::Eq,
            Token::Ne => ComparisonOp::Ne,
            Token::Lt => ComparisonOp::Lt,
            Token::Le => ComparisonOp::Le,
            Token::Gt => ComparisonOp::Gt,
            Token::Ge => ComparisonOp::Ge,
            _ => {
                return Err(ParseError::ExpectedToken {
                    expected: "comparison operator".into(),
                    found: format!("{:?}", self.current_token),
                })
            }
        };
        self.advance()?;

        let (right, _) = self.parse_additive_expression()?;

        Ok(Condition { left, op, right })
    }
}

/// Parse a QASM 3.0 string into an AST
pub fn parse_qasm3(input: &str) -> Result<QasmProgram, ParseError> {
    let mut parser = QasmParser::new(input)?;
    parser.parse_program()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_circuit() {
        let input = r#"
OPENQASM 3.0;
include "stdgates.inc";

qubit[2] q;
bit[2] c;

h q[0];
cx q[0], q[1];
measure q -> c;
"#;

        let result = parse_qasm3(input);
        assert!(result.is_ok());

        let program = result.expect("parse_qasm3 should succeed for valid input");
        assert_eq!(program.version, "3.0");
        assert_eq!(program.includes, vec!["stdgates.inc"]);
        assert_eq!(program.declarations.len(), 2);
        assert_eq!(program.statements.len(), 3);
    }

    #[test]
    fn test_parse_gate_definition() {
        let input = r"
OPENQASM 3.0;

gate mygate(theta) q {
    rx(theta) q;
    ry(theta/2) q;
}

qubit q;
mygate(pi/4) q;
";

        let result = parse_qasm3(input);
        assert!(result.is_ok());
    }

    #[test]
    fn test_const_register_size() {
        use super::super::ast::Declaration;

        let input = r#"
OPENQASM 3.0;
const n = 5;
qubit[n] q;
bit[n] c;
"#;
        let program = parse_qasm3(input).expect("parse_qasm3 should succeed");

        let mut q_size = None;
        let mut c_size = None;
        for decl in &program.declarations {
            match decl {
                Declaration::QuantumRegister(reg) => q_size = Some(reg.size),
                Declaration::ClassicalRegister(reg) => c_size = Some(reg.size),
                _ => {}
            }
        }
        // The named constant `n` must resolve to 5 — not the old hardcoded 4.
        assert_eq!(q_size, Some(5));
        assert_eq!(c_size, Some(5));
    }

    #[test]
    fn test_const_register_size_arithmetic() {
        use super::super::ast::Declaration;

        let input = r#"
OPENQASM 3.0;
const n = 2 + 3;
qubit[n] q;
"#;
        let program = parse_qasm3(input).expect("parse_qasm3 should succeed");
        let size = program.declarations.iter().find_map(|d| match d {
            Declaration::QuantumRegister(reg) => Some(reg.size),
            _ => None,
        });
        assert_eq!(size, Some(5));
    }

    #[test]
    fn test_undefined_const_register_size_errors() {
        let input = r#"
OPENQASM 3.0;
qubit[undefined_n] q;
"#;
        // An unresolved constant must be a hard error, not a silent default.
        assert!(parse_qasm3(input).is_err());
    }
}

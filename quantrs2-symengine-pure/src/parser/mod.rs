//! Expression parser for mathematical expressions.
//!
//! This module provides a parser for converting string representations
//! of mathematical expressions into `Expression` objects.
//!
//! ## Supported Syntax
//!
//! - Numbers: `42`, `3.14`, `-2.5`, `1e-10`
//! - Variables: `x`, `theta`, `alpha_1`
//! - Constants: `pi`, `e`, `I` (imaginary unit)
//! - Operators: `+`, `-`, `*`, `/`, `^` (power)
//! - Functions: `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs`
//! - Parentheses: `(`, `)`
//!
//! ## Examples
//!
//! ```ignore
//! use quantrs2_symengine_pure::parser::parse;
//!
//! let expr = parse("sin(x) + cos(y)").unwrap();
//! let expr2 = parse("x^2 + 2*x + 1").unwrap();
//! ```

use crate::error::{SymEngineError, SymEngineResult};
use crate::expr::Expression;
use crate::ops::trig;

/// Token types for the lexer
#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Identifier(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    Eof,
}

/// Lexer for tokenizing mathematical expressions
struct Lexer {
    input: Vec<char>,
    pos: usize,
}

impl Lexer {
    fn new(input: &str) -> Self {
        Self {
            input: input.chars().collect(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<char> {
        self.input.get(self.pos).copied()
    }

    fn advance(&mut self) -> Option<char> {
        let c = self.peek();
        self.pos += 1;
        c
    }

    fn skip_whitespace(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.advance();
            } else {
                break;
            }
        }
    }

    fn read_number(&mut self) -> Token {
        let mut s = String::new();
        let mut has_dot = false;
        let mut has_exp = false;

        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                s.push(c);
                self.advance();
            } else if c == '.' && !has_dot && !has_exp {
                has_dot = true;
                s.push(c);
                self.advance();
            } else if (c == 'e' || c == 'E') && !has_exp {
                has_exp = true;
                s.push(c);
                self.advance();
                // Handle optional sign after exponent
                if let Some(next) = self.peek() {
                    if next == '+' || next == '-' {
                        s.push(next);
                        self.advance();
                    }
                }
            } else {
                break;
            }
        }

        let value = s.parse::<f64>().unwrap_or(0.0);
        Token::Number(value)
    }

    fn read_identifier(&mut self) -> Token {
        let mut s = String::new();

        while let Some(c) = self.peek() {
            if c.is_alphanumeric() || c == '_' {
                s.push(c);
                self.advance();
            } else {
                break;
            }
        }

        Token::Identifier(s)
    }

    fn next_token(&mut self) -> SymEngineResult<Token> {
        self.skip_whitespace();

        match self.peek() {
            None => Ok(Token::Eof),
            Some(c) => {
                if c.is_ascii_digit()
                    || (c == '.'
                        && self
                            .input
                            .get(self.pos + 1)
                            .is_some_and(|n| n.is_ascii_digit()))
                {
                    Ok(self.read_number())
                } else if c.is_alphabetic() || c == '_' {
                    Ok(self.read_identifier())
                } else {
                    self.advance();
                    match c {
                        '+' => Ok(Token::Plus),
                        '-' => Ok(Token::Minus),
                        '*' => Ok(Token::Star),
                        '/' => Ok(Token::Slash),
                        '^' => Ok(Token::Caret),
                        '(' => Ok(Token::LParen),
                        ')' => Ok(Token::RParen),
                        ',' => Ok(Token::Comma),
                        _ => Err(SymEngineError::parse(format!("unexpected character: {c}"))),
                    }
                }
            }
        }
    }
}

/// Maximum nesting depth accepted by [`parse`].
///
/// Parentheses, unary signs, `^` exponents and function-call arguments count
/// together. Deeper input is rejected instead of overflowing the stack.
pub const MAX_NESTING_DEPTH: usize = 64;

/// Maximum depth of an expression tree accepted by [`parse`].
///
/// Capping the depth keeps recursive walks of the result (printing,
/// evaluation, simplification) within a bounded stack. Long sums do not reach
/// it: a chain of `+`/`-` operands, or of `*` operands only, whose left-deep
/// tree would be deeper is built as a balanced tree instead, with the same
/// operands in the same order and a depth that grows with the logarithm of
/// its length. Chains that fit keep their left-deep shape.
pub const MAX_EXPRESSION_DEPTH: usize = 256;

/// Operator joining two operands of an operator chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChainOp {
    Add,
    Mul,
    Div,
}

impl ChainOp {
    fn apply(self, left: Expression, right: Expression) -> Expression {
        match self {
            Self::Add => left + right,
            Self::Mul => left * right,
            Self::Div => left / right,
        }
    }
}

/// Build the tree of the chain `x0 op1 x1 op2 x2 …` from `first` and the
/// `(op, operand)` pairs that follow it, each operand with its tree depth.
///
/// The chain is built left-deep, as left-associative operators parse, unless
/// that tree would be deeper than [`MAX_EXPRESSION_DEPTH`]. Then it is built
/// as a balanced tree when all its operators are `associative`, combining
/// neighbours pairwise so the operands keep their order, and rejected
/// otherwise.
fn build_chain(
    first: (Expression, usize),
    rest: Vec<(ChainOp, (Expression, usize))>,
    associative: ChainOp,
) -> SymEngineResult<(Expression, usize)> {
    let left_deep_depth = rest.iter().fold(first.1, |depth, (_, (_, operand_depth))| {
        depth.max(*operand_depth).saturating_add(1)
    });
    let balanced =
        left_deep_depth > MAX_EXPRESSION_DEPTH && rest.iter().all(|&(op, _)| op == associative);
    if !balanced {
        let (mut expr, mut depth) = first;
        for (op, (operand, operand_depth)) in rest {
            depth = node_depth(depth.max(operand_depth))?;
            expr = op.apply(expr, operand);
        }
        return Ok((expr, depth));
    }

    let mut level: Vec<(Expression, usize)> = std::iter::once(first)
        .chain(rest.into_iter().map(|(_, operand)| operand))
        .collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut pending = level.into_iter();
        while let Some((left, left_depth)) = pending.next() {
            match pending.next() {
                Some((right, right_depth)) => next.push((
                    associative.apply(left, right),
                    node_depth(left_depth.max(right_depth))?,
                )),
                None => next.push((left, left_depth)),
            }
        }
        level = next;
    }
    level
        .pop()
        .ok_or_else(|| SymEngineError::parse("empty operator chain"))
}

/// Depth of an expression node whose deepest child has depth `child_depth`
/// (leaves have depth 1), rejecting trees deeper than [`MAX_EXPRESSION_DEPTH`].
fn node_depth(child_depth: usize) -> SymEngineResult<usize> {
    let depth = child_depth.saturating_add(1);
    if depth > MAX_EXPRESSION_DEPTH {
        return Err(SymEngineError::parse(format!(
            "expression nested deeper than {MAX_EXPRESSION_DEPTH} levels"
        )));
    }
    Ok(depth)
}

/// Parser for mathematical expressions
///
/// Every parse function returns the parsed expression with the depth of its
/// tree.
struct Parser {
    lexer: Lexer,
    current: Token,
    /// Current nesting depth (see [`MAX_NESTING_DEPTH`])
    depth: usize,
}

impl Parser {
    fn new(input: &str) -> SymEngineResult<Self> {
        let mut lexer = Lexer::new(input);
        let current = lexer.next_token()?;
        Ok(Self {
            lexer,
            current,
            depth: 0,
        })
    }

    /// Run `parse` one nesting level deeper, failing once the input nests
    /// deeper than [`MAX_NESTING_DEPTH`].
    fn nested<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> SymEngineResult<T>,
    ) -> SymEngineResult<T> {
        if self.depth >= MAX_NESTING_DEPTH {
            return Err(SymEngineError::parse(format!(
                "input nested deeper than {MAX_NESTING_DEPTH} levels"
            )));
        }
        self.depth += 1;
        let result = parse(self);
        self.depth -= 1;
        result
    }

    fn advance(&mut self) -> SymEngineResult<()> {
        self.current = self.lexer.next_token()?;
        Ok(())
    }

    fn expect(&mut self, expected: Token) -> SymEngineResult<()> {
        if std::mem::discriminant(&self.current) == std::mem::discriminant(&expected) {
            self.advance()
        } else {
            Err(SymEngineError::parse(format!(
                "expected {:?}, got {:?}",
                expected, self.current
            )))
        }
    }

    /// Parse a complete expression
    fn parse_expression(&mut self) -> SymEngineResult<(Expression, usize)> {
        self.parse_additive()
    }

    /// Parse additive expressions: a + b, a - b
    fn parse_additive(&mut self) -> SymEngineResult<(Expression, usize)> {
        let first = self.parse_multiplicative()?;
        let mut rest = Vec::new();

        loop {
            match &self.current {
                Token::Plus => {
                    self.advance()?;
                    rest.push((ChainOp::Add, self.parse_multiplicative()?));
                }
                Token::Minus => {
                    self.advance()?;
                    let (right, right_depth) = self.parse_multiplicative()?;
                    // `a - b` is built as `a + (-b)`.
                    rest.push((ChainOp::Add, (right.neg(), node_depth(right_depth)?)));
                }
                _ => break,
            }
        }

        build_chain(first, rest, ChainOp::Add)
    }

    /// Parse multiplicative expressions: a * b, a / b
    fn parse_multiplicative(&mut self) -> SymEngineResult<(Expression, usize)> {
        let first = self.parse_power()?;
        let mut rest = Vec::new();

        loop {
            let op = match &self.current {
                Token::Star => ChainOp::Mul,
                Token::Slash => ChainOp::Div,
                _ => break,
            };
            self.advance()?;
            rest.push((op, self.parse_power()?));
        }

        // Only a product without `/` is regrouped: `/` does not commute with
        // `*` for non-commuting symbols.
        build_chain(first, rest, ChainOp::Mul)
    }

    /// Parse power expressions: a ^ b (right associative)
    fn parse_power(&mut self) -> SymEngineResult<(Expression, usize)> {
        let (base, base_depth) = self.parse_unary()?;

        if matches!(self.current, Token::Caret) {
            self.advance()?;
            let (exp, exp_depth) = self.nested(Self::parse_power)?; // Right associative
            let depth = node_depth(base_depth.max(exp_depth))?;
            Ok((base.pow(&exp), depth))
        } else {
            Ok((base, base_depth))
        }
    }

    /// Parse unary expressions: -a, +a
    fn parse_unary(&mut self) -> SymEngineResult<(Expression, usize)> {
        match &self.current {
            Token::Minus => {
                self.advance()?;
                let (expr, expr_depth) = self.nested(Self::parse_unary)?;
                Ok((expr.neg(), node_depth(expr_depth)?))
            }
            Token::Plus => {
                self.advance()?;
                self.nested(Self::parse_unary)
            }
            _ => self.parse_primary(),
        }
    }

    /// Parse primary expressions: numbers, variables, function calls, parentheses
    fn parse_primary(&mut self) -> SymEngineResult<(Expression, usize)> {
        match self.current.clone() {
            Token::Number(n) => {
                self.advance()?;
                Ok((Expression::float(n)?, 1))
            }
            Token::Identifier(name) => {
                self.advance()?;

                // Check if this is a function call
                if matches!(self.current, Token::LParen) {
                    self.parse_function_call(&name)
                } else {
                    // It's a variable or constant
                    Ok((Self::get_constant_or_symbol(&name), 1))
                }
            }
            Token::LParen => {
                self.advance()?;
                let inner = self.nested(Self::parse_expression)?;
                self.expect(Token::RParen)?;
                Ok(inner)
            }
            _ => Err(SymEngineError::parse(format!(
                "unexpected token: {:?}",
                self.current
            ))),
        }
    }

    /// Parse a function call: func(args...)
    fn parse_function_call(&mut self, name: &str) -> SymEngineResult<(Expression, usize)> {
        self.expect(Token::LParen)?;

        let mut args = Vec::new();
        let mut args_depth = 0;
        if !matches!(self.current, Token::RParen) {
            loop {
                let (arg, arg_depth) = self.nested(Self::parse_expression)?;
                args_depth = args_depth.max(arg_depth);
                args.push(arg);
                if !matches!(self.current, Token::Comma) {
                    break;
                }
                self.advance()?;
            }
        }

        self.expect(Token::RParen)?;

        let depth = node_depth(args_depth)?;
        Ok((Self::apply_function(name, &args)?, depth))
    }

    /// Apply a known function to its parsed arguments.
    fn apply_function(name: &str, args: &[Expression]) -> SymEngineResult<Expression> {
        match name {
            "sin" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("sin requires 1 argument"));
                }
                Ok(trig::sin(&args[0]))
            }
            "cos" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("cos requires 1 argument"));
                }
                Ok(trig::cos(&args[0]))
            }
            "tan" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("tan requires 1 argument"));
                }
                Ok(trig::tan(&args[0]))
            }
            "exp" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("exp requires 1 argument"));
                }
                Ok(trig::exp(&args[0]))
            }
            "log" | "ln" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("log requires 1 argument"));
                }
                Ok(trig::log(&args[0]))
            }
            "sqrt" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("sqrt requires 1 argument"));
                }
                Ok(trig::sqrt(&args[0]))
            }
            "abs" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("abs requires 1 argument"));
                }
                Ok(trig::abs(&args[0]))
            }
            "sinh" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("sinh requires 1 argument"));
                }
                Ok(trig::sinh(&args[0]))
            }
            "cosh" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("cosh requires 1 argument"));
                }
                Ok(trig::cosh(&args[0]))
            }
            "tanh" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("tanh requires 1 argument"));
                }
                Ok(trig::tanh(&args[0]))
            }
            "asin" | "arcsin" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("asin requires 1 argument"));
                }
                Ok(trig::asin(&args[0]))
            }
            "acos" | "arccos" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("acos requires 1 argument"));
                }
                Ok(trig::acos(&args[0]))
            }
            "atan" | "arctan" => {
                if args.len() != 1 {
                    return Err(SymEngineError::parse("atan requires 1 argument"));
                }
                Ok(trig::atan(&args[0]))
            }
            "pow" => {
                if args.len() != 2 {
                    return Err(SymEngineError::parse("pow requires 2 arguments"));
                }
                Ok(args[0].pow(&args[1]))
            }
            _ => Err(SymEngineError::parse(format!("unknown function: {name}"))),
        }
    }

    /// Get a constant or create a symbol
    fn get_constant_or_symbol(name: &str) -> Expression {
        match name {
            "pi" | "PI" => Expression::pi(),
            "e" | "E" => Expression::e(),
            "i" | "I" => Expression::i(),
            _ => Expression::symbol(name),
        }
    }
}

/// Parse a mathematical expression from a string.
///
/// # Arguments
/// * `input` - The expression string to parse
///
/// # Returns
/// The parsed `Expression` or an error if parsing fails.
///
/// # Examples
///
/// ```ignore
/// use quantrs2_symengine_pure::parser::parse;
///
/// let expr = parse("x^2 + 2*x + 1").unwrap();
/// let expr2 = parse("sin(pi/2)").unwrap();
/// ```
///
/// # Errors
/// Returns `SymEngineError::ParseError` if the input is not a valid expression,
/// nests deeper than [`MAX_NESTING_DEPTH`] levels (parentheses, unary signs,
/// `^` exponents, function arguments), or builds an expression tree deeper
/// than [`MAX_EXPRESSION_DEPTH`] levels.
pub fn parse(input: &str) -> SymEngineResult<Expression> {
    if input.trim().is_empty() {
        return Err(SymEngineError::parse("empty expression"));
    }

    let mut parser = Parser::new(input)?;
    let (expr, _) = parser.parse_expression()?;

    // Ensure we consumed all input
    if !matches!(parser.current, Token::Eof) {
        return Err(SymEngineError::parse(format!(
            "unexpected token at end: {:?}",
            parser.current
        )));
    }

    Ok(expr)
}

/// Parse multiple expressions separated by semicolons.
///
/// # Arguments
/// * `input` - String containing multiple expressions separated by `;`
///
/// # Returns
/// Vector of parsed expressions.
pub fn parse_many(input: &str) -> SymEngineResult<Vec<Expression>> {
    input
        .split(';')
        .filter(|s| !s.trim().is_empty())
        .map(parse)
        .collect()
}

#[cfg(test)]
#[allow(clippy::approx_constant)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_parse_number() {
        let expr = parse("42").expect("should parse");
        assert!(expr.is_number());
        assert!((expr.to_f64().expect("is number") - 42.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_float() {
        let expr = parse("3.14").expect("should parse");
        assert!(expr.is_number());
        assert!((expr.to_f64().expect("is number") - 3.14).abs() < 1e-10);
    }

    #[test]
    fn test_parse_scientific() {
        let expr = parse("1e-10").expect("should parse");
        assert!(expr.is_number());
        assert!((expr.to_f64().expect("is number") - 1e-10).abs() < 1e-20);
    }

    #[test]
    fn test_parse_variable() {
        let expr = parse("x").expect("should parse");
        assert_eq!(expr.as_symbol(), Some("x"));
    }

    #[test]
    fn test_parse_constant_pi() {
        let expr = parse("pi").expect("should parse");
        assert_eq!(expr.as_symbol(), Some("pi"));
    }

    #[test]
    fn test_parse_addition() {
        let expr = parse("x + y").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 3.0);
        values.insert("y".to_string(), 4.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_subtraction() {
        let expr = parse("x - y").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 10.0);
        values.insert("y".to_string(), 3.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_multiplication() {
        let expr = parse("x * y").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 3.0);
        values.insert("y".to_string(), 4.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 12.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_division() {
        let expr = parse("x / y").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 12.0);
        values.insert("y".to_string(), 4.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_power() {
        let expr = parse("x ^ 2").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 3.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 9.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_power_right_associative() {
        // 2^3^2 should be 2^(3^2) = 2^9 = 512, not (2^3)^2 = 64
        let expr = parse("2^3^2").expect("should parse");
        let result = expr.eval(&HashMap::new()).expect("should eval");
        assert!((result - 512.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_unary_minus() {
        let expr = parse("-x").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 5.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - (-5.0)).abs() < 1e-10);
    }

    #[test]
    fn test_parse_parentheses() {
        let expr = parse("(x + y) * z").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 2.0);
        values.insert("y".to_string(), 3.0);
        values.insert("z".to_string(), 4.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 20.0).abs() < 1e-10); // (2+3)*4 = 20
    }

    #[test]
    fn test_parse_complex_expression() {
        let expr = parse("x^2 + 2*x + 1").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 3.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 16.0).abs() < 1e-10); // 9 + 6 + 1 = 16
    }

    #[test]
    fn test_parse_sin() {
        let expr = parse("sin(x)").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 0.0);

        let result = expr.eval(&values).expect("should eval");
        assert!(result.abs() < 1e-10); // sin(0) = 0
    }

    #[test]
    fn test_parse_cos() {
        let expr = parse("cos(x)").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 0.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 1.0).abs() < 1e-10); // cos(0) = 1
    }

    #[test]
    fn test_parse_exp() {
        let expr = parse("exp(x)").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 0.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 1.0).abs() < 1e-10); // exp(0) = 1
    }

    #[test]
    fn test_parse_sqrt() {
        let expr = parse("sqrt(x)").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 4.0);

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_nested_functions() {
        let expr = parse("sin(cos(x))").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 0.0);

        let result = expr.eval(&values).expect("should eval");
        // sin(cos(0)) = sin(1) ≈ 0.8414
        assert!((result - 0.841_470_984_8).abs() < 1e-6);
    }

    #[test]
    fn test_parse_combined() {
        let expr = parse("sin(x)^2 + cos(x)^2").expect("should parse");

        let mut values = HashMap::new();
        values.insert("x".to_string(), 1.5); // any value should give 1

        let result = expr.eval(&values).expect("should eval");
        assert!((result - 1.0).abs() < 1e-10); // sin²+cos² = 1
    }

    #[test]
    fn test_parse_many() {
        let exprs = parse_many("x + 1; y * 2; z ^ 3").expect("should parse");
        assert_eq!(exprs.len(), 3);
    }

    #[test]
    fn test_parse_empty_error() {
        let result = parse("");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_invalid_syntax() {
        let result = parse("x + + y");
        // This might parse depending on the implementation
        // but at least it shouldn't panic
        let _ = result;
    }
}

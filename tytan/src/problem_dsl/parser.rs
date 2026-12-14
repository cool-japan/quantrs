//! Parser for the problem DSL.

use super::ast::*;
use super::error::ParseError;
use super::lexer::Token;

/// Maximum nesting depth accepted by [`Parser`].
///
/// Parenthesised sub-expressions, index expressions and nested array values
/// count together. Deeper input is rejected instead of overflowing the stack.
pub const MAX_DSL_NESTING_DEPTH: usize = 64;

/// Maximum depth of an expression tree accepted by [`Parser`].
///
/// Capping the depth keeps every later recursive walk of the AST (type
/// checking, compilation, `Drop`) within a bounded stack. Long sums do not
/// reach it: a chain of `+`/`-` operands, or of `*` operands only, whose
/// left-deep tree would be deeper is built as a balanced tree instead, with
/// the same operands in the same order and a depth that grows with the
/// logarithm of its length. Chains that fit keep their left-deep shape.
pub const MAX_DSL_EXPRESSION_DEPTH: usize = 256;

fn parse_error(message: String) -> ParseError {
    ParseError {
        message,
        line: 0,
        column: 0,
    }
}

/// Depth of an expression node whose deepest child has depth `child_depth`
/// (leaves have depth 1), rejecting trees deeper than
/// [`MAX_DSL_EXPRESSION_DEPTH`].
fn node_depth(child_depth: usize) -> Result<usize, ParseError> {
    let depth = child_depth.saturating_add(1);
    if depth > MAX_DSL_EXPRESSION_DEPTH {
        return Err(parse_error(format!(
            "expression nested deeper than {MAX_DSL_EXPRESSION_DEPTH} levels"
        )));
    }
    Ok(depth)
}

/// One operand of an operator chain such as `a - b + c`, with its tree depth.
struct ChainOperand {
    /// Whether the operand follows the inverse operator (`-` in a sum, `/`
    /// in a product) rather than the direct one (`+`, `*`).
    inverted: bool,
    expr: Expression,
    depth: usize,
}

/// Build the tree of the chain `x0 op1 x1 op2 x2 …` of one precedence level,
/// whose operators are `direct` (`+`, `*`) or its inverse `inverse` (`-`,
/// `/`). The first operand is never inverted.
///
/// The chain is built left-deep, as left-associative operators parse, unless
/// that tree would be deeper than [`MAX_DSL_EXPRESSION_DEPTH`]. Then it is
/// built as a balanced tree when `regroup_inverses` is set or the chain has no
/// inverse operator, and rejected otherwise.
fn build_chain(
    operands: Vec<ChainOperand>,
    direct: &BinaryOperator,
    inverse: &BinaryOperator,
    regroup_inverses: bool,
) -> Result<(Expression, usize), ParseError> {
    let left_deep_depth = operands
        .iter()
        .map(|operand| operand.depth)
        .reduce(|depth, operand_depth| depth.max(operand_depth).saturating_add(1))
        .unwrap_or(0);
    let balanced = left_deep_depth > MAX_DSL_EXPRESSION_DEPTH
        && (regroup_inverses || operands.iter().all(|operand| !operand.inverted));
    let binary = |inverted: bool, left: Expression, right: Expression| Expression::BinaryOp {
        op: if inverted {
            inverse.clone()
        } else {
            direct.clone()
        },
        left: Box::new(left),
        right: Box::new(right),
    };

    if !balanced {
        let mut operands = operands.into_iter();
        let first = operands
            .next()
            .ok_or_else(|| parse_error("empty operator chain".to_string()))?;
        let (mut expr, mut depth) = (first.expr, first.depth);
        for operand in operands {
            depth = node_depth(depth.max(operand.depth))?;
            expr = binary(operand.inverted, expr, operand.expr);
        }
        return Ok((expr, depth));
    }

    // Combine neighbours pairwise, level by level, keeping their order. A
    // pair takes the orientation of its left operand and joins the two with
    // the direct operator when both have the same orientation, the inverse
    // one otherwise: `+a +b` = `+(a + b)`, `+a -b` = `+(a - b)`,
    // `-a -b` = `-(a + b)` and `-a +b` = `-(a - b)`. This is exact for a
    // commutative direct operator such as `+`.
    let mut level = operands;
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut pending = level.into_iter();
        while let Some(left) = pending.next() {
            match pending.next() {
                Some(right) => next.push(ChainOperand {
                    inverted: left.inverted,
                    depth: node_depth(left.depth.max(right.depth))?,
                    expr: binary(left.inverted != right.inverted, left.expr, right.expr),
                }),
                None => next.push(left),
            }
        }
        level = next;
    }
    level
        .pop()
        .map(|operand| (operand.expr, operand.depth))
        .ok_or_else(|| parse_error("empty operator chain".to_string()))
}

/// Parser for DSL syntax
///
/// The source may be untrusted: nesting is limited by
/// [`MAX_DSL_NESTING_DEPTH`] and expression trees by
/// [`MAX_DSL_EXPRESSION_DEPTH`].
#[derive(Debug, Clone)]
pub struct Parser {
    /// Current tokens
    tokens: Vec<Token>,
    /// Current position
    position: usize,
    /// Error messages
    errors: Vec<ParseError>,
    /// Current nesting depth (see [`MAX_DSL_NESTING_DEPTH`])
    depth: usize,
}

impl Parser {
    /// Create a new parser
    pub const fn new() -> Self {
        Self {
            tokens: Vec::new(),
            position: 0,
            errors: Vec::new(),
            depth: 0,
        }
    }

    /// Set tokens for parsing
    pub fn set_tokens(&mut self, tokens: Vec<Token>) {
        self.tokens = tokens;
        self.position = 0;
        self.errors.clear();
        self.depth = 0;
    }

    /// Run `parse` one nesting level deeper, failing once the input nests
    /// deeper than [`MAX_DSL_NESTING_DEPTH`].
    fn nested<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        if self.depth >= MAX_DSL_NESTING_DEPTH {
            return Err(parse_error(format!(
                "input nested deeper than {MAX_DSL_NESTING_DEPTH} levels"
            )));
        }
        self.depth += 1;
        let result = parse(self);
        self.depth -= 1;
        result
    }

    /// Parse tokens into AST
    pub fn parse(&mut self) -> Result<AST, ParseError> {
        self.parse_program()
    }

    /// Parse program
    fn parse_program(&mut self) -> Result<AST, ParseError> {
        let mut declarations = Vec::new();
        let mut objective = None;
        let mut constraints = Vec::new();

        while !self.is_at_end() {
            match self.current_token() {
                Token::Var | Token::Param => {
                    declarations.push(self.parse_declaration()?);
                }
                Token::Minimize | Token::Maximize => {
                    if objective.is_some() {
                        return Err(ParseError {
                            message: "Multiple objectives not supported yet".to_string(),
                            line: 0,
                            column: 0,
                        });
                    }
                    objective = Some(self.parse_objective()?);
                }
                Token::Subject => {
                    self.advance(); // consume 'subject'
                    self.expect(Token::To)?;

                    while !self.is_at_end() && !matches!(self.current_token(), Token::Eof) {
                        constraints.push(self.parse_constraint()?);
                    }
                }
                Token::NewLine | Token::Comment(_) => {
                    self.advance();
                }
                _ => {
                    return Err(ParseError {
                        message: format!("Unexpected token: {:?}", self.current_token()),
                        line: 0,
                        column: 0,
                    });
                }
            }
        }

        let obj = objective.ok_or_else(|| ParseError {
            message: "No objective function found".to_string(),
            line: 0,
            column: 0,
        })?;

        Ok(AST::Program {
            declarations,
            objective: obj,
            constraints,
        })
    }

    /// Parse declaration
    fn parse_declaration(&mut self) -> Result<Declaration, ParseError> {
        match self.current_token() {
            Token::Var => self.parse_variable_declaration(),
            Token::Param => self.parse_parameter_declaration(),
            _ => Err(ParseError {
                message: "Expected variable or parameter declaration".to_string(),
                line: 0,
                column: 0,
            }),
        }
    }

    /// Parse variable declaration
    fn parse_variable_declaration(&mut self) -> Result<Declaration, ParseError> {
        self.advance(); // consume 'var'

        let name = self.expect_identifier()?;
        let var_type = self.parse_variable_type()?;

        self.expect(Token::Semicolon)?;

        Ok(Declaration::Variable {
            name,
            var_type,
            domain: None,
            attributes: std::collections::HashMap::new(),
        })
    }

    /// Parse parameter declaration
    fn parse_parameter_declaration(&mut self) -> Result<Declaration, ParseError> {
        self.advance(); // consume 'param'

        let name = self.expect_identifier()?;
        self.expect(Token::Equal)?;
        let value = self.parse_value()?;

        self.expect(Token::Semicolon)?;

        Ok(Declaration::Parameter {
            name,
            value,
            description: None,
        })
    }

    /// Parse variable type
    fn parse_variable_type(&mut self) -> Result<super::types::VarType, ParseError> {
        use super::types::VarType;

        match self.current_token() {
            Token::Binary => {
                self.advance();
                Ok(VarType::Binary)
            }
            Token::Integer => {
                self.advance();
                Ok(VarType::Integer)
            }
            Token::Continuous => {
                self.advance();
                Ok(VarType::Continuous)
            }
            _ => Err(ParseError {
                message: "Expected variable type (binary, integer, continuous)".to_string(),
                line: 0,
                column: 0,
            }),
        }
    }

    /// Parse value
    fn parse_value(&mut self) -> Result<Value, ParseError> {
        match self.current_token() {
            Token::Number(n) => {
                let value = *n;
                self.advance();
                Ok(Value::Number(value))
            }
            Token::Boolean(b) => {
                let value = *b;
                self.advance();
                Ok(Value::Boolean(value))
            }
            Token::String(s) => {
                let value = s.clone();
                self.advance();
                Ok(Value::String(value))
            }
            Token::LeftBracket => {
                self.advance(); // consume '['
                let mut elements = Vec::new();

                while !matches!(self.current_token(), Token::RightBracket) {
                    elements.push(self.nested(Self::parse_value)?);

                    if matches!(self.current_token(), Token::Comma) {
                        self.advance();
                    } else {
                        break;
                    }
                }

                self.expect(Token::RightBracket)?;
                Ok(Value::Array(elements))
            }
            _ => Err(ParseError {
                message: "Expected value".to_string(),
                line: 0,
                column: 0,
            }),
        }
    }

    /// Parse objective
    fn parse_objective(&mut self) -> Result<Objective, ParseError> {
        match self.current_token() {
            Token::Minimize => {
                self.advance();
                let expr = self.parse_expression()?;
                self.expect(Token::Semicolon)?;
                Ok(Objective::Minimize(expr))
            }
            Token::Maximize => {
                self.advance();
                let expr = self.parse_expression()?;
                self.expect(Token::Semicolon)?;
                Ok(Objective::Maximize(expr))
            }
            _ => Err(ParseError {
                message: "Expected minimize or maximize".to_string(),
                line: 0,
                column: 0,
            }),
        }
    }

    /// Parse constraint
    fn parse_constraint(&mut self) -> Result<Constraint, ParseError> {
        let expression = self.parse_constraint_expression()?;
        self.expect(Token::Semicolon)?;

        Ok(Constraint {
            name: None,
            expression,
            tags: Vec::new(),
        })
    }

    /// Parse constraint expression
    fn parse_constraint_expression(&mut self) -> Result<ConstraintExpression, ParseError> {
        let left = self.parse_expression()?;

        let op = match self.current_token() {
            Token::Equal => ComparisonOp::Equal,
            Token::NotEqual => ComparisonOp::NotEqual,
            Token::Less => ComparisonOp::Less,
            Token::Greater => ComparisonOp::Greater,
            Token::LessEqual => ComparisonOp::LessEqual,
            Token::GreaterEqual => ComparisonOp::GreaterEqual,
            _ => {
                return Err(ParseError {
                    message: "Expected comparison operator".to_string(),
                    line: 0,
                    column: 0,
                })
            }
        };

        self.advance(); // consume operator
        let right = self.parse_expression()?;

        Ok(ConstraintExpression::Comparison { left, op, right })
    }

    /// Parse expression
    fn parse_expression(&mut self) -> Result<Expression, ParseError> {
        self.parse_expression_with_depth().map(|(expr, _)| expr)
    }

    /// Parse an expression together with the depth of its tree.
    fn parse_expression_with_depth(&mut self) -> Result<(Expression, usize), ParseError> {
        self.parse_additive()
    }

    /// Parse additive expression
    fn parse_additive(&mut self) -> Result<(Expression, usize), ParseError> {
        let (expr, depth) = self.parse_multiplicative()?;
        let mut operands = vec![ChainOperand {
            inverted: false,
            expr,
            depth,
        }];

        loop {
            let inverted = match self.current_token() {
                Token::Plus => false,
                Token::Minus => true,
                _ => break,
            };
            self.advance();
            let (expr, depth) = self.parse_multiplicative()?;
            operands.push(ChainOperand {
                inverted,
                expr,
                depth,
            });
        }

        build_chain(
            operands,
            &BinaryOperator::Add,
            &BinaryOperator::Subtract,
            true,
        )
    }

    /// Parse multiplicative expression
    fn parse_multiplicative(&mut self) -> Result<(Expression, usize), ParseError> {
        let (expr, depth) = self.parse_primary()?;
        let mut operands = vec![ChainOperand {
            inverted: false,
            expr,
            depth,
        }];

        loop {
            let inverted = match self.current_token() {
                Token::Times => false,
                Token::Divide => true,
                _ => break,
            };
            self.advance();
            let (expr, depth) = self.parse_primary()?;
            operands.push(ChainOperand {
                inverted,
                expr,
                depth,
            });
        }

        // Only a product without `/` is regrouped.
        build_chain(
            operands,
            &BinaryOperator::Multiply,
            &BinaryOperator::Divide,
            false,
        )
    }

    /// Parse primary expression
    fn parse_primary(&mut self) -> Result<(Expression, usize), ParseError> {
        match self.current_token() {
            Token::Number(n) => {
                let value = *n;
                self.advance();
                Ok((Expression::Literal(Value::Number(value)), 1))
            }
            Token::Boolean(b) => {
                let value = *b;
                self.advance();
                Ok((Expression::Literal(Value::Boolean(value)), 1))
            }
            Token::String(s) => {
                let value = s.clone();
                self.advance();
                Ok((Expression::Literal(Value::String(value)), 1))
            }
            Token::Identifier(name) => {
                let var_name = name.clone();
                self.advance();

                // Check for indexing
                if matches!(self.current_token(), Token::LeftBracket) {
                    self.advance(); // consume '['
                    let mut indices = Vec::new();
                    let mut indices_depth = 0;

                    loop {
                        let (index, index_depth) =
                            self.nested(Self::parse_expression_with_depth)?;
                        indices_depth = indices_depth.max(index_depth);
                        indices.push(index);

                        if matches!(self.current_token(), Token::Comma) {
                            self.advance();
                        } else {
                            break;
                        }
                    }

                    self.expect(Token::RightBracket)?;
                    Ok((
                        Expression::IndexedVar {
                            name: var_name,
                            indices,
                        },
                        node_depth(indices_depth)?,
                    ))
                } else {
                    Ok((Expression::Variable(var_name), 1))
                }
            }
            Token::LeftParen => {
                self.advance(); // consume '('
                let inner = self.nested(Self::parse_expression_with_depth)?;
                self.expect(Token::RightParen)?;
                Ok(inner)
            }
            _ => Err(ParseError {
                message: "Expected expression".to_string(),
                line: 0,
                column: 0,
            }),
        }
    }

    /// Current token
    fn current_token(&self) -> &Token {
        self.tokens.get(self.position).unwrap_or(&Token::Eof)
    }

    /// Advance to next token
    fn advance(&mut self) {
        if !self.is_at_end() {
            self.position += 1;
        }
    }

    /// Check if at end of tokens
    fn is_at_end(&self) -> bool {
        self.position >= self.tokens.len() || matches!(self.current_token(), Token::Eof)
    }

    /// Expect specific token
    fn expect(&mut self, expected: Token) -> Result<(), ParseError> {
        if std::mem::discriminant(self.current_token()) == std::mem::discriminant(&expected) {
            self.advance();
            Ok(())
        } else {
            Err(ParseError {
                message: format!("Expected {:?}, found {:?}", expected, self.current_token()),
                line: 0,
                column: 0,
            })
        }
    }

    /// Expect identifier and return its name
    fn expect_identifier(&mut self) -> Result<String, ParseError> {
        match self.current_token() {
            Token::Identifier(name) => {
                let result = name.clone();
                self.advance();
                Ok(result)
            }
            _ => Err(ParseError {
                message: "Expected identifier".to_string(),
                line: 0,
                column: 0,
            }),
        }
    }
}

impl Default for Parser {
    fn default() -> Self {
        Self::new()
    }
}

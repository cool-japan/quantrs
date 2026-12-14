//! Resource-limit regression tests for the problem DSL parser.
//!
//! Deeply nested source used to recurse once per level (a stack overflow
//! aborts the whole process), and long operator chains built boxed trees deep
//! enough to overflow later recursive walks, including `Drop`. Long sums are
//! now built as balanced trees; other long chains are bounded by the depth
//! limit.

use quantrs2_tytan::problem_dsl::{
    BinaryOperator, Expression, Objective, ProblemDSL, Value, AST, MAX_DSL_EXPRESSION_DEPTH,
    MAX_DSL_NESTING_DEPTH,
};

/// Stack size for the threads the inputs are parsed on (std's spawn default).
const TEST_STACK_SIZE: usize = 2 * 1024 * 1024;

/// Far beyond every limit: unguarded recursion this deep overflows any stack.
const HOSTILE_DEPTH: usize = 100_000;

fn parses(source: String) -> bool {
    std::thread::Builder::new()
        .stack_size(TEST_STACK_SIZE)
        .spawn(move || ProblemDSL::new().parse(&source).is_ok())
        .expect("spawn test thread")
        .join()
        .expect("test thread panicked")
}

fn minimize(expression: &str) -> String {
    format!("var x binary;\nminimize {expression};\n")
}

fn parens(depth: usize) -> String {
    minimize(&format!("{}x{}", "(".repeat(depth), ")".repeat(depth)))
}

fn sum_chain(terms: usize) -> String {
    minimize(&format!("x{}", " + x".repeat(terms.saturating_sub(1))))
}

/// A chain with `/`, which is never regrouped.
fn quotient_chain(operands: usize) -> String {
    minimize(&format!("x{}", " / x".repeat(operands.saturating_sub(1))))
}

fn objective(ast: &AST) -> &Expression {
    match ast {
        AST::Program {
            objective: Objective::Minimize(expression),
            ..
        } => expression,
        other => panic!("unexpected AST: {other:?}"),
    }
}

/// Value and depth of an expression built from number literals.
fn evaluate(expression: &Expression) -> (f64, usize) {
    match expression {
        Expression::Literal(Value::Number(value)) => (*value, 1),
        Expression::BinaryOp { op, left, right } => {
            let ((left, left_depth), (right, right_depth)) = (evaluate(left), evaluate(right));
            let value = match op {
                BinaryOperator::Add => left + right,
                BinaryOperator::Subtract => left - right,
                BinaryOperator::Multiply => left * right,
                BinaryOperator::Divide => left / right,
                other => panic!("unexpected operator {other:?}"),
            };
            (value, left_depth.max(right_depth) + 1)
        }
        other => panic!("unexpected expression {other:?}"),
    }
}

// The lexer reads parameter assignment as `==` (a single `=` is a lexer
// error), so these sources use `param p == …` to reach the parser.

#[test]
fn hostile_nesting_is_rejected() {
    assert!(!parses(parens(HOSTILE_DEPTH)));
    assert!(!parses(quotient_chain(HOSTILE_DEPTH)));
    assert!(!parses(minimize(&format!(
        "{}0{}",
        "x[".repeat(HOSTILE_DEPTH),
        "]".repeat(HOSTILE_DEPTH)
    ))));
    assert!(!parses(format!(
        "param p == {}1{};\nvar x binary;\nminimize x;\n",
        "[".repeat(HOSTILE_DEPTH),
        "]".repeat(HOSTILE_DEPTH)
    )));
}

#[test]
fn input_at_the_limits_is_accepted() {
    assert!(parses(parens(MAX_DSL_NESTING_DEPTH)));
    assert!(!parses(parens(MAX_DSL_NESTING_DEPTH + 1)));
    assert!(parses(quotient_chain(MAX_DSL_EXPRESSION_DEPTH)));
    assert!(!parses(quotient_chain(MAX_DSL_EXPRESSION_DEPTH + 1)));
    assert!(parses(format!(
        "param p == {}1{};\nvar x binary;\nminimize x;\n",
        "[".repeat(10),
        "]".repeat(10)
    )));
    // (The constraint list does not skip newline tokens, so it stays on
    // the `subject to` line.)
    assert!(parses(
        "var x binary;\nvar y binary;\nminimize x + y;\nsubject to x + y >= 1;".to_string()
    ));
}

#[test]
fn long_sums_are_balanced_and_keep_their_value() {
    // Before the depth limit, long sums parsed (as deep trees); they must
    // keep parsing, now as shallow trees with the same value.
    assert!(parses(sum_chain(HOSTILE_DEPTH)));
    assert!(parses(minimize(&format!("x{}", " * x".repeat(1_000)))));

    for terms in [2, 3, 64, 65, 255, 256, 257, 258, 1_000, 4_097] {
        // 1 - 2 + 3 - 4 …, with runs of equal signs mixed in.
        let mut source = String::from("1");
        let mut expected = 1.0;
        for k in 2..=terms {
            let negative = k % 2 == 0 || k % 7 == 0;
            source.push_str(if negative { " - " } else { " + " });
            source.push_str(&k.to_string());
            expected += if negative { -(k as f64) } else { k as f64 };
        }
        let ast = ProblemDSL::new()
            .parse(&minimize(&source))
            .expect("long sums parse");
        let (value, depth) = evaluate(objective(&ast));
        assert_eq!(value, expected, "{terms} terms");
        if terms <= MAX_DSL_EXPRESSION_DEPTH {
            // Chains that fit keep their left-deep shape.
            assert_eq!(depth, terms, "{terms} terms");
        } else {
            assert!(
                depth <= 1 + terms.ilog2() as usize + 1,
                "{terms} terms: depth {depth}"
            );
        }
    }

    // `/` chains are not regrouped, so their value keeps left-to-right order.
    let ast = ProblemDSL::new()
        .parse(&minimize(&format!("1{}", " / 2".repeat(100))))
        .expect("quotient chain");
    assert_eq!(evaluate(objective(&ast)), (0.5_f64.powi(100), 101));
}

#[test]
fn long_sums_compile_like_short_ones() {
    use std::fmt::Write as _;

    // Past the depth limit, so the objective is built as a balanced tree.
    let variables = MAX_DSL_EXPRESSION_DEPTH + 44;
    let mut source = String::new();
    let mut objective = String::new();
    for i in 0..variables {
        writeln!(source, "var x{i} binary;").expect("write to String");
        if i > 0 {
            objective.push_str(if i % 3 == 0 { " - " } else { " + " });
        }
        write!(objective, "x{i}").expect("write to String");
    }
    writeln!(source, "minimize {objective};").expect("write to String");

    let mut dsl = ProblemDSL::new();
    let ast = dsl.parse(&source).expect("long objective parses");
    let qubo = dsl.compile_to_qubo(&ast).expect("long objective compiles");
    for i in 0..variables {
        let expected = if i > 0 && i % 3 == 0 { -1.0 } else { 1.0 };
        assert_eq!(qubo[[i, i]], expected, "x{i}");
    }
}

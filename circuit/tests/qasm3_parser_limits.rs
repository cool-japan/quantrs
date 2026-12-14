//! Resource-limit regression tests for the OpenQASM 3.0 parser.
//!
//! Each hostile input below used to recurse once per nesting level, or to
//! build an expression tree one level deeper per operator, so a few hundred
//! kilobytes of text overflowed the stack and aborted the whole process. They
//! must now fail with an ordinary error, while inputs at the documented limits
//! still parse, validate and drop on a thread with std's default 2 MiB stack.

use quantrs2_circuit::qasm::parser::{MAX_EXPRESSION_DEPTH, MAX_NESTING_DEPTH};
use quantrs2_circuit::qasm::{parse_qasm3, validate_qasm3};

/// Stack size for the threads the inputs are parsed on (std's spawn default).
const TEST_STACK_SIZE: usize = 2 * 1024 * 1024;

/// Far beyond every limit: unguarded recursion this deep overflows any stack.
const HOSTILE_DEPTH: usize = 100_000;

fn on_test_stack<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(TEST_STACK_SIZE)
        .spawn(work)
        .expect("spawn test thread")
        .join()
        .expect("test thread panicked")
}

fn program(body: &str) -> String {
    format!("OPENQASM 3.0;\n{body}\n")
}

fn parens(depth: usize) -> String {
    program(&format!(
        "const c = {}1{};",
        "(".repeat(depth),
        ")".repeat(depth)
    ))
}

fn sum_chain(terms: usize) -> String {
    program(&format!(
        "const c = 1{};",
        "+1".repeat(terms.saturating_sub(1))
    ))
}

fn nested_for_loops(depth: usize) -> String {
    program(&format!(
        "{}{}",
        "for i in [0:1] {\n".repeat(depth),
        "}\n".repeat(depth)
    ))
}

#[test]
fn hostile_parenthesised_expression_is_rejected() {
    let src = parens(HOSTILE_DEPTH);
    assert!(on_test_stack(move || parse_qasm3(&src).is_err()));
}

#[test]
fn hostile_unary_chain_is_rejected() {
    let src = program(&format!("const c = {}1;", "-".repeat(HOSTILE_DEPTH)));
    assert!(on_test_stack(move || parse_qasm3(&src).is_err()));
}

#[test]
fn hostile_binary_chain_is_rejected() {
    // Parsed iteratively, but the resulting left-deep tree used to overflow
    // the stack in constant evaluation, validation and `Drop`.
    let src = sum_chain(HOSTILE_DEPTH);
    assert!(on_test_stack(move || parse_qasm3(&src).is_err()));
}

#[test]
fn hostile_call_and_index_nesting_is_rejected() {
    let calls = program(&format!(
        "const c = {}1{};",
        "sin(".repeat(HOSTILE_DEPTH),
        ")".repeat(HOSTILE_DEPTH)
    ));
    assert!(on_test_stack(move || parse_qasm3(&calls).is_err()));
    let indices = program(&format!(
        "const c = {}0{};",
        "a[".repeat(HOSTILE_DEPTH),
        "]".repeat(HOSTILE_DEPTH)
    ));
    assert!(on_test_stack(move || parse_qasm3(&indices).is_err()));
}

#[test]
fn hostile_statement_nesting_is_rejected() {
    let src = nested_for_loops(HOSTILE_DEPTH);
    assert!(on_test_stack(move || parse_qasm3(&src).is_err()));
}

#[test]
fn conditions_parse_and_hostile_if_nesting_is_rejected() {
    // A condition's comparison operator used to be swallowed by the
    // expression grammar, so no `if`/`while` statement could be parsed.
    let single = program("qubit q;\nbit c;\nif (c == 1) x q;\nwhile (c != 0) { x q; }");
    parse_qasm3(&single).expect("if/while conditions parse");

    let hostile = program(&format!(
        "qubit q;\nbit c;\n{}x q;",
        "if (c == 1) ".repeat(HOSTILE_DEPTH)
    ));
    assert!(on_test_stack(move || parse_qasm3(&hostile).is_err()));
}

#[test]
fn nesting_at_the_limit_is_accepted() {
    on_test_stack(|| {
        parse_qasm3(&parens(MAX_NESTING_DEPTH)).expect("parens at the nesting limit");
        assert!(parse_qasm3(&parens(MAX_NESTING_DEPTH + 1)).is_err());

        // The outermost loop is a top-level statement: `n` loops nest their
        // bodies `n - 1` levels deep.
        let program = parse_qasm3(&nested_for_loops(MAX_NESTING_DEPTH + 1))
            .expect("statements at the nesting limit");
        validate_qasm3(&program).expect("nested loops validate");
        assert!(parse_qasm3(&nested_for_loops(MAX_NESTING_DEPTH + 2)).is_err());
    });
}

#[test]
fn binary_chain_at_the_limit_is_accepted() {
    on_test_stack(|| {
        // `MAX_EXPRESSION_DEPTH` terms nest exactly `MAX_EXPRESSION_DEPTH` levels.
        let src = program(&format!(
            "qubit q;\nconst c = 1{};\nrx(c) q;",
            "+1".repeat(MAX_EXPRESSION_DEPTH - 1)
        ));
        let program = parse_qasm3(&src).expect("chain at the expression-depth limit");
        validate_qasm3(&program).expect("deep constant validates");
        drop(program);
        assert!(parse_qasm3(&sum_chain(MAX_EXPRESSION_DEPTH + 1)).is_err());
    });
}

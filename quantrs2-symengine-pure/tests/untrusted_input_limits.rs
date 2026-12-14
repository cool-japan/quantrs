//! Regression tests for untrusted text and binary input.
//!
//! Deeply nested text used to recurse once per level in the parser (a stack
//! overflow aborts the whole process), long operator chains built trees deep
//! enough to overflow later recursive walks, and a few bytes of binary input
//! could declare billions of elements to reserve up front. Long sums and
//! products are now built as balanced trees; other long chains are bounded
//! by the depth limit.

use std::collections::HashMap;

use quantrs2_symengine_pure::parser::{parse, MAX_EXPRESSION_DEPTH, MAX_NESTING_DEPTH};
use quantrs2_symengine_pure::serialize::{
    from_bytes, from_bytes_many, matrix_from_bytes, matrix_to_bytes, to_bytes, to_bytes_many,
};
use quantrs2_symengine_pure::Expression;

/// Stack size for the threads the inputs are parsed on (std's spawn default).
const TEST_STACK_SIZE: usize = 2 * 1024 * 1024;

/// Far beyond every limit: unguarded recursion this deep overflows any stack.
const HOSTILE_DEPTH: usize = 100_000;

/// Operands of the long sums and products, well past [`MAX_EXPRESSION_DEPTH`].
/// (Kept moderate: egg's `RecExpr::add` costs O(n) per node in debug builds,
/// so building large expressions is quadratic there, though not in release.)
const LONG_CHAIN: usize = 2_000;

fn on_test_stack<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(TEST_STACK_SIZE)
        .spawn(work)
        .expect("spawn test thread")
        .join()
        .expect("test thread panicked")
}

fn parens(depth: usize) -> String {
    format!("{}x{}", "(".repeat(depth), ")".repeat(depth))
}

fn sum_chain(terms: usize) -> String {
    format!("x{}", "+x".repeat(terms.saturating_sub(1)))
}

/// A chain with `/`, which is never regrouped.
fn quotient_chain(operands: usize) -> String {
    format!("x{}", "/x".repeat(operands.saturating_sub(1)))
}

#[test]
fn hostile_nesting_is_rejected() {
    let inputs = vec![
        parens(HOSTILE_DEPTH),
        format!("{}x", "-".repeat(HOSTILE_DEPTH)),
        format!("{}x", "+".repeat(HOSTILE_DEPTH)),
        format!("x{}", "^x".repeat(HOSTILE_DEPTH)),
        format!(
            "{}x{}",
            "sin(".repeat(HOSTILE_DEPTH),
            ")".repeat(HOSTILE_DEPTH)
        ),
        quotient_chain(HOSTILE_DEPTH),
        format!("x{}", "*x/x".repeat(HOSTILE_DEPTH)),
    ];
    for input in inputs {
        let prefix: String = input.chars().take(12).collect();
        assert!(
            on_test_stack(move || parse(&input).is_err()),
            "{prefix}… should be rejected"
        );
    }
}

#[test]
fn input_at_the_limits_is_accepted_and_usable() {
    on_test_stack(|| {
        let mut values = HashMap::new();
        values.insert("x".to_string(), 1.0);

        let nested = parse(&parens(MAX_NESTING_DEPTH)).expect("parens at the nesting limit");
        assert!((nested.eval(&values).expect("eval") - 1.0).abs() < 1e-12);
        assert!(parse(&parens(MAX_NESTING_DEPTH + 1)).is_err());

        let chain = parse(&quotient_chain(MAX_EXPRESSION_DEPTH)).expect("chain at the depth limit");
        assert!((chain.eval(&values).expect("eval") - 1.0).abs() < 1e-12);
        assert!(!chain.to_string().is_empty());
        assert!(parse(&quotient_chain(MAX_EXPRESSION_DEPTH + 1)).is_err());
    });
}

#[test]
fn long_sums_and_products_are_balanced() {
    on_test_stack(|| {
        let mut values = HashMap::new();
        values.insert("x".to_string(), 1.0);

        // Before the depth limit these parsed as deep trees; they must keep
        // parsing, now as shallow ones with the same value.
        let sum = parse(&sum_chain(LONG_CHAIN)).expect("long sum");
        assert!((sum.eval(&values).expect("eval") - LONG_CHAIN as f64).abs() < 1e-6);
        assert!(!sum.to_string().is_empty());
        let product = parse(&format!("x{}", "*x".repeat(LONG_CHAIN))).expect("long product");
        assert!((product.eval(&values).expect("eval") - 1.0).abs() < 1e-12);

        for terms in [2_usize, 64, 65, 256, 257, 258, 1_000] {
            // 1 - 2 + 3 - 4 …, with runs of equal signs mixed in.
            let mut source = String::from("1");
            let mut expected = 1.0;
            for k in 2..=terms {
                let negative = k % 2 == 0 || k % 7 == 0;
                source.push_str(if negative { " - " } else { " + " });
                source.push_str(&k.to_string());
                expected += if negative { -(k as f64) } else { k as f64 };
            }
            let value = parse(&source)
                .and_then(|expr| expr.eval(&values))
                .unwrap_or_else(|e| panic!("{terms} terms: {e}"));
            assert!((value - expected).abs() < 1e-6, "{terms} terms: {value}");
        }

        // Chains that fit keep the left-deep shape the parser always built.
        let left_deep = |terms: usize| {
            (1..terms).fold(Expression::symbol("x"), |sum, _| {
                sum + Expression::symbol("x")
            })
        };
        let at_limit = parse(&sum_chain(MAX_EXPRESSION_DEPTH)).expect("sum at the limit");
        assert_eq!(at_limit, left_deep(MAX_EXPRESSION_DEPTH));
        let past_limit = parse(&sum_chain(MAX_EXPRESSION_DEPTH + 1)).expect("sum past the limit");
        assert_ne!(past_limit, left_deep(MAX_EXPRESSION_DEPTH + 1));
        let (x, y, z) = (
            Expression::symbol("x"),
            Expression::symbol("y"),
            Expression::symbol("z"),
        );
        assert_eq!(
            parse("x + y - z").expect("short sum"),
            x.clone() + y.clone() - z.clone()
        );
        assert_eq!(parse("x * y / z").expect("short product"), x * y / z);
    });
}

#[test]
fn ordinary_expressions_still_parse() {
    let mut values = HashMap::new();
    values.insert("x".to_string(), 2.0);
    for (input, expected) in [
        ("x - x - x", -2.0),
        ("--x", 2.0),
        ("+x", 2.0),
        ("x^2^3", 256.0),
        ("pow(x, 3) / 2", 4.0),
        ("sqrt(x * 8)", 4.0),
    ] {
        let value = parse(input)
            .and_then(|expr| expr.eval(&values))
            .unwrap_or_else(|e| panic!("{input}: {e}"));
        assert!((value - expected).abs() < 1e-9, "{input} = {value}");
    }
}

#[test]
fn untrusted_counts_do_not_reserve_memory() {
    // Four bytes declaring u32::MAX expressions used to reserve ~100 GB.
    assert!(from_bytes_many(&u32::MAX.to_le_bytes()).is_err());
    // Eight bytes declaring a u32::MAX × u32::MAX matrix.
    let mut dims = u32::MAX.to_le_bytes().to_vec();
    dims.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(matrix_from_bytes(&dims).is_err());
    // A length prefix larger than the buffer.
    assert!(from_bytes(&u32::MAX.to_le_bytes()).is_err());
    assert!(from_bytes(&[1, 0]).is_err());

    // Well-formed buffers still round-trip.
    let exprs = vec![Expression::symbol("a"), Expression::symbol("b")];
    let decoded = from_bytes_many(&to_bytes_many(&exprs).expect("encode")).expect("decode");
    assert_eq!(decoded, exprs);
    let single = to_bytes(&Expression::symbol("theta")).expect("encode");
    assert_eq!(
        from_bytes(&single).expect("decode"),
        Expression::symbol("theta")
    );
    let matrix = quantrs2_symengine_pure::matrix::SymbolicMatrix::identity(2);
    let decoded = matrix_from_bytes(&matrix_to_bytes(&matrix).expect("encode")).expect("decode");
    assert_eq!((decoded.nrows(), decoded.ncols()), (2, 2));
}

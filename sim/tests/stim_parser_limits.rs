//! Regression tests for parsing untrusted Stim circuit text: `REPEAT` block
//! structure, resource limits and argument validation.

use quantrs2_sim::error::SimulatorError;
use quantrs2_sim::stim_dem::{DEMError, DetectorErrorModel, MAX_DEM_DETECTORS};
use quantrs2_sim::stim_executor::StimExecutor;
use quantrs2_sim::stim_parser::{
    MeasurementBasis, SingleQubitGateType, StimCircuit, StimInstruction, StimParseLimits,
    MAX_STIM_EXPANDED_OPERATIONS, MAX_STIM_OBSERVABLES, MAX_STIM_QUBITS, MAX_STIM_REPEAT_COUNT,
    MAX_STIM_REPEAT_DEPTH,
};

fn parse(text: &str) -> StimCircuit {
    StimCircuit::from_str(text).unwrap_or_else(|e| panic!("{text:?} should parse: {e}"))
}

fn assert_rejected(text: &str) {
    assert!(
        StimCircuit::from_str(text).is_err(),
        "{text:?} should be rejected"
    );
}

fn assert_over_limit(text: &str) {
    match StimCircuit::from_str(text) {
        Err(SimulatorError::InvalidInput(_)) => {}
        other => panic!("{text:?} should exceed a limit, got {other:?}"),
    }
}

const fn h(qubit: usize) -> StimInstruction {
    StimInstruction::SingleQubitGate {
        gate_type: SingleQubitGateType::H,
        qubit,
    }
}

const fn x(qubit: usize) -> StimInstruction {
    StimInstruction::SingleQubitGate {
        gate_type: SingleQubitGateType::X,
        qubit,
    }
}

#[test]
fn nested_repeat_blocks_close_at_their_own_brace() {
    // The body used to end at the first `}`: `X 1` escaped the outer block.
    let circuit = parse("REPEAT 2 {\n    REPEAT 3 {\n        H 0\n    }\n    X 1\n}\nM 0 1\n");
    assert_eq!(
        circuit.instructions,
        vec![
            StimInstruction::Repeat {
                count: 2,
                instructions: vec![
                    StimInstruction::Repeat {
                        count: 3,
                        instructions: vec![h(0)],
                    },
                    x(1),
                ],
            },
            StimInstruction::Measure {
                basis: MeasurementBasis::Z,
                qubits: vec![0, 1],
            },
        ]
    );
    assert_eq!(circuit.num_qubits, 2);
}

#[test]
fn braces_may_share_a_line_with_instructions() {
    let multi_line = parse("REPEAT 2 {\nH 0\n}\n");
    assert_eq!(
        parse("REPEAT 2 { H 0 }").instructions,
        multi_line.instructions
    );
    assert_eq!(parse("repeat 2{H 0}").instructions, multi_line.instructions);
    assert_eq!(
        parse("REPEAT 3 {}").instructions,
        vec![StimInstruction::Repeat {
            count: 3,
            instructions: vec![],
        }]
    );
    assert_eq!(parse("H 0 # trailing comment").instructions, vec![h(0)]);
}

#[test]
fn comments_stay_in_their_block() {
    let circuit = parse("# top\nREPEAT 2 {\n# inner\nH 0\n}\n");
    assert_eq!(circuit.metadata, vec!["top".to_string()]);
    assert_eq!(
        circuit.instructions[1],
        StimInstruction::Repeat {
            count: 2,
            instructions: vec![StimInstruction::Comment("inner".to_string()), h(0)],
        }
    );
}

#[test]
fn malformed_blocks_are_rejected() {
    assert_rejected("REPEAT 2 {\nH 0\n");
    assert_rejected("H 0\n}\n");
    assert_rejected("{\nH 0\n}\n");
    assert_rejected("REPEAT {\nH 0\n}\n");
    assert_rejected("REPEAT abc {\nH 0\n}\n");
    assert_rejected("REPEAT -1 {\nH 0\n}\n");
    assert_rejected("REPEAT 2 3 {\nH 0\n}\n");
    assert_rejected("REPEAT 2\nH 0\n}\n");
    assert_rejected("H 0 {\n}\n");
}

#[test]
fn every_instruction_counts_towards_the_qubits() {
    assert_eq!(parse("REPEAT 2 {\nH 5\n}").num_qubits, 6);
    assert_eq!(parse("MR 3").num_qubits, 4);
    assert_eq!(parse("X_ERROR(0.1) 7").num_qubits, 8);
    assert_eq!(parse("E(0.1) X2 Z9").num_qubits, 10);
    assert_eq!(parse("DEPOLARIZE2(0.1) 0 11").num_qubits, 12);
    // QUBIT_COORDS is metadata and stays lenient (Stim writes coordinates in
    // the parentheses; this parser reads the qubit there).
    assert_eq!(parse("QUBIT_COORDS(4) 1.5 2.5").num_qubits, 0);
    assert_eq!(parse("QUBIT_COORDS(20000) 0").num_qubits, 0);
    parse("QUBIT_COORDS(0.5) 0");

    let mut circuit = StimCircuit::new();
    circuit.add_instruction(StimInstruction::Repeat {
        count: 2,
        instructions: vec![StimInstruction::Repeat {
            count: 2,
            instructions: vec![h(6)],
        }],
    });
    assert_eq!(circuit.num_qubits, 7);
}

#[test]
fn qubit_limit_covers_every_instruction() {
    let at_limit = MAX_STIM_QUBITS - 1;
    assert_eq!(parse(&format!("H {at_limit}")).num_qubits, MAX_STIM_QUBITS);
    for text in [
        format!("H {MAX_STIM_QUBITS}"),
        format!("MR {MAX_STIM_QUBITS}"),
        format!("X_ERROR(0.1) {MAX_STIM_QUBITS}"),
        format!("E(0.1) X{MAX_STIM_QUBITS}"),
        format!("REPEAT 2 {{\nH {MAX_STIM_QUBITS}\n}}"),
        "H 18446744073709551615".to_string(),
    ] {
        assert_over_limit(&text);
    }
}

#[test]
fn repeat_expansion_is_bounded() {
    // Each count is within the limit; their product is 10^12.
    assert_over_limit("REPEAT 1000000 {\nREPEAT 1000000 {\nH 0\n}\n}\n");
    // An empty body still loops.
    assert_over_limit("REPEAT 1000000 {\nREPEAT 1000000 {\n}\n}\n");
    // Comments in a body are stepped over on every iteration.
    let comments = "# c\n".repeat(20);
    assert_over_limit(&format!("REPEAT 1000000 {{\n{comments}}}\n"));
    // Targets count individually.
    let targets = (0..20).map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
    assert_over_limit(&format!("REPEAT 1000000 {{\nM {targets}\n}}\n"));

    parse("REPEAT 1000 {\nREPEAT 1000 {\nH 0\n}\n}\n");
    parse(&format!("REPEAT {MAX_STIM_REPEAT_COUNT} {{\nH 0\n}}"));
    assert_over_limit(&format!("REPEAT {} {{\nH 0\n}}", MAX_STIM_REPEAT_COUNT + 1));
    assert_over_limit("REPEAT 18446744073709551615 {\nH 0\n}");
}

#[test]
fn repeat_nesting_depth_is_bounded() {
    let nested = |depth: usize| {
        format!(
            "{}H 0\n{}",
            "REPEAT 1 {\n".repeat(depth),
            "}\n".repeat(depth)
        )
    };
    parse(&nested(MAX_STIM_REPEAT_DEPTH));
    assert_over_limit(&nested(MAX_STIM_REPEAT_DEPTH + 1));
    assert_over_limit(&nested(100_000));
}

#[test]
fn integer_arguments_are_validated() {
    parse(&format!(
        "OBSERVABLE_INCLUDE({}) rec[-1]",
        MAX_STIM_OBSERVABLES - 1
    ));
    for text in [
        format!("OBSERVABLE_INCLUDE({MAX_STIM_OBSERVABLES}) rec[-1]"),
        "OBSERVABLE_INCLUDE(1e18) rec[-1]".to_string(),
        "OBSERVABLE_INCLUDE(inf) rec[-1]".to_string(),
        "OBSERVABLE_INCLUDE(1.5) rec[-1]".to_string(),
        "OBSERVABLE_INCLUDE(-1) rec[-1]".to_string(),
    ] {
        assert_rejected(&text);
    }
}

#[test]
fn probabilities_are_validated() {
    for text in [
        "X_ERROR(2) 0",
        "Y_ERROR(-0.1) 0",
        "Z_ERROR(nan) 0",
        "DEPOLARIZE1(inf) 0",
        "DEPOLARIZE2(1.5) 0 1",
        "E(1.01) X0",
        "ELSE_CORRELATED_ERROR(-1) X0",
        "PAULI_CHANNEL_1(0.5,0.5,0.5) 0",
        "PAULI_CHANNEL_1(-0.1,0.1,0.1) 0",
    ] {
        assert_rejected(text);
    }
    parse("X_ERROR(0) 0\nX_ERROR(1) 0");
    // Rounds to slightly above 1.
    parse("PAULI_CHANNEL_1(0.1,0.2,0.7) 0");
}

#[test]
fn limits_can_be_raised_and_lowered() {
    let mut limits = StimParseLimits::default();
    assert_eq!(limits, StimParseLimits::new());
    assert_eq!(limits.max_expanded_operations, MAX_STIM_EXPANDED_OPERATIONS);

    limits.max_qubits = 2 * MAX_STIM_QUBITS;
    limits.max_repeat_count = 2 * MAX_STIM_REPEAT_COUNT;
    let big = format!(
        "H {}\nREPEAT {} {{\n}}",
        MAX_STIM_QUBITS + 5,
        MAX_STIM_REPEAT_COUNT + 1
    );
    assert_over_limit(&big);
    let circuit = StimCircuit::from_str_with_limits(&big, &limits).expect("raised limits");
    assert_eq!(circuit.num_qubits, MAX_STIM_QUBITS + 6);

    let mut strict = StimParseLimits::default();
    strict.max_repeat_depth = 1;
    strict.max_expanded_operations = 10;
    assert!(StimCircuit::from_str_with_limits("REPEAT 2 {\nREPEAT 2 {\n}\n}", &strict).is_err());
    assert!(StimCircuit::from_str_with_limits("REPEAT 5 {\nM 0 1\n}", &strict).is_err());
    StimCircuit::from_str_with_limits("REPEAT 4 {\nH 0\n}", &strict).expect("within strict limits");
}

#[test]
fn repeat_blocks_round_trip_through_text() {
    let circuit = parse(
        "# header\nH 0\nREPEAT 2 {\n    REPEAT 3 {\n        CNOT 0 1\n        X_ERROR(0.25) 1\n    }\n    M 1\n    DETECTOR rec[-1]\n}\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
    );
    let text = circuit.to_stim_string();
    let reparsed = parse(&text);
    assert_eq!(reparsed.instructions, circuit.instructions, "{text}");
    assert_eq!(reparsed.num_qubits, circuit.num_qubits);
    assert!(
        text.contains("REPEAT 2 {\n    REPEAT 3 {\n        CNOT 0 1\n"),
        "{text}"
    );
}

#[test]
fn executor_runs_nested_repeats_and_rejects_bad_circuits() {
    // 2 × 3 X gates cancel; 3 X gates flip.
    let even = parse("REPEAT 2 {\nREPEAT 3 {\nX 0\n}\n}\nM 0");
    let odd = parse("REPEAT 3 {\nX 0\n}\nM 0");
    for (circuit, expected) in [(even, false), (odd, true)] {
        let result = StimExecutor::from_circuit(&circuit)
            .execute(&circuit)
            .expect("deterministic circuit");
        assert_eq!(result.measurement_record, vec![expected]);
    }

    // Circuits built in code bypass the parser: the executor must still
    // return errors rather than panic or allocate without bound.
    let mut bad_probability = StimCircuit::new();
    bad_probability.add_instruction(StimInstruction::XError {
        probability: 2.0,
        qubits: vec![0],
    });
    assert!(StimExecutor::from_circuit(&bad_probability)
        .execute(&bad_probability)
        .is_err());

    let mut bad_observable = StimCircuit::new();
    bad_observable.add_instruction(StimInstruction::ObservableInclude {
        observable_index: 1 << 40,
        record_targets: vec![],
    });
    assert!(StimExecutor::from_circuit(&bad_observable)
        .execute(&bad_observable)
        .is_err());
}

#[test]
fn detector_error_models_are_validated() {
    for text in [
        "error(0.1) D18446744073709551615".to_string(),
        "error(0.5) D9223372036854775806".to_string(),
        format!("error(0.5) D{MAX_DEM_DETECTORS}"),
        format!("error(0.5) L{MAX_STIM_OBSERVABLES}"),
        "error(-1) D0".to_string(),
        "error(nan) D0".to_string(),
        "error(1.5) D0".to_string(),
    ] {
        assert!(
            DetectorErrorModel::from_dem_string(&text).is_err(),
            "{text:?} should be rejected"
        );
    }

    let dem = DetectorErrorModel::from_dem_string(&format!(
        "error(1) D0 D{} L{}\nerror(0) D1",
        MAX_DEM_DETECTORS - 1,
        MAX_STIM_OBSERVABLES - 1
    ))
    .expect("indices at the limits");
    assert_eq!(dem.num_detectors, MAX_DEM_DETECTORS);
    let (detectors, observables) = dem.sample();
    assert!(detectors[0] && !detectors[1] && detectors[MAX_DEM_DETECTORS - 1]);
    assert!(observables[MAX_STIM_OBSERVABLES - 1]);

    // Models built in code: invalid probabilities must not panic in sampling.
    let mut built = DetectorErrorModel::new(1, 0);
    for probability in [-1.0, f64::NAN, 2.0] {
        built.errors.push(DEMError {
            probability,
            detector_targets: vec![0],
            observable_targets: vec![],
            source_location: None,
        });
    }
    let (detectors, _) = built.sample();
    // -1 and NaN never fire; 2 is clamped to 1 and always fires.
    assert_eq!(detectors, vec![true]);
}

//! Scalar-graph tests for the generic walks; no tensor library involved.

use std::convert::Infallible;
use tidu::walk::{jvp_walk, ReverseWalk, WalkGraph};

type R<T> = Result<T, Infallible>;

#[derive(Clone, Copy)]
enum Kind {
    Mul,
    Sin,
}

struct Node {
    kind: Kind,
    ins: Vec<usize>,
    outs: Vec<usize>,
}

fn node(kind: Kind, ins: &[usize], out: usize) -> Node {
    Node {
        kind,
        ins: ins.to_vec(),
        outs: vec![out],
    }
}

/// Ids: x=0, z=1 (unconnected), s=2=sin x, y=3=s*x.
fn fixture() -> (Vec<Node>, [f64; 4]) {
    let x = 0.7_f64;
    (
        vec![node(Kind::Sin, &[0], 2), node(Kind::Mul, &[2, 0], 3)],
        [x, 5.0, x.sin(), x.sin() * x],
    )
}

fn graph(ops: &[Node]) -> WalkGraph<'_, usize, Node> {
    WalkGraph {
        inputs: &[0, 1],
        outputs: &[3],
        operations: ops,
        operation_inputs: |n| &n.ins[..],
        operation_outputs: |n| &n.outs[..],
    }
}

fn vjp(ops: &[Node], v: &[f64; 4], seed: f64, active: &[bool; 2]) -> Vec<Option<f64>> {
    let g = graph(ops);
    let mut walk = ReverseWalk::new(&g, active);
    walk.accumulate(3, seed, |a, b| R::Ok(a + b)).unwrap();
    walk.run(
        |op, cot, act| {
            let c = cot[0].unwrap();
            R::Ok(match op.kind {
                Kind::Sin => vec![act[0].then(|| c * v[op.ins[0]].cos())],
                Kind::Mul => vec![
                    act[0].then(|| c * v[op.ins[1]]),
                    act[1].then(|| c * v[op.ins[0]]),
                ],
            })
        },
        |a, b| R::Ok(a + b),
    )
    .unwrap();
    walk.finish(active)
}

#[test]
fn fan_in_contributions_are_added_and_the_seed_is_preserved() {
    let (ops, v) = fixture();
    let x = v[0];
    // d/dx (x sin x) = sin x + x cos x
    let want = x.sin() + x * x.cos();
    for seed in [1.0, -2.5, 0.0] {
        let got = vjp(&ops, &v, seed, &[true, true]);
        assert!((got[0].unwrap() - seed * want).abs() < 1e-14, "seed {seed}");
    }
}

#[test]
fn an_unconnected_input_is_absent_not_zero() {
    let (ops, v) = fixture();
    let got = vjp(&ops, &v, 1.0, &[true, true]);
    assert_eq!(got[1], None);
    // A computed zero stays distinguishable from absent.
    let zero = vjp(&ops, &v, 0.0, &[true, true]);
    assert_eq!(zero[0], Some(0.0));
    assert_eq!(zero[1], None);
}

#[test]
fn an_inactive_input_gets_no_cotangent_and_no_rule_call_when_nothing_is_active() {
    let (ops, v) = fixture();
    let got = vjp(&ops, &v, 1.0, &[false, false]);
    assert_eq!(got, vec![None, None]);
}

#[test]
fn jvp_matches_vjp_by_the_dot_product_identity() {
    let (ops, v) = fixture();
    let g = graph(&ops);
    let (tx, seed) = (0.3, 1.7);
    let out = jvp_walk(
        &g,
        &[true, false],
        |_, _| R::Ok(tx),
        |op, tan, _live| {
            R::Ok(match op.kind {
                Kind::Sin => vec![tan[0].map(|t| t * v[op.ins[0]].cos())],
                Kind::Mul => {
                    let a = tan[0].map(|t| t * v[op.ins[1]]);
                    let b = tan[1].map(|t| t * v[op.ins[0]]);
                    vec![match (a, b) {
                        (Some(a), Some(b)) => Some(a + b),
                        (a, b) => a.or(b),
                    }]
                }
            })
        },
    )
    .unwrap();
    let jvp = out[0].unwrap();
    let jtv = vjp(&ops, &v, seed, &[true, false])[0].unwrap();
    assert!((jvp * seed - jtv * tx).abs() < 1e-14);
}

#[test]
fn jvp_skips_operations_with_only_absent_tangents() {
    let (ops, v) = fixture();
    let g = graph(&ops);
    let mut calls = 0;
    let out = jvp_walk(
        &g,
        &[false, true], // only z is active; it reaches nothing
        |_, _| R::Ok(1.0),
        |_, _, _| {
            calls += 1;
            R::Ok(vec![Some(0.0)])
        },
    )
    .unwrap();
    assert_eq!(calls, 0);
    assert_eq!(out, vec![None]);
    let _ = v;
}

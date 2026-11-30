use std::collections::HashMap;
use std::sync::Arc;

use computegraph::graph::GraphBuilder;
use computegraph::resolve::resolve;
use computegraph::{GraphOperation, LocalValueId, OperationRole, ValueKey, ValueRef};
use tidu::{
    linear_transpose, linearize, ADKey, ADRuleResult, DiffPassId, Primitive, PrimitiveBuilder,
    PrimitiveTransposeInput, PrimitiveValue,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Key {
    User(u64),
    Tangent { of: Box<Key>, pass: DiffPassId },
}

impl ADKey for Key {
    fn tangent_of(&self, pass: DiffPassId) -> Self {
        Self::Tangent {
            of: Box::new(self.clone()),
            pass,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Op {
    Add,
    Probe,
    BadInactive,
    ResidualHelper,
    TangentHelper,
    ResidualOut,
    Split,
}

impl GraphOperation for Op {
    type Operand = f64;
    type Context = ();
    type InputKey = Key;

    fn input_count(&self) -> usize {
        match self {
            Self::Add => 2,
            Self::Probe
            | Self::BadInactive
            | Self::ResidualHelper
            | Self::TangentHelper
            | Self::ResidualOut
            | Self::Split => 1,
        }
    }

    fn output_count(&self) -> usize {
        match self {
            Self::Split => 2,
            _ => 1,
        }
    }
}

#[derive(Default)]
struct SeenTransposeInputs {
    add_inputs: Vec<Vec<PrimitiveTransposeInput<Op>>>,
}

impl Primitive for Op {
    type ADContext = SeenTransposeInputs;

    fn add() -> Self {
        Self::Add
    }

    fn jvp_rule(
        &self,
        builder: &mut impl PrimitiveBuilder<Self>,
        primal_in: &[ValueKey<Self>],
        _primal_out: &[ValueKey<Self>],
        tangent_in: &[Option<LocalValueId>],
        _ctx: &mut Self::ADContext,
    ) -> ADRuleResult<Vec<Option<LocalValueId>>> {
        match self {
            Self::Probe | Self::BadInactive => {
                let Some(dx) = tangent_in[0] else {
                    return Ok(vec![None]);
                };
                if matches!(self, Self::BadInactive) {
                    let leaked = builder.add_primitive(
                        Self::TangentHelper,
                        vec![PrimitiveValue::Local(dx)],
                        OperationRole::Linearized {
                            active_mask: vec![false],
                        },
                    )[0];
                    return Ok(vec![Some(leaked)]);
                }
                let residual = builder.add_primitive(
                    Self::ResidualHelper,
                    vec![PrimitiveValue::External(primal_in[0].clone())],
                    OperationRole::Linearized {
                        active_mask: vec![false],
                    },
                )[0];
                let tangent = builder.add_primitive(
                    Self::TangentHelper,
                    vec![PrimitiveValue::Local(dx)],
                    OperationRole::Linearized {
                        active_mask: vec![true],
                    },
                )[0];
                let mixed = builder.add_primitive(
                    Self::Add,
                    vec![
                        PrimitiveValue::Local(residual),
                        PrimitiveValue::Local(tangent),
                    ],
                    OperationRole::Linearized {
                        active_mask: vec![false, true],
                    },
                )[0];
                Ok(vec![Some(mixed)])
            }
            Self::Split => {
                let Some(dx) = tangent_in[0] else {
                    return Ok(vec![None, None]);
                };
                let active = OperationRole::Linearized {
                    active_mask: vec![true],
                };
                let first = builder.add_primitive(
                    Self::TangentHelper,
                    vec![PrimitiveValue::Local(dx)],
                    active.clone(),
                )[0];
                let second = builder.add_primitive(
                    Self::TangentHelper,
                    vec![PrimitiveValue::Local(dx)],
                    active,
                )[0];
                Ok(vec![Some(first), Some(second)])
            }
            Self::ResidualOut => {
                if tangent_in[0].is_none() {
                    return Ok(vec![None]);
                }
                // A residual-only value (built from the primal, no tangent flow)
                // returned as the requested tangent output.
                let residual = builder.add_primitive(
                    Self::ResidualHelper,
                    vec![PrimitiveValue::External(primal_in[0].clone())],
                    OperationRole::Linearized {
                        active_mask: vec![false],
                    },
                )[0];
                Ok(vec![Some(residual)])
            }
            _ => Ok(vec![tangent_in[0]]),
        }
    }

    fn transpose_rule(
        &self,
        _builder: &mut impl PrimitiveBuilder<Self>,
        cotangent_out: &[Option<LocalValueId>],
        inputs: &[PrimitiveTransposeInput<Self>],
        mode: &OperationRole,
        ctx: &mut Self::ADContext,
    ) -> ADRuleResult<Vec<Option<LocalValueId>>> {
        if matches!(self, Self::Add) {
            ctx.add_inputs.push(inputs.to_vec());
        }
        let Some(ct) = cotangent_out[0] else {
            return Ok(vec![None; self.input_count()]);
        };
        let active_mask = match mode {
            OperationRole::Linearized { active_mask } => active_mask,
            OperationRole::Primary => return Ok(vec![None; self.input_count()]),
        };
        Ok(active_mask
            .iter()
            .map(|active| active.then_some(ct))
            .collect())
    }
}

fn resolved_probe_graph(op: Op) -> (computegraph::resolve::ResolvedView<Op>, ValueKey<Op>, Key) {
    let mut builder = GraphBuilder::<Op>::new();
    let x_key = Key::User(0);
    let x = builder.add_input(x_key.clone());
    let y = builder.add_operation(op, vec![ValueRef::Local(x)], OperationRole::Primary)[0];
    builder.set_outputs(vec![y]);
    let graph = Arc::new(builder.build());
    let y_key = graph.values()[y].key.clone();
    (resolve(vec![graph]), y_key, x_key)
}

#[test]
fn linearize_splits_residual_helpers_out_of_the_linear_graph() {
    let (view, y_key, x_key) = resolved_probe_graph(Op::Probe);
    let mut ctx = SeenTransposeInputs::default();

    let linear = linearize(&view, &[y_key], &[x_key], 0, &mut ctx, &HashMap::new()).unwrap();

    assert!(
        linear
            .residual_graph()
            .operations()
            .iter()
            .any(|node| node.operation == Op::ResidualHelper),
        "residual-only helper should be emitted to the residual graph"
    );
    assert!(
        !linear
            .as_graph()
            .operations()
            .iter()
            .any(|node| node.operation == Op::ResidualHelper),
        "linear graph must not retain residual-only helpers"
    );

    let add = linear
        .as_graph()
        .operations()
        .iter()
        .find(|node| node.operation == Op::Add)
        .expect("linear graph should contain the tangent/residual join");
    assert!(
        matches!(add.inputs[0], ValueRef::External(_)),
        "residual helper should be referenced by key from the linear graph: {:?}",
        add.inputs
    );
    assert!(
        matches!(add.inputs[1], ValueRef::Local(_)),
        "tangent helper should remain local to the linear graph: {:?}",
        add.inputs
    );
}

#[test]
fn linearize_rejects_tangent_flow_in_inactive_positions() {
    let (view, y_key, x_key) = resolved_probe_graph(Op::BadInactive);
    let mut ctx = SeenTransposeInputs::default();

    let err = match linearize(&view, &[y_key], &[x_key], 0, &mut ctx, &HashMap::new()) {
        Ok(_) => panic!("linearize should reject inactive tangent flow"),
        Err(err) => err,
    };

    assert_eq!(err.rule(), tidu::ADRuleKind::Jvp);
    assert!(
        err.to_string().contains("inactive"),
        "linearity violation should mention the inactive tangent operand: {err:?}"
    );
}

#[test]
fn linear_transpose_marks_residual_and_tangent_inputs_distinctly() {
    let (view, y_key, x_key) = resolved_probe_graph(Op::Probe);
    let mut ctx = SeenTransposeInputs::default();
    let linear = linearize(&view, &[y_key], &[x_key], 0, &mut ctx, &HashMap::new()).unwrap();
    let _ = linear_transpose(&linear, &mut ctx).unwrap();

    let add_inputs = ctx
        .add_inputs
        .first()
        .expect("transposed Add rule should have been visited");
    assert!(
        matches!(add_inputs[0], PrimitiveTransposeInput::Residual(_)),
        "inactive residual helper must remain a residual transpose input: {add_inputs:?}"
    );
    assert!(
        matches!(add_inputs[1], PrimitiveTransposeInput::Linear { .. }),
        "active tangent helper must be marked as a linear transpose input: {add_inputs:?}"
    );
}

/// `y = op(a)` where `a` is an input of the graph; `a` is not differentiated
/// directly but aliased to another value through the `aliases` map.
fn aliased_input_graph(op: Op) -> (computegraph::resolve::ResolvedView<Op>, ValueKey<Op>, Key) {
    let mut builder = GraphBuilder::<Op>::new();
    let a_key = Key::User(1);
    let a = builder.add_input(a_key.clone());
    let y = builder.add_operation(op, vec![ValueRef::Local(a)], OperationRole::Primary)[0];
    builder.set_outputs(vec![y]);
    let graph = Arc::new(builder.build());
    let y_key = graph.values()[y].key.clone();
    (resolve(vec![graph]), y_key, a_key)
}

fn has_add(linear: &tidu::LinearizedGraph<Op>) -> bool {
    linear
        .as_graph()
        .operations()
        .iter()
        .any(|node| node.operation == Op::Add)
}

#[test]
fn linearize_carries_the_tangent_through_an_input_alias_to_a_differentiated_input() {
    let (view, y_key, a_key) = aliased_input_graph(Op::Probe);
    let x_key = Key::User(0);
    let aliases = HashMap::from([(a_key, ValueKey::Input(x_key.clone()))]);
    let mut ctx = SeenTransposeInputs::default();

    let linear = linearize(&view, &[y_key], &[x_key], 0, &mut ctx, &aliases).unwrap();

    assert!(
        has_add(&linear),
        "the Probe rule must have run on the tangent that reached `a` through the alias"
    );
}

#[test]
fn linearize_gives_an_absent_tangent_through_an_alias_to_an_unreachable_value() {
    let (view, y_key, a_key) = aliased_input_graph(Op::Probe);
    // The alias target is neither differentiated nor defined by the graph.
    let aliases = HashMap::from([(a_key, ValueKey::Input(Key::User(7)))]);
    let mut ctx = SeenTransposeInputs::default();

    let linear = linearize(&view, &[y_key], &[Key::User(0)], 0, &mut ctx, &aliases).unwrap();

    assert!(
        !has_add(&linear),
        "no tangent reaches `a`, so the rule must not run and nothing is emitted"
    );
    assert!(linear.as_graph().outputs().is_empty());
}

#[test]
fn linearize_rejects_a_residual_value_returned_as_an_active_tangent_output() {
    let (view, y_key, x_key) = resolved_probe_graph(Op::ResidualOut);
    let mut ctx = SeenTransposeInputs::default();

    let err = linearize(&view, &[y_key], &[x_key], 0, &mut ctx, &HashMap::new())
        .err()
        .expect("a residual-only value is not a tangent output");

    // This is the guard in `SplitGraphBuilder::set_linear_primal`, reached as soon as the
    // rule returns; the later "requested tangent output" check in `linearize` is
    // defense in depth that no rule can reach through the public API.
    let message = err.to_string();
    assert!(
        message.contains("returned a residual value as an active tangent output"),
        "unexpected error: {message}"
    );
}

#[test]
fn linearize_gives_a_multi_output_operation_one_tangent_per_output() {
    let mut builder = GraphBuilder::<Op>::new();
    let x_key = Key::User(0);
    let x = builder.add_input(x_key.clone());
    let outs = builder.add_operation(Op::Split, vec![ValueRef::Local(x)], OperationRole::Primary);
    builder.set_outputs(outs.clone());
    let graph = Arc::new(builder.build());
    let out_keys: Vec<_> = outs
        .iter()
        .map(|id| graph.values()[*id].key.clone())
        .collect();
    let view = resolve(vec![graph]);
    let mut ctx = SeenTransposeInputs::default();

    let linear = linearize(&view, &out_keys, &[x_key], 0, &mut ctx, &HashMap::new()).unwrap();

    let tangent_helpers = linear
        .as_graph()
        .operations()
        .iter()
        .filter(|node| node.operation == Op::TangentHelper)
        .count();
    assert_eq!(
        tangent_helpers, 2,
        "the JVP rule runs once and emits one tangent per output"
    );
    assert_eq!(linear.as_graph().outputs().len(), 2);
}

//! Graph walks that decide *in which order a graph is differentiated and which
//! gradients are computed and added* (tenferro-rs#2798, design D6).
//!
//! The walks are generic over the caller's value identity (`Id`), operation
//! type (`Op`) and gradient handle (`G`). They own:
//!
//! - the forward JVP walk and the reverse VJP walk,
//! - activity: forward reachability from the requested inputs and backward
//!   liveness from the outputs,
//! - *absent* versus *numeric zero*: a gradient that was never produced is
//!   `None` and no rule runs for it; a computed zero is `Some(zero)`,
//! - fan-in: several cotangent contributions to one value are merged with a
//!   caller-supplied `add`, so tidu never does arithmetic itself.
//!
//! The caller keeps the derivative formulas, the saved primal values, shapes and
//! dtypes, and the graph representation. A graph is a straight-line list of
//! operations in topological order.
//!
//! # Examples
//!
//! A scalar graph with no tensor library: `y = x * x`, plus an input `z` that
//! does not reach the output.
//!
//! ```
//! use std::convert::Infallible;
//! use tidu::walk::{ReverseWalk, WalkGraph};
//!
//! // value ids: x = 0, z = 1, y = 2
//! struct Mul { lhs: usize, rhs: usize, ins: [usize; 2], outs: [usize; 1] }
//! let ops = [Mul { lhs: 0, rhs: 0, ins: [0, 0], outs: [2] }];
//! let primal = [3.0_f64, 5.0, 9.0];
//! let graph = WalkGraph {
//!     inputs: &[0, 1],
//!     outputs: &[2],
//!     operations: &ops,
//!     operation_inputs: |op: &Mul| &op.ins[..],
//!     operation_outputs: |op: &Mul| &op.outs[..],
//! };
//!
//! let mut walk = ReverseWalk::new(&graph, &[true, true]);
//! // An arbitrary seed is preserved, not replaced by one.
//! walk.accumulate(2, 2.5, |a, b| Ok::<_, Infallible>(a + b))?;
//! walk.run(
//!     |op, cotangent_outputs, _active| {
//!         let c = cotangent_outputs[0].unwrap();
//!         Ok::<_, Infallible>(vec![Some(c * primal[op.rhs]), Some(c * primal[op.lhs])])
//!     },
//!     |a, b| Ok(a + b),
//! )?;
//! let grads = walk.finish(&[true, true]);
//! assert_eq!(grads[0], Some(2.5 * 3.0 * 2.0)); // both contributions of x * x added
//! assert_eq!(grads[1], None); // z is not connected: absent, not zero
//! # Ok::<(), Infallible>(())
//! ```

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

/// A straight-line graph in topological order, described by accessors.
pub struct WalkGraph<'a, Id, Op> {
    /// Graph inputs, in the caller's order.
    pub inputs: &'a [Id],
    /// Graph outputs, in the caller's order.
    pub outputs: &'a [Id],
    /// Operations in topological order.
    pub operations: &'a [Op],
    /// Input value ids of one operation.
    pub operation_inputs: fn(&Op) -> &[Id],
    /// Output value ids of one operation.
    pub operation_outputs: fn(&Op) -> &[Id],
}

impl<Id: Copy + Eq + Hash, Op> WalkGraph<'_, Id, Op> {
    /// Values from which some graph output is reachable (backward liveness).
    pub fn output_liveness(&self) -> HashSet<Id> {
        let mut live: HashSet<Id> = self.outputs.iter().copied().collect();
        for op in self.operations.iter().rev() {
            if (self.operation_outputs)(op)
                .iter()
                .any(|value| live.contains(value))
            {
                live.extend((self.operation_inputs)(op).iter().copied());
            }
        }
        live
    }

    /// Values reachable from the inputs selected by `active_inputs` (forward
    /// activity).
    pub fn input_reachability(&self, active_inputs: &[bool]) -> HashSet<Id> {
        let mut active: HashSet<Id> = self
            .inputs
            .iter()
            .copied()
            .zip(active_inputs.iter().copied())
            .filter(|&(_, is_active)| is_active)
            .map(|(value, _)| value)
            .collect();
        for op in self.operations {
            if (self.operation_inputs)(op)
                .iter()
                .any(|value| active.contains(value))
            {
                active.extend((self.operation_outputs)(op).iter().copied());
            }
        }
        active
    }
}

/// Forward-mode (JVP) walk.
///
/// `seed(i, id)` supplies the tangent of the `i`-th graph input when
/// `active_inputs[i]` is set; other inputs are absent. For each operation whose
/// tangent inputs are not all absent, `rule(op, tangent_inputs, live_outputs)` returns
/// one optional tangent per output; `live_outputs[k]` tells whether output `k`
/// reaches a graph output. An operation with only absent tangent inputs is not
/// passed to `rule`. Returns the optional tangent of each graph output.
///
/// # Errors
///
/// Returns the first error produced by `seed` or `rule`.
pub fn jvp_walk<Id, Op, G, E>(
    graph: &WalkGraph<'_, Id, Op>,
    active_inputs: &[bool],
    mut seed: impl FnMut(usize, Id) -> Result<G, E>,
    mut rule: impl FnMut(&Op, &[Option<G>], &[bool]) -> Result<Vec<Option<G>>, E>,
) -> Result<Vec<Option<G>>, E>
where
    Id: Copy + Eq + Hash,
    G: Copy,
{
    let mut tangents: HashMap<Id, G> = HashMap::new();
    for (index, id) in graph.inputs.iter().copied().enumerate() {
        if active_inputs[index] {
            tangents.insert(id, seed(index, id)?);
        }
    }
    let live = graph.output_liveness();
    for op in graph.operations {
        let tangent_inputs: Vec<Option<G>> = (graph.operation_inputs)(op)
            .iter()
            .map(|value| tangents.get(value).copied())
            .collect();
        if tangent_inputs.iter().all(Option::is_none) {
            continue;
        }
        let live_outputs: Vec<bool> = (graph.operation_outputs)(op)
            .iter()
            .map(|value| live.contains(value))
            .collect();
        let outputs = rule(op, &tangent_inputs, &live_outputs)?;
        for (id, tangent) in (graph.operation_outputs)(op).iter().copied().zip(outputs) {
            if let Some(tangent) = tangent {
                tangents.insert(id, tangent);
            }
        }
    }
    Ok(graph
        .outputs
        .iter()
        .map(|value| tangents.get(value).copied())
        .collect())
}

/// Reverse-mode (VJP) walk with a caller-driven seeding phase.
///
/// Create it, add cotangent seeds with [`ReverseWalk::accumulate`] (a repeated
/// output id is merged like any other fan-in), [`ReverseWalk::run`] the reverse
/// pass, then read the input cotangents with [`ReverseWalk::finish`].
pub struct ReverseWalk<'g, Id, Op, G> {
    graph: &'g WalkGraph<'g, Id, Op>,
    forward_active: HashSet<Id>,
    cotangents: HashMap<Id, G>,
}

impl<'g, Id, Op, G> ReverseWalk<'g, Id, Op, G>
where
    Id: Copy + Eq + Hash,
    G: Copy,
{
    /// Start a reverse walk differentiating with respect to `active_inputs`.
    pub fn new(graph: &'g WalkGraph<'g, Id, Op>, active_inputs: &[bool]) -> Self {
        Self {
            graph,
            forward_active: graph.input_reachability(active_inputs),
            cotangents: HashMap::new(),
        }
    }

    /// Add one cotangent contribution to `id`, merging with `add` when `id`
    /// already has one.
    ///
    /// # Errors
    ///
    /// Returns the error of `add`.
    pub fn accumulate<E>(
        &mut self,
        id: Id,
        cotangent: G,
        mut add: impl FnMut(G, G) -> Result<G, E>,
    ) -> Result<(), E> {
        let combined = match self.cotangents.get(&id).copied() {
            Some(existing) => add(existing, cotangent)?,
            None => cotangent,
        };
        self.cotangents.insert(id, combined);
        Ok(())
    }

    /// Run the reverse pass.
    ///
    /// Operations without a cotangent on any output, or with no input reachable
    /// from the requested inputs, are skipped. Otherwise
    /// `rule(op, cotangent_outputs, active_inputs)` returns one optional
    /// cotangent per operation input; present ones are merged with `add`.
    ///
    /// # Errors
    ///
    /// Returns the first error produced by `rule` or `add`.
    pub fn run<E>(
        &mut self,
        mut rule: impl FnMut(&Op, &[Option<G>], &[bool]) -> Result<Vec<Option<G>>, E>,
        mut add: impl FnMut(G, G) -> Result<G, E>,
    ) -> Result<(), E> {
        let graph = self.graph;
        for op in graph.operations.iter().rev() {
            let cotangent_outputs: Vec<Option<G>> = (graph.operation_outputs)(op)
                .iter()
                .map(|value| self.cotangents.get(value).copied())
                .collect();
            if cotangent_outputs.iter().all(Option::is_none) {
                continue;
            }
            let active_operation_inputs: Vec<bool> = (graph.operation_inputs)(op)
                .iter()
                .map(|value| self.forward_active.contains(value))
                .collect();
            if active_operation_inputs.iter().all(|active| !active) {
                continue;
            }
            let cotangent_inputs = rule(op, &cotangent_outputs, &active_operation_inputs)?;
            for (id, cotangent) in (graph.operation_inputs)(op)
                .iter()
                .copied()
                .zip(cotangent_inputs)
            {
                if let Some(cotangent) = cotangent {
                    self.accumulate(id, cotangent, &mut add)?;
                }
            }
        }
        Ok(())
    }

    /// The cotangent of each graph input: present only for inputs selected by
    /// `active_inputs` that the reverse pass reached, absent otherwise.
    pub fn finish(self, active_inputs: &[bool]) -> Vec<Option<G>> {
        self.graph
            .inputs
            .iter()
            .enumerate()
            .map(|(index, id)| {
                if active_inputs[index] {
                    self.cotangents.get(id).copied()
                } else {
                    None
                }
            })
            .collect()
    }
}

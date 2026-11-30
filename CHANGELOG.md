# Changelog

## 0.3.0

**Version note.** `main` carried `version = "0.1.0"` while `0.2.0` was already on
crates.io: `0.2.0` was cut from the `release/tidu-0.2.0` branch and its version bump was
never merged back, so the manifest went *backwards*. A pin such as `=0.1.0` therefore
named a release that predates the code. This release restores forward motion: `main` now
carries the version that was last published plus one. Bump `main` itself at every release.

### Added

- **`tidu::walk`: generic JVP/VJP traversal** (tidu-rs#54, from tenferro-rs#2798). You
  keep your own graph, value ids, operations and gradient type; tidu owns the order of
  differentiation and the bookkeeping that every AD user otherwise rewrites:
  - a *forward walk* (`walk::jvp_walk`) that pushes tangents through a straight-line graph;
  - a *reverse walk* (`walk::ReverseWalk`) with caller-driven seeding: you accumulate any
    cotangent into any output (not only a fixed `1`) and an arbitrary seed is preserved;
  - *activity*: forward reachability from the requested inputs and backward liveness from
    the outputs, so no rule runs for work that cannot reach a result;
  - *absent versus zero*: a gradient that was never produced is `None` and no rule runs
    for it, while a computed zero is `Some(zero)`; an input unconnected to the output
    reports "absent", not a misleading zero;
  - *fan-in merging*: several cotangent contributions to one value are combined with an
    `add` you supply, so tidu never does tensor arithmetic itself.

  A consumer gains the traversal, activity and merge logic without adopting tidu's
  `Primitive`/graph types; `WalkGraph` describes your graph by accessors. See the module docs for a scalar example with no tensor library.
- `eager::try_forward`, `ForwardExecutor`, `ForwardTangentInput`: eager forward-mode
  trace walker (#42).
- `PrimitiveTransposeInput` (public): linear-transpose inputs are now classified as
  residual or linear, with accessors `key`, `primal` and `as_residual_value` (#45).
- Linearized graphs are split into residual and linear parts (`LinearizedGraph::residual_graph`,
  `into_graphs`) (#45).

### Changed

- AD rule failures are canonical `ADRuleError` values across linearize, transpose and
  eager paths (#33). (Already present in `0.2.0`.)
- Default dev/test profiles no longer emit debug info (#46).
- The `computegraph` dependency resolves from crates.io (`0.1.0`) instead of a pinned git
  revision; the crate is verified to build and pass its tests against the published
  `computegraph 0.1.0`.
- README archive notice updated: the repository is superseded by `tenferro-ad` for
  tenferro's own use, but `tidu` is still published, and `0.3.0` exists because
  `tenferro-ad` needs `tidu::walk`.

### Packaging

- `rust-version` is `1.65`, as published in `0.2.0`. `main` had drifted to `1.56` (#41), but
  the code uses `let ... else` (stable since 1.65) and does not compile on 1.56; `1.65.0` was
  verified to build the library. It is not lowered.
- The published package no longer ships CI config, agent rules (`AGENTS.md`, `CLAUDE.md`),
  `scripts/`, `coverage-thresholds.json`, `docs/superpowers/` design plans, `.codegraph/`, or
  the three `tests/__pycache__/*.pyc` files that `0.2.0` shipped by mistake.

### Docs and tests

- Documentation overhaul: architecture diagrams, tutorials, graph construction and
  `Primitive` signatures (#34-#37). Added the `gradient_two_inputs` example.
- Unit tests moved out of `src` files; coverage script excludes test-only modules; the
  `scripts/tests` suite now runs in CI (#50, #51, #53).

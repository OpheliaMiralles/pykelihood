# Project principles

Pykelihood is migrating to structural models with explicit parameter state.
Prefer a small, coherent API and a useful migration path over complete historical
compatibility. Public usage appears limited, but zero users has not been established.

## Architecture

- Keep model structure separate from fitted values. Fitting returns a result
  containing the model, physical parameter state, and optimizer diagnostics.
  It must preserve model structure, parameter identity, and caller-owned inputs.
- Share parameters by node identity. Discover them through graph traversal.
  Keep optimizer transforms and vector layout out of distribution implementations.
- Make free parameters, fixed literals, and initial values explicit. Document
  changes to these meanings when migrating an existing API.
- Use pointwise `log_prob` as the common distribution scoring contract. Density,
  CDF, quantile, and sampling operations belong to the capabilities that need them.
  New core inference should work without requiring sampling.
- Leave room for JAX differentiation and optimizers. Let the model's array
  operations carry the likelihood through reduction. Keep conversions to NumPy
  and Python scalars at boundaries that require them, such as SciPy.
- Preserve statistical conventions deliberately, especially the GEV shape sign.
  Reuse SciPy adapters and existing expression and effect implementations.

## Release boundaries

- Target 0.5.0 as the migration release from master. A separate 0.4 patch release
  is optional and should have a demonstrated benefit.
- Before 0.5.0, settle the new core contracts and document one representative
  workflow from model construction through fitting, inspection, and inference.
  Introduce the new API through explicit imports while retaining the legacy
  paths needed for the transition.
- Do not require the entire old distribution catalog or every planned feature
  to ship 0.5.0. Select features by the workflows they enable.
- Target 0.6.0 for switching the remaining public defaults and removing the
  substantial legacy engine and adapters. Remove each adapter after its supported
  callers have migrated and its replacement has shipped in 0.5.x.
- Give users one published migration release, a short guide, and a stated removal
  target. Roughly four to eight weeks of feedback is a planning estimate, not a
  release gate. Cheap aliases may remain if they preserve the same meaning.

## Compatibility

- Keep existing bridges while fitting, profiling, or plotting still depends on
  them. Identify those callers before deleting or extending a bridge.
- Keep new inference independent of legacy fitting and reconstruction methods.
  Shared transitional parameter classes do not justify adding new dependencies
  on the legacy API.
- Freeze legacy functionality during migration. Add compatibility behavior only
  for a demonstrated workflow, a necessary internal caller, or a correctness fix.
- Avoid dispatch that silently changes fitting return types or free versus fixed
  parameter semantics. Prefer an explicit migration example.
- Do not describe the current legacy paths as fully compatible with 0.4.1.
  Record known differences, including fitting entry points and return types.

## Changes and review

- Use milestones for release scope. Use draft status for work that is not ready
  for review. A PR can be reviewable without belonging to the next release.
- Make each PR solve one concrete problem. Follow callers, exports, tests, and
  documentation through the change. Reuse existing code before adding machinery.
- Record unrelated findings in the local, gitignored `REVIEW_NOTES.md` at the
  repository root. Consult it when planning follow-ups and before release.
- Separate release bookkeeping and unrelated cleanup from architectural changes.
  Update the version and release date when finalizing the release.
- Review stacked PRs against their immediate base. Distinguish readiness to merge
  into master from readiness to publish an API.
- Treat unmerged PR boundaries and ordering as provisional. Move, split, or combine
  changes when that makes the first published API simpler. Do not retain a known
  intermediate design merely because its correction is later in the stack.
- State whether a PR belongs before 0.5.0, during 0.5.x, or before or after 0.6.0.
  Bring known core contract corrections forward before their first public release.
- Test meaningful behavior, including shared parameters, fixed values, transforms,
  broadcasting, invalid states, optimizer failures, and preservation of inputs.
  Use analytic results or deterministic data where practical. Do not change data,
  loosen assertions, or skip a failure just to make a PR pass.
- Report checks actually performed and unresolved limitations. Keep functional
  defects separate from optional features and stylistic preferences.

## Code and writing conventions

Follow the merged refactor PRs starting with #70. Use #70 for expressions and
graph traversal, #72 for parameter state and layout, and #75 for effects.
Check the formatting and lint settings in `pyproject.toml` and the pre-commit
hooks, including the Ruff pin in #83.

- Use Ruff formatting and its import ordering. Keep the existing module structure
  and avoid formatting unrelated code.
- Follow the surrounding annotations. Use built-in generics, `collections.abc`
  interfaces, `numpy as np`, and `numpy.typing as npt`. Respect the supported
  Python versions and use `typing_extensions` where necessary.
- Use explicit graph interfaces and small helpers with clear responsibilities.
  Add abstractions only when the current change needs them.
- Write short docstrings describing behavior. Explain surprising choices in
  comments without repeating the implementation.
- Write tests as ordinary `test_...` functions with descriptive names. Use
  `assert_allclose` or `pytest.approx` for numerical comparisons.
- Give commits and PRs short, concrete titles such as "Introduce effects as
  generalized kernels". Describe the problem, resulting behavior, and relevant
  validation in concise prose. Omit conversational history and obsolete plans.
- Distinguish tested behavior from intended behavior. Explain numerical limits
  and user-visible changes plainly.

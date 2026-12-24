# spforge repository instructions

spforge provides sports-prediction feature generation, ratings, stateful
transformers, cross-validation, scoring, and sklearn-compatible pipelines for
pandas and Polars through Narwhals.

## What an agent may change (owner's rule, 2026-10-19)

Agents do not decide how ratings or features behave. Every change to spforge
is exactly one of:

1. **A tunable addition.** A new mechanism is a parameter whose default
   reproduces the current output exactly (off). A rating uses it only when its
   configuration turns it on and its tuning search includes it, a staged
   candidate shows better held-out predictive accuracy than without it, and it
   is released through the orchestrator's release process.
2. **A correctness fix:** the old behaviour was a defect for every
   configuration (wrong result, crash, leak, broken contract, or a formula
   that contradicts its own documented meaning), so every rating wants the
   fix. If any configuration could reasonably prefer the old behaviour, it is
   a modelling choice and therefore a tunable addition (1). The commit
   message names it as one and carries the evidence (the defect shown on a
   failing case or real data). A fix that changes any configuration's output
   still lands as a per-configuration switch whose default reproduces
   today's output exactly, like a tunable addition (human rule, 2026-11-13:
   "a release changes only its own unit; rebuilding everything is a last
   resort"). Each rating adopts it by turning the switch on in its own
   release, judged on its own metric, so a version bump never moves every
   rating at once. Once every rating has adopted it, the default may flip and
   the old path be deleted, in a release whose output is unchanged. A fix
   that changes no output (crash, leak, pure reparameterisation) needs no
   switch.

   Example: centering fitted context terms (fc67f26). With an intercept it is
   a pure reparameterisation (identical predictions); without one, an
   uncentered term also moved the level that belongs to the rating, which no
   rating wants. Counter-example: the expectation posterior (below) set a
   shrinkage strength, a modelling choice that hurt some ratings, so it could
   only ever have been a default-off parameter.

Anything else that changes what an existing configuration outputs is illegal:
no new default-on behaviour, no hard-wired formula or constant applied to
every rating, no change made to pass a calibration or other diagnostic check.
Checks are guardrails; held-out predictive accuracy is the bar. When unsure,
it is a tunable addition with the default off.

2026-10-19: the expectation posterior (499dca3), built to make one NBA rating
pass a calibration gate, was on by default for every rating publishing
`player_expected_performance`, untuned and never accuracy-tested. It changed
five served NBA/WNBA models on their next refit, over-shrank defensive fouls
and put steals 7% low.

## Repository invariants

- Preserve chronological ordering and prediction-time validity; prevent future
  information from leaking into features, folds, or scores.
- Preserve pandas and Polars support through the existing Narwhals boundaries.
- Keep sklearn-compatible public interfaces and export public classes and enums
  from the owning module's `__init__.py`.
- Fitted state saved by a released spforge keeps working and loads to the
  state a fresh fit of its configuration holds (a monorepo equivalence check
  compares exactly that). A constructor parameter added after a release is
  supplied on load by `RestoresInitParameters` (`spforge/saved_state.py`,
  inherited by every feature generator, rating and pipeline,
  `StartRatingGenerator` and `PerformancePredictor`)
  with its signature default; nothing is constructed on load. Never write a
  `setdefault` for one; an `__init__` that stores a default in another form
  declares it in `_saved_state_defaults` (`FromDefault`, `Derived`). A class's own `__setstate__` keeps only
  what is not a constructor default (fitted or derived attributes, renamed
  fields, explicit refusals of obsolete state) and ends with
  `super().__setstate__`. `tests/test_saved_state_compatibility.py` enforces
  both on the recorded cases below.
- What released spforge computes is recorded and replayed
  (`spforge/release_record.py`, `release_record.pkl`, installed with the
  package): per case, the object a release fitted, pickled by that release,
  and the rows its fit computed and it served. Every push to main replays it
  (`test_the_last_release_computes_what_it_did`): each recorded object must
  load and serve the same rows, and a fresh fit must compute them. The
  monorepo judges a pin move by running the *old* pin's installed copy on the
  new code, with every line it ran traced: a pin whose replay is identical
  and whose changed lines the replay ran (or that only an option new to it
  turns on) changes no model and blocks nothing. A recorded case is never
  re-recorded (`--record` refuses a changed one), so a change to what a
  recorded configuration computes is only ever a switch whose default
  reproduces it. Adding such an option needs no step here. A new stateful
  class or a configuration the monorepo relies on adds a case to `CASES` and
  records it (`python -m spforge.release_record --record`, committed with
  it); code no case runs is judged by the monorepo file by file, so a case
  for it is what keeps its harmless changes from widening a release.
- `FeatureGenerator.fit_transform` and `future_transform` are shared lifecycle
  entry points. Implement `_fit_transform` and `_transform_future` instead;
  do not bypass the templates by directly invoking their private hooks.
- Future inference reads persisted fitted state only. Fitting or reconstructing
  history during future inference is forbidden. Latest-state queries must be
  strictly after the fitted history cutoff, not equal to it. Persist the state
  after consuming the final observed event, not its shifted training feature.
- Future inference equals history: for every rating and feature generator,
  fit over history then `future_transform` over the held-out last date equals
  `fit_transform` over the whole history on those rows.
  `tests/test_future_history_parity.py` enforces it on synthetic hard cases
  (an empty start population, a stored never-updated entity, entities first
  seen in the future). A change to rating or feature state or to new-entity
  starts keeps it passing, and a new state-changing option or generator is
  covered by adding a case to its `CASES`, not by a new test.
- A fit recovers known answers: `tests/ratings/test_fit_known_answer.py` fits
  every term of production-shaped ratings (log and linear target, split and
  unsplit, weighted MSE, binomial and Poisson, precision update) from a neutral seed on
  synthetic data with known effects. Each term must reach its effect, and the
  fitted generator must publish the loss the fit reported. db5c5cd left every
  fitted term at 0.0 with no test failing; this catches that in under a
  second. A change to the coefficient fit, its replay or the compiled predictor
  keeps it passing, and a new loss, target family or fitted-term kind adds a
  case to its `CASES`, not a new test.
- Empirical-history generators must prove persisted next-event feature parity,
  same-event label invariance, and read-only repeated/reordered future calls;
  shape/schema tests alone are insufficient.
- Fail explicitly on broken contracts. Do not introduce silent fallbacks.
- Prefer capability protocols over concrete implementation-type checks. When a
  protocol requires named properties, check those documented properties rather
  than coupling consumers to a particular class.
- Add comments only where the logic is genuinely non-obvious.

## Workflow and verification

- Preserve unrelated work in the checkout. Create or switch branches only when
  the user asks for a commit, PR, or isolated branch workflow.
- Run the focused tests of what you change while developing. Local hooks
  hold only checks that take seconds (ruff, vulture); no test suite runs on
  `git push`, since numba compiles its kernels again in every fresh worktree.
  The full suite runs on the exact commit a monorepo pin moves to (its Spot
  run, `pinned-spforge-suite`; a failure refuses the ship). GitHub Actions
  jobs do not start, so CI is no gate. Never run the full suite locally.
- Try an unverified change as an unchecked dev build first; run the full
  checks only on the version you keep. Any spforge change whose effect on a
  model is not yet shown starts as a dev build: `scripts/dev_build.sh NAME`
  publishes HEAD plus your uncommitted changes to `origin dev/NAME` in seconds
  (a plumbing commit and a hook-free `dev/*` push; CI ignores `dev/*`) and
  prints the commit. Try it in a monorepo staged run with
  `deploy/aws/candidate.py run PIPELINE --spforge dev/NAME ...`, or let that
  command publish your worktree itself with `--spforge PATH` (works on any
  base, even one older than this script). No monorepo pin commit; the
  monorepo's update-spforge skill has the full route. A dev build never
  becomes a release: monorepo main refuses a pin that is not on spforge main,
  and promotion refuses a run that installed one. Once a dev-build run has
  shown the change is good, push it to main the checked way (version
  bump, saved-state record) and pin that release. When it leads nowhere, remove it with
  `~/bin/agent_cleanup dev-build --repo ~/code/player-performance-ratings NAME`
  (it keeps a bundle as evidence); never delete `dev/*` by hand.
- Base a dev build on the commit the monorepo pins
  (`sports-predictions-orchestrator/pyproject.toml` `[tool.uv.sources]`) when
  the run must isolate your change; a dev build off main also carries every
  unreleased main commit since that pin.
- When the user requests a PR version bump, increment the patch version relative
  to `origin/main` in both `pyproject.toml` and the local spforge entry in
  `uv.lock`.
- Do not commit IDE settings, caches, bytecode, or temporary agent files.

Module-level `AGENTS.md` files contain only the extra invariants for their
directories and override this file where they are more specific.

## Ownership

spforge is the owner's library (its GitHub repository is public), primarily
used by sports-predictions-orchestrator. It has no external stability contract:
agents may refactor, delete dead code and break its APIs freely, migrating
orchestrator callers in the same change, as long as every existing
configuration's output stays identical unless the change is a correctness fix
("What an agent may change" above). Keep this test suite passing.

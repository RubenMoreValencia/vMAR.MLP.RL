# Formal RL extension candidate — vMAR.MLP C23/R

**Status:** reusable candidate staged for review; **not merged**, not tagged,
not yet a released vMAR.MLP ABI or an installed R package API.

## Mathematical boundaries

The base invariant is a *frozen* one-step Q-learning target:

`y = r + gamma*(1-terminated)*max_allowed_a Q_target(next_observation,a)`.

The `truncated` flag records a stopping limit, but it does not replace the
`terminated` indicator in the Bellman bootstrap rule. The MLP's established
mean-square loss averages across every output coordinate: replacing only
the selected action output scales its gradient by `1/action_count` relative
to an unscaled selected-action MSE. Targets, replay samples, masks and target
model remain constant within an integration step.

`t` = phenomenon time, `k` = interaction number, `tau` = optimizer time.
Replay is stored experience; vMAR neural memory is a different dynamical
state and is never silently constructed from replay. Evaluation never
collects experience or updates network weights.

## Candidate C23 API scope and mapping

The currently compiled **consumer** code uses `g11r_rl_*` names. A future
versioned public interface must be reviewed before renaming or installation.

| General operator | Current C23 location | R mathematical counterpart |
| --- | --- | --- |
| Transition contract | `include/g11r/rl.h` | `g11r_rl_transitions` |
| Bellman target builder | `src/rl.c` | `g11r_rl_bellman_targets` |
| Full-output MLP target builder | `src/rl.c` | `g11r_rl_mlp_targets` |
| Epsilon-greedy policy and local RNG | `src/rl.c` | `g11r_rl_select_action`, `g11r_rl_seed` |
| Replay buffer with owned observations | `src/rl_episode.c` | `g11r_rl_replay` |
| Environment callbacks, episodes and trace | `src/rl_episode.c` | `g11r_rl_episode` |
| Frozen-target differential update | `adapters/rl_mlp.c` | `g11r_rl_step` |
| Target synchronization and training trace | `adapters/rl_mlp.c` | `g11r_rl_train_epoch` |

This is a reusable library **candidate**, with applications supplied through
environment callbacks. Reservoir/factory model physics and action rewards
live solely under `src/rl_dynamic_study.c` and `R/rl_dynamic_study.R`.
For reviewable CMake use, the standalone project exports build-tree aliases
`g11r::rl` and, when the optional neural adapter is enabled,
`g11r::rl_mlp`. These are *not* installed `vmar::mlp` symbols.

## Publication decisions required before merge

1. Review ownership/ABI: decide between `vmar_mlp_rl_*` as an opt-in
   component of vMAR.MLP or a separately versioned `vMAR.MLP.RL` extension.
   **Recommended now:** opt-in, separately targetable library so no existing
   `vmar::mlp` ABI or dependency graph is altered.
2. Document buffer lengths, ownership, dimensions, action masks, invalid
   actions, `terminated`/`truncated`, and status conventions for every new
   public function. The `g11r_rl_replay` ring is not thread-safe.
3. Verify model architecture compatibility before copying parameters, not
   merely input/output dimensions and total parameter count; include
   activation compatibility and explicit network-clone/serialization
   contracts. The present example uses matching known architectures.
4. Add comprehensive R `roxygen2` documentation, `NAMESPACE` exports,
   `man/*.Rd` and `testthat` fixtures when moving R functions into a package.
   Scripts under `R/` in the present consumer are not a released package.
5. Add CTest and R-C23 fixtures covering the full training trace; preserve
   independent initial parameters, fixed RNG semantics and explicit
   `1/action_count` MSE scale.
6. Enforce build hygiene: no accidental duplicate symbol definitions or
   `add_subdirectory()` recursion when examples are nested in `vMAR.MLP`.
   Support standalone source build and package installation mode.
7. Review license, C23 compiler support (including AppleClang 17), shared
   library symbol visibility, Python/R FFI wrapper semantics, versioning,
   `CITATION.cff`, README and changelog before public release.

## Scientific promotion criterion

A correct RL operator and a successful toy chain are **necessary** but not
sufficient evidence of general application benefit. Preserve negative
results from the reservoir/factory evaluation: lower TD error or successful
training is not guaranteed to yield a better policy. Avoid claiming a
general optimal policy, cross-regime generalization or an advantage of
vMAR neural memory or feedback control when those mechanisms were not
activated in the RL study.

Future `vMAR.ML` consumes immutable trajectory schemas optionally; the RL
extension does not call the meta-learning library and must not introduce
cyclic dependencies.

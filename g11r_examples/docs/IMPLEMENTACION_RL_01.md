# G1.1-RL / initial reinforcement-learning implementation

**Status:** working consumer prototype, NOT a released vMAR.MLP API and NOT a
scientific demonstration of general policy superiority.

## Scope implemented in C23 and R

- Explicit transitions `(observation, action, reward, next_observation,
  terminated, truncated)`; C actions begin at 0, R at 1.
- Frozen one-step Q-learning target `r + gamma * max Q_target(next)` for
  nonterminal transitions, including time-truncated episodes.
- Optional next-action masks, deterministic lowest-index tie resolution.
- Reproducible epsilon-greedy selection using Park-Miller 16807 RNG, with
  separate caller-owned generator state (not the simulator RNG).
- Full-width targets from a frozen online prediction snapshot: only the
  chosen action's Q coordinate is replaced. Original vMAR.MLP output-averaged
  MSE retains its `1 / action_count` gradient scaling.
- Optional C23 adapter calling `vmar_mlp_predict()` and `vmar_mlp_step()`;
  R consumer adapter invoking the corresponding vMAR.MLP R functions.
  The target network is not updated during RK4; synchronization schedules
  are intentionally external.

## C23 / Lion sequence

```sh
cd "/Users/rubenmorevalencia/Desktop/vMAR_Proyecto/g11r_examples"
cmake -S . -B build-rl -DCMAKE_BUILD_TYPE=Debug
cmake --build build-rl
ctest --test-dir build-rl --output-on-failure
```

For the optional neural adapter, with vMAR.MLP in the sibling directory:

```sh
cmake -S . -B build-rl-neural -DCMAKE_BUILD_TYPE=Debug \
  -DG11R_ENABLE_VMAR_MLP_ADAPTER=ON \
  -DG11R_VMAR_MLP_SOURCE_DIR="$(pwd)/../vMAR.MLP"
cmake --build build-rl-neural
ctest --test-dir build-rl-neural -R g11r_rl --output-on-failure
```

When installed inside `vMAR.MLP/examples/g11r`, adjust
`G11R_VMAR_MLP_SOURCE_DIR` to the actual absolute vMAR.MLP root. Avoid
recursive `add_subdirectory()` from the outer vMAR.MLP CMake project.

## RStudio independent oracle sequence

```r
setwd("/Users/rubenmorevalencia/Desktop/vMAR_Proyecto/g11r_examples")
source("R/test_rl.R")
source("R/generate_rl_parity.R")
```

Then rerun the **C23 build configuration** so CMake discovers the optional
`reference/g11r_rl_parity.csv` and executes the 12-coordinate comparison:

```sh
cmake -S . -B build-rl -DCMAKE_BUILD_TYPE=Debug
cmake --build build-rl
ctest --test-dir build-rl -R g11r_rl --output-on-failure -V
```

## Scientific and functional boundaries

1. One-step Bellman target construction and one network update **do not yet
   constitute a full DQN agent**: a rollout loop, replay, target-network
   synchronization, evaluation protocol and learning curves remain future
   implementation work.
2. A fixed target network is a required input, not automatically synchronized.
3. The R reference must be executed on a system with installed vMAR.MLP and
   vMAR.Core to exercise the optional neural step; its pure mathematical
   tests require base R only.
4. Two clocks and the environment index remain separate: physical time,
   differential integration time and interaction counter. Replay and neural
   dynamic memory are different quantities.
5. C23 and R have distinct index conventions, and callers must explicitly
   translate R action index `a` into C action index `a - 1`.
6. Do not add any of the prototype symbols to the production vMAR.MLP ABI
   before confirming API ownership, status conventions, complete input
   validation and R/C parity in the authoritative repository.

## Verification recorded for this delivery

On the present Linux executor, the C23 **pure contract** and the **MLP
adapter integration contract** passed when compiled with a C23-capable C
compiler and linked against the supplied C23 source snapshot. The compiler
was invoked manually because CMake and Rscript are absent. The R oracle and
the 12-coordinate R-C23 comparison remain pending execution in RStudio and
Lion; their success is not claimed.

# G1.1-RL02 — episodes, replay, differential learning and frozen evaluation

**Status:** functional consumer implementation in C23 and R. The C23
integration was compiled and executed against the supplied vMAR/vMAR.MLP C23
snapshot. R and cross-language RL02 trajectory validation require execution
in the investigator's RStudio/Lion environment. This document does not
authorize promotion of prototype symbols to the vMAR.MLP public API.

## Contracts and architectural responsibilities

| Responsibility | Location | Contract |
| --- | --- | --- |
| Bellman targets / epsilon-greedy | `src/rl.c`, `R/rl.R` | Pure action/target operators, unchanged vMAR.MLP |
| Episode simulation | `src/rl_episode.c`, `R/rl_workflow.R` | Reset, step, max steps, terminal vs truncated |
| Experience replay | `g11r_rl_replay` and R `g11r_rl_replay()` | FIFO owned copies, separate from neuron memory |
| Differential training | `adapters/rl_mlp.c`, `R/rl_workflow.R` | Frozen target during RK4, existing `vmar_mlp_step` |
| Target network synchronization | `g11r_rl_sync_target` / explicit `target <- online` | Only between updates, period 15 |
| Evaluation | `g11r_rl_run_episode` / `g11r_rl_episode` | No model update, no replay writes |
| Learning observables | `g11r_rl_learning_trace` / R `training_trace` | Epoch, optimizer time, TD RMSE, MSE, theta norm, sync |
| Parameter coordinates | `--parameters` / R `parameter_trajectory` | All weights and biases at every completed update |

**State and clocks:** the toy chain has three physical positions, with
one-hot observation and actions `wait` and `advance`. Each episode has at
most six *environment interactions*, distinct from the optimizer time
`tau`. An episode transition has reward `-0.1` until a terminal reward of
`+1` on reaching position 2. The gamma discount is `0.9`.

The replay population is collected **before training** using an explicit
deterministic exploratory policy for 12 episodes. Replay stores 42
transitions, independent of vMAR's mathematical neural memory. The training
schedule is 360 RK4 steps of `dt=0.1`, `eta=3.0`; the target network is
copied from the online model every 15 steps. A fixed sample population,
full-batch targets and a frozen target model are used for reproducibility.

## C23 / Lion

Place `g11r_examples` alongside `vMAR.MLP`, then execute in Terminal:

```sh
cmake -S . -B build-rl-neural -DCMAKE_BUILD_TYPE=Debug \
  -DG11R_ENABLE_VMAR_MLP_ADAPTER=ON \
  -DG11R_VMAR_MLP_SOURCE_DIR="$(pwd)/../vMAR.MLP"
cmake --build build-rl-neural
ctest --test-dir build-rl-neural -R g11r_rl --output-on-failure
./build-rl-neural/g11r_rl_study
```

The summary reports `fixed`, `one_step_reference` and `learned` policies.
Generate immutable C23 learning traces for independent R comparison:

```sh
mkdir -p reference
./build-rl-neural/g11r_rl_study --trace > reference/g11r_rl02_c23_trace.csv
./build-rl-neural/g11r_rl_study --parameters > reference/g11r_rl02_c23_parameters.csv
```

## RStudio

For an R source-based consumer, first install or load the existing
`vMAR.Core` and `vMAR.MLP` R packages. With `g11r_examples` as the working
directory:

```r
source("R/test_rl.R")
source("R/test_rl_workflow.R")
source("R/test_rl02_parity.R")
```

`test_rl_workflow.R` runs all 360 updates if both packages are available;
otherwise it reports SKIP for the neural test. `test_rl02_parity.R`
requires the previously generated C23 trace CSV; when the parameter CSV is
also present, it checks *all* parameter coordinates. Numeric deviations
larger than `1e-7` are rejected. Indexing is one-based in R, zero-based in C.

## Present observed C23 result

| Policy | Steps | Undiscounted total reward | Terminal |
| --- | ---: | ---: | --- |
| Fixed (always wait) | 6 | -0.60 | No (truncated) |
| Reference (always advance) | 2 | 0.90 | Yes |
| Learned (frozen network) | 2 | 0.90 | Yes |

The final pre-update TD RMSE is approximately `6.75e-9` for the 360th
optimizer step. The observed utility is a property of this deterministic
three-position chain only. The baseline is not a proof of global optimality,
and this evaluation is **not** held out across distinct environment regimes.

## Scientific limits and next incorporation criterion

- This is an offline, full-batch fitted-Q prototype with a periodic target
  network, not a general DQN/replay sampling framework or general online RL.
- Fixed target copies and MLP output-averaged MSE are deliberate numerical
  conventions; changing either requires renewed parity tests.
- Simulated episode reward, TD error, optimizer loss and parameter dynamics
  are measured separately. Neural memory is not reimplemented here.
- C replay storage owns the observation vectors. R replay stores copied
  lists. Both are separate from the differentiable state of vMAR.
- Before adding an API to vMAR.MLP, validate RL02 numerical parity on the
  authoritative current C23 and R builds; then review ABI, input validation,
  documentation, status conventions and applicability to arbitrary environments.
- Subsequent scientific evaluation may compare environments and seeds, and
  explicitly test memory/control ablations **only** where warranted.

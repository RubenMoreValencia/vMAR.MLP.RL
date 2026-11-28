# G1.1-R: five reproducible C23/R consumer scenarios and initial RL consumer

**Initial reinforcement-learning extension:** see
`docs/IMPLEMENTACION_RL_01.md`. Includes pure Bellman/Q-target and
epsilon-greedy contracts in C23 and R plus an optional adapter to the
existing differential trainer. This prototype is **not** the public
vMAR.MLP API and is **not** a complete DQN agent.

**Episode/training/evaluation workflow (RL02):** see
`docs/IMPLEMENTACION_RL_02.md`. Provides a bounded replay buffer,
environment callbacks, episodic traces, differential fitted-Q updates,
controlled target synchronization, and a frozen learned-policy comparison
on a delayed-reward deterministic chain. C23 `g11r_rl_study --trace` and
`--parameters` emit full learning and parameter trajectories for the
independent RStudio oracle `R/test_rl02_parity.R`.

**Reusable extension and dynamic evaluation:** see
`docs/EXTENSION_RL_PUBLICACION.md` and `docs/EVALUACION_DINAMICA_RL.md`.
The reservoir/factory consumers preserve both positive and negative policy
outcomes; their C23 study executable is `g11r_rl_dynamic_study`, with the
independent R reference in `R/test_rl_dynamic_study.R`.

**Publication/continuity dossier:** see `docs/G11R_CIERRE_FORMAL.md`,
`docs/PUBLICACION_VMAR_MLP.md`, `docs/ESPECIFICACION_RL_PRELIMINAR.md` and
`docs/CLASIFICACION_ML_HISTORICA.md`. These records preserve the reviewed
recovery scope and prepare future RL and vMAR.ML development without claiming
that those new algorithms are already implemented.

These are **examples**, not extensions of vMAR/vMAR.Core/vMAR.MLP public APIs.
They deliberately contain no reimplementation of the vMAR integrator, neural
training, memory or feedback control. A policy callback is the explicit
integration point with `vmar_mlp_predict` (or the G1.1-R action evaluator).

## Scope

| Scenario | State coordinates | Actions (0, 1, 2) | Objective |
| --- | --- | --- | --- |
| explorer | position, energy, hazard | wait, move 1, move 2 | progress vs energy/risk |
| reservoir | storage, demand, inflow | release 0, 1.5, 3 | demand coverage vs storage target |
| regime_detection | signal, smoothed signal, regime | negative, abstain, positive | correct regime decisions |
| factory | stock, demand, deficit | produce 0, 2, 4 | shortage and holding costs |
| rescue | progress, energy, urgency | wait, advance 1, advance 2 | rescue progress vs risk |

The processes are **deterministic illustrative simulations** with discrete
phenomenon time `k`. They are not empirical models or mathematical evidence
that neural learning is superior. Training time, memory state, and phenomenon
time must remain distinct when supplying a learned policy.

## macOS / Lion (C23)

In Terminal, enter the folder `g11r_examples` and run:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
./build/g11r_five_examples
```

The executable emits CSV: `scenario,policy,steps,total_reward,terminal,final_state0`.
The reference policy is a one-step greedy *comparator*, never described as
optimal over the full horizon or trained by a network.

## RStudio (R)

Open `g11r_examples` as the working directory, then:

```r
source("R/g11r_examples.R")
source("R/test_examples.R")
resultados <- g11r_run()
print(resultados)
```

## Neural adapter contract

At each state, the caller constructs the input vector expected by its selected
vMAR.MLP model, predicts one score for each available action, and returns the
argmax action (0-based in C, also 0-based in this R reference). There is no
automatic neural training in these examples: compare learned and fixed
policies only **after** independently training a model with declared labels,
split, initial conditions, and loss.

The environment owns transitions, rewards, termination and reporting; the
neural library owns its MLP and training. No API/ABI changes are required.

An optional **actual C23 model adapter** is supplied at
`adapters/mlp_policy.c`. Once vMAR and vMAR.MLP are installed as CMake packages,
build with `-DG11R_ENABLE_VMAR_MLP_ADAPTER=ON` and the appropriate
`-DCMAKE_PREFIX_PATH=/path/to/install`. The adapter invokes the real
`vmar_mlp_predict` API, requires model widths 4→3, and rejects invalid scores.
It does not label untrained model output as an acquired policy.

Alternatively, **without installing** vMAR.MLP, if the directories are
siblings (`vMAR`, `vMAR.MLP`, and `g11r_examples`), use:

```sh
cmake -S . -B build-neural -DCMAKE_BUILD_TYPE=Debug \
  -DG11R_ENABLE_VMAR_MLP_ADAPTER=ON \
  -DG11R_VMAR_MLP_SOURCE_DIR="$(pwd)/../vMAR.MLP"
cmake --build build-neural --target g11r_neural_study
./build-neural/g11r_neural_study
```

This reuses the existing `vMAR.MLP` target and its sibling `vMAR` source.
Do not paste `/path/to/install` literally; it is a documentation placeholder.

The optional CMake configuration also builds `g11r_neural_study`, which trains
five independent 4→12→3 models using existing `vmar_mlp_step` on immediate
reward targets. The study reports training loss, held-out value RMSE, held-out
action agreement and episode rewards. It is **supervised reward regression**,
not sequential reinforcement learning.

To verify the ten existing scenario-policy summaries across R and C23, run:

```r
source("R/generate_parity.R")
```

Then **reconfigure** CMake after generating the fixture:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
```

This is simulation parity, not trained neural parameter parity.

## Training parity: independent R mathematical oracle

The five-scenario training correspondence is a deliberately small contract
(three RK4 steps per scenario), independent from the 80-step applied study.
It compares the training inputs and labels, initial gradient, every checkpoint
parameter, MSE, and three model predictions. The C23 generator provides
initial parameters directly to R so independent pseudo-random algorithms do
not create a false difference. The R script **independently** computes
forward/backpropagation and RK4 only inside its test oracle; it does not
replace the vMAR.MLP package or implement a second public training engine.

From the `g11r_examples` folder in macOS Terminal, using the existing sibling
`vMAR.MLP` source project:

```sh
cmake -S . -B build-neural -DCMAKE_BUILD_TYPE=Debug \
  -DG11R_ENABLE_VMAR_MLP_ADAPTER=ON \
  -DG11R_VMAR_MLP_SOURCE_DIR="$(pwd)/../vMAR.MLP"
cmake --build build-neural --target g11r_train_parity_fixture
mkdir -p reference
./build-neural/g11r_train_parity_fixture > reference/g11r_training_c23.csv
```

Then, in RStudio with the same working directory:

```r
source("R/test_train_parity.R")
```

Expected summary if the contracts agree:
`G1.1-R independent neural R-C23 oracle: 2465 coordinates, ... 0 failures`.
The parser uses a fixed absolute tolerance of `2e-10`. A non-zero result
must be investigated, not reclassified as PASS by relaxing that threshold.

See `docs/CONTRATO_PARIDAD_ENTRENAMIENTO.md` for the mathematical definitions,
scientific limitations, and outstanding verification against the R package API.

## Scientific limitations

1. No stochastic replications or confidence intervals: fixed synthetic dynamics.
2. The one-step reference may be worse over a full episode than another policy.
3. The regime example currently uses the exogenous regime for scoring, not for
   the policy input at inference; a real temporal model must avoid leakage.
4. These examples verify a shared simulation contract. They do **not** certify
   R-C23 parity of the G1.1-R neural operators; that is a separate, previously
   reported 68-coordinate fixture for the user's newer vMAR.MLP tree.
5. Before publication as a validated learned-policy collection, verify the
   neural adapter in the newer installed version, extend independent scenarios,
   and report generalization metrics across multiple seeds.

See `docs/RESULTADOS_NEURONALES_C23.md` for measured preliminary neural
results, limitations, and the precise remaining R/0.1.3 parity work.

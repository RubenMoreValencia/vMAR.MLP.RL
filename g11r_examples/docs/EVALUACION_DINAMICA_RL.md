# Representative RL evaluation: reservoir and factory

Two existing G1.1-R dynamic environments are used as **independent
consumers**, with no changes to vMAR, vMAR.Core or vMAR.MLP internals.

## Controlled protocol

| Parameter | Value |
| --- | --- |
| Cases | reservoir, factory |
| Observation | 3 physical state coordinates divided by 12, plus `(time mod 12)/12` |
| Actions | three original scenario actions |
| Experience generation | 8 independent environment resets with seeded random action policy |
| Experience memory | 96 transitions per scenario, FIFO replay capacity 256 |
| Optimization | 100 differential RK4 steps; `dt=0.07`, `eta=1.0` |
| Discount and frozen target | `gamma=0.8`, target sync every 10 steps |
| Evaluation | 12-step frozen policy, no replay writes or model updates |
| Holdout initial conditions | reservoir storage 4.5; factory stock 2; phenomenon time 1 |
| Baselines | existing fixed action-1 policy and independent one-step greedy comparator |

The holdout perturbation changes initial condition and clock but not the
underlying deterministic environment equations. It tests a limited form of
state transfer, **not** generalization to independently estimated regimes or
datasets. The one-step comparator is not claimed to be globally optimal.

## Observed C23 results (compiled from supplied source snapshot)

| Scenario | Fixed reward | One-step reward | Learned reward | Final TD RMSE |
| --- | ---: | ---: | ---: | ---: |
| reservoir | -9.36 | -10.84 | -9.36 | 1.091053 |
| factory | -19.20 | -8.40 | -24.80 | 2.768938 |

Both cases completed the prescribed RL training and evaluation procedures.
The learned reservoir policy tied the fixed policy and outperformed the
one-step comparator, but the learned factory policy was **worse than both**.
This does not undermine the RL mathematical parity; it identifies limits
of the training configuration and state representation.

The study uses a linear `4 -> 3` MLP to make the resource cost small. It does
not compare architecture choices, because the present objective is a
representative check of functional behavior. Larger architecture searches,
memory/control ablations and detailed sensitivity studies are **not**
authorized by this result alone.

## Lion / C23 execution

From `g11r_examples`, alongside the existing `vMAR.MLP` C23 source tree:

```sh
cmake -S . -B build-rl-neural -DCMAKE_BUILD_TYPE=Debug \
  -DG11R_ENABLE_VMAR_MLP_ADAPTER=ON \
  -DG11R_VMAR_MLP_SOURCE_DIR="$(pwd)/../vMAR.MLP"
cmake --build build-rl-neural
ctest --test-dir build-rl-neural -R g11r_rl --output-on-failure
./build-rl-neural/g11r_rl_dynamic_study
mkdir -p reference
./build-rl-neural/g11r_rl_dynamic_study > reference/g11r_rl_dynamic_c23.csv
```

## RStudio independent comparison

With `vMAR.Core` and `vMAR.MLP` installed/loaded and working directory
set to `g11r_examples`:

```r
source("R/test_rl_dynamic_study.R")
```

This R consumer runs both learning schedules independently and checks all
five numeric output metrics against the C23 CSV if it is available.
**The R execution and dynamic-environment parity are pending validation by
the investigator**; the C23 values above are observed, not predicted R
results.

## Interpretation for DSNeuralRNAS

The general library should expose mathematical building blocks, traces,
policy evaluation and network training, not application-specific dynamics.
For future meta-learning, both positive and negative training/evaluation
traces provide valuable observations for regime identification and
selection of policies of learning. Do not infer meta-learning capability
from this RL experiment alone.

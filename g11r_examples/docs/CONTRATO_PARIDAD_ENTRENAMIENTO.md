# G1.1-R — Training mathematical correspondence contract

## Purpose and scope

This is a single controlled numerical test for all five existing decision and
dynamic-system consumers, **not** a new training mechanism or research hito.
All numerical training is performed through the existing C23
`vmar_mlp_step`, `vmar_mlp_loss_gradient`, and `vmar_mlp_predict` functions.
The independent R implementation exists only as a mathematical testing oracle.

## Precisely matched conditions

- Network architecture: 4 inputs, 12 tanh hidden units, 3 identity outputs.
- Parameter order for each layer: row-major weights, then biases.
- Inputs: 3 phenomenon state variables divided by 12, and the phenomenon
  time phase `(k %% 12)/12`. This is neither optimizer time nor neural memory.
- Targets: immediate simulated reward for each action, divided by 12.
- Samples: 12 sequential fixed-policy states, restarting on terminal events.
  Each model uses the same set of samples for all three steps.
- Loss: `mean((prediction - target)^2)` across 12 samples × 3 outputs.
- Gradient: exact analytic derivative of that mean-square loss.
- Dynamic parameter field: `dtheta/dt = -2 * gradient(theta)`.
- Integrator: classical fixed-step RK4, step = 0.1, three accepted steps.
- Initial weights: C23 `vmar_mlp_create(..., seed = 42 + case_index)`;
  C23 exports the exact initial parameter vector to R. This avoids silently
  assuming the same pseudorandom generator in two languages.

The compared numeric coordinates per scenario are: 48 inputs, 36 targets,
99 initial gradients, 1 initial loss, 297 updated parameters, 3 updated
losses, and 9 predictions; total **493 per scenario, 2465 overall**. The
fixture also contains 99 initial parameter coordinates per scenario as input.

## Scientific decisions

1. Only **three** integration steps are compared here because this test is
   intended to establish the mathematical operator contract. The 80-step
   applied study already runs in C23; expanding an independent R loop to 80
   steps adds cost without being a necessary first parity test.
2. These are supervised immediate-reward values, not a Bellman Q-function,
   temporal-difference learning, policy gradients, or general reinforcement
   learning. No advantage in long-term returns is assumed.
3. The environment dynamics and rewards are consumer-level. No changes to
   vMAR/vMAR.Core/vMAR.MLP libraries or public ABI are introduced.
4. The test verifies numerical equivalence to **a separate R mathematical
   oracle**, not necessarily the internal implementation of the installed
   `vMAR.MLP` R package. A future package-level check requires mapping to
   its exact approved API, with no unverified function names invented here.
5. The shared small data sequence is an integration fixture, not an
   independent generalization test. The historical five-case study reports
   mixed reward outcomes and cannot justify universal superiority.
6. The regressor receives only state available before the evaluated action;
   later outcomes are target labels, not inputs to the policy. Exogenous
   changes of regime require separate holdout designs before claiming
   forecasting or decision robustness.

## Verification gate

The test is **implemented but not yet verified in RStudio**. To approve its
result, retain the C23-generated CSV, complete the R oracle with zero failures
within the predeclared absolute tolerance `2e-10`, and record the maximum
coordinate error. Do not treat compilation or prior simulation parity as proof
of this new neural training correspondence.

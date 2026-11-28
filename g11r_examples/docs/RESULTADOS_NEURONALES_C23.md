# G1.1-R — Five independent C23 supervised neural examples

## Implementation and execution evidence

The study `src/neural_study.c` was compiled in an isolated Linux container
against the **attached historical vMAR 0.1.16 / vMAR.MLP 0.1.2 source snapshot**.
It was compiled with `-std=c2x -O2 -Wall -Wextra -Werror -pedantic`, using the
original `vmar_mlp_step` and `vmar_mlp_predict`, and completed with exit 0.
This does not certify the user's later vMAR.MLP 0.1.3 recovery build; that
integration remains to be checked in Lion.

Five independently initialized 4–12–3 tanh/identity MLP models were trained
for 80 RK4 parameter steps on 240 synthetic time-state examples each. Separate
generated streams supplied 80 evaluation samples per scenario. The training
target was the immediate reward of every action, scaled by 1/12. The input
contained three state coordinates scaled by 1/12 plus a time-phase feature.

| Scenario | Train loss (scaled) | Test value RMSE (reward units) | Test action agreement | Fixed episode | Learned episode | Greedy reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| explorer | 0.003375 | 0.672153 | 76.25% | 8.00 | 4.20 | 7.40 |
| reservoir | 0.005744 | 0.915529 | 75.00% | -7.20 | -7.20 | -8.52 |
| regime_detection | 0.004398 | 0.794603 | 58.75% | -2.40 | 2.00 | 12.00 |
| factory | 0.029095 | 2.219427 | 43.75% | -15.60 | -15.60 | -8.20 |
| rescue | 0.001988 | 0.526630 | 73.75% | 9.60 | 6.80 | 10.00 |

## Scientific reading

- A lower supervised training loss does not imply better cumulative episode
  decisions: the explorer and rescue learned policies are worse than fixed.
- A positive temporal-regime example does not prove general improvement.
- The one-step comparator is not a globally optimal policy.
- Generated training and testing streams are separate but can share states;
  this is preliminary predictive evaluation, not a full generalization test.
- The training procedure fits immediate action rewards, not long-horizon
  value functions, temporal-difference targets or policy-gradient updates.
- Regime signals and exogenous variables require a careful availability
  contract when forecasting future events. Time phase is phenomenon time,
  not training integration time or neural memory.

## Remaining verification

1. Run the optional neural executable against vMAR.MLP 0.1.3 in Lion.
2. Generate R scenario parity fixture and run its CTest.
3. Map the neural training contract to the **current** vMAR.MLP R API (do not
   invent a wrapper), then compare the trained outputs using approved initial
   weights, integrator, step sizes and loss convention.
4. For scientific generalization, construct truly independent regimes and
   exogenous perturbations, then repeat with uncertainty reporting.

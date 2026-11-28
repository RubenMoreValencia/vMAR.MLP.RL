# RL extension for vMAR.MLP — normative proposal for review

**Status:** Proposed specification, not approved API or implemented algorithm.
**Scope:** compatible contracts in C23 and R; retain vMAR/vMAR.Core.

## 1. Mathematics

An environment transition is `e_k=(o_k, a_k, r_(k+1), o_(k+1),
terminated, truncated, metadata)`. Observations `o` may differ from the
complete phenomenon state `s`. The distinction is explicit.

The return for a finite episode is

`G_k = sum_{j=0}^{T-k-1} gamma^j * r_(k+j+1)`, with `0 <= gamma <= 1`.

For one-step Q-learning with a *frozen* target model:

`y_k = r_(k+1) + gamma*(1-terminated_k)*max_a Q_target(o_(k+1),a)`.

An artificial rollout limit (`truncated`) does **not** automatically zero the
bootstrap term. If the next observation is unavailable, the caller must
declare and document its target convention.

The neural learning objective is a mean over sampled transitions:

`L(theta; B, theta_target) = mean_{e in B}
  (Q_theta(o_e,a_e) - stop_gradient(y_e))^2`.

For the first implementation with existing MLP outputs of width `n_actions`,
construct a full target matrix by copying **current predictions** and
replacing only the selected action coordinate with `y_e`. That representation
is suitable for the existing multi-output MSE, but its gradient magnitude is
scaled by the total output width; this is **not** numerically identical to an
unscaled selected-action squared-error loss. Either adopt and document the
scaled loss, or supply a formally approved masked-loss extension. Do not
silently conflate the two.

During each vMAR integration step, freeze all target values, experience batch,
target parameters, action masks and loss scaling. Otherwise the continuous
vector field changes within RK4 stages and breaks the approved contract.

## 2. Proposed interfaces (not public declarations yet)

| Contract | C23 concept | R counterpart | Required semantics |
| --- | --- | --- | --- |
| Transition | struct with owned/borrowed buffers | validated list/data.frame | observation, action, reward, next observation, terminated, truncated |
| Environment | reset/step callbacks + context | reset/step functions | seeded reproducibility, availability of observations |
| RL targets | batch target builder | mathematical reference | horizon, discount, stop-gradient, terminal handling |
| Policy | argmax, epsilon-greedy | same selection rule | action masks, tie-breaking, controlled RNG |
| Replay | optional experience buffer | equivalent data frame/list | capacity, sampling and chronology separate from neural memory |
| RL trace | typed records | data.frame | TD error, returns, loss, gradient, parameters, control interventions |
| Evaluation | frozen model and policy | independent consumer | no training updates, held-out conditions |

The API must specify index conventions (C zero-based, R mapping), ownership,
finite inputs, dimensions, invalid action handling, status codes and ABI version.

## 3. Three explicitly separated times

1. `t`: physical or simulated phenomenon time.
2. `tau`: continuous vMAR optimizer-integration time.
3. `k`: discrete agent/environment interaction counter.

Neural memory is an additional dynamical state; replay history is a data
structure. Neither may be inferred from the other.

## 4. Minimal implementation order

1. Fix the contract for transitions, seeded environment and termination.
2. Reference tabular TD(0)/Q-learning on a tiny deterministic environment;
   validate Bellman targets manually and in R.
3. Implement pure target construction and epsilon-greedy selection in R and
   C23; run numerical parity tests.
4. Compose target construction with existing vMAR.MLP training; assess the
   selected-output MSE scaling and a frozen target network.
5. Evaluate frozen learned policies against fixed and one-step references on
   held-out episodes, with action masks and complete traces.
6. Only then study memory and feedback control contributions (base, memory,
   control, combined) when a scientifically justified effect question exists.

Do not prematurely implement PPO, SAC, DDPG, continuous actions, general
partially observable RL or distributional RL in this recovery scope.

## 5. Scientific acceptance gates

- R and C23 have identical target values and action-selection decisions on
  deterministic fixtures; document tolerances and tie-breaking.
- `terminated` vs `truncated` behavior has separate tests.
- Reward and transition variables are available **at their declared times**;
  no future signal leaks into policy observation.
- Numerical gradients match the approved loss scaling; changing targets
  inside an RK4 stage is forbidden.
- RL is demonstrated by reward-to-future-value learning, not merely by a
  trained immediate reward regressor.
- Generalization is evaluated with new trajectories/regimes rather than
  assuming distinct pseudorandom seeds produce disjoint states.
- Documentation explicitly separates mechanism operation from scientific
  benefit and reports negative outcomes.

## 6. Compatibility with future vMAR.ML

Expose a read-only training-trace schema with semantic metric identifiers:
loss kind (supervised/TD), norm of gradient, parameter velocity, accepted and
rejected integration proposals, control action, memory norm, performance
measure and separate time coordinates. vMAR.ML consumes such traces without
RL-specific dependency or reverse calls into the RL algorithm.

**Architecture decision:** vMAR.ML depends on vMAR/vMAR.MLP and accepts RL
traces through an optional adapter. RL **does not** depend on vMAR.ML.

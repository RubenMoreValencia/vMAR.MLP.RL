# Functional and mathematical API contracts

Scope: optional **vMAR.MLP.RL**, not a replacement for vMAR or vMAR.MLP.

| Mathematical/functional family | C23 | R | Python |
| --- | --- | --- | --- |
| Bellman terminal/truncated target and masks | `vmar_mlp_rl_bellman_targets` | `vmar_mlp_rl_targets` | `NativeLibrary.bellman_targets` |
| Full vector targets, update selected action | `vmar_mlp_rl_full_targets` | `vmar_mlp_rl_full_targets` | `NativeLibrary.full_targets` |
| Seeded epsilon-greedy policy | `vmar_mlp_rl_action` | `vmar_mlp_rl_action` | `RNG.action` |
| Configurable MLP inference and parameters | `vmar::mlp`/FFI | `vMAR.MLP` dependency | `Network.predict`, `parameters`, `copy` |
| MLP loss and gradient | `vmar::mlp`/FFI | `vMAR.MLP` dependency | `Network.loss_gradient` |
| Neural Euler/RK4 differential update | `vmar::mlp`/FFI | `vMAR.MLP` dependency | `Network.supervised_step` |
| Frozen-target RL batch update | `vmar_mlp_rl_train_batch`/FFI | R RL training function | `Network.train_batch` |
| Target-network synchronization | C23 adapter/FFI | RL training orchestration | `Network.sync_from`, `FittedQAgent` |
| Experience replay, distinct from neural memory | `g11r_rl_*` experimental consumer API | `R/episodes.R` | `ReplayBuffer` |
| Episode transitions, termination/truncation | `g11r_rl_*` consumer | `R/episodes.R` | `run_episode`, `Transition` |
| Immutable evaluation (no training) | C23 consumer | R consumer | `run_episode(..., replay=None)` |
| Loss/TD/parameter learning traces | C23 consumer study | R consumer study | `FittedQAgent.trace`, `parameter_trajectory` |
| Five dynamic scenarios and reference policies | C23 `simulation.c` | G1.1-R consumers | `Scenario`, `run_episode` |

**Boundary:** the Python API completely covers the *distribution's RL
functional families* but is not a Python binding for every unrelated internal
function, neuronal memory mechanism, controller, or integrator in vMAR.

## Equations and semantics

For transition \((s,a,r,s',d,\tau)\), termination \(d\) overrides
bootstrapping; truncation \(\tau\) is a finite-horizon limit that may
bootstrap:

\[
y=r+\gamma(1-d)\max_{a'\in A(s')}Q_{\theta^-}(s',a').
\]

The corresponding supervised target vector is unchanged except at the
observed action \(a\): \(T_j=Q_\theta(s,j)\) if \(j\neq a\), and \(T_a=y\).
An empty admissible-action mask is invalid for a bootstrapped transition;
terminal transitions do not require a successor value.

Differential learning follows \(d\theta/dt=-\eta\nabla_\theta L\)
using the existing vMAR/MLP native Euler or RK4 mechanism. The target
network \(\theta^-\) is **frozen** during an optimizer step; synchronization
occurs only on the configured epoch boundary. Episode steps, optimizer time,
and neuronal dynamic memory are conceptually different variables.

Indices: C23/Python actions are **0-based**; R actions are **1-based**.
Python network architecture and activation functions must match exactly
before copying target parameters. ABI `vmar_mlp_rl_ffi_version()` currently
returns **1**. Runtime functions validate vector lengths via the Python
wrapper; raw C pointer lengths are the caller's responsibility.

**Known limits:** empirical performance can regress (factory study),
the Python policy executor does not autonomously explore during frozen
evaluation, and C23 consumer episode/replay callbacks have not yet been
promoted into a stable public ABI.

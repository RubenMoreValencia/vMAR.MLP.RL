# Historical ML.DSNeuralRNAS classification for a future vMAR.ML

**Status:** initial architectural classification, not a completed C23 port.
**Sources:** `ML.DSNeuralRNAS/R/*.R` in the attached historical project, and
book *Meta-Aprendizaje por Dinámica DSNeuralRNAS*, especially chapters 11–16.

## Core scientific identity

The historical proposal treats learning trajectories as second-order dynamical
objects. For each learned variable, it observes loss, gradient, parameter
velocity, energy, regimes and boundaries. A **learned dynamical base** groups
these trajectories and supports coupling, patterns, comparison and regulation.

This is broader than hyperparameter tuning, imitation, RL or MAML. RL is one
possible data source for the future vMAR.ML and must remain optional.

## Recovery decisions

| Historical module | Decision | Target | Reason |
| --- | --- | --- | --- |
| `ml_unidad_variable.R` | Formalize/adapt | vMAR.ML | General learning unit, not necessarily one measured variable |
| `ml_componentes_dinamicos.R` | Recover selected descriptors | vMAR.ML | Trajectory descriptors from generic trace records |
| `ml_regimenes_aprendizaje.R` | Reuse/compose first | vMAR + vMAR.ML | Avoid duplicating existing regime mechanisms |
| `ml_fronteras_correccion.R` | Adapt | vMAR.ML | Typed, causal, online boundary events |
| `ml_control_dinamico.R` | Reuse/compose + specialize | vMAR/vMAR.ML | Distinguish generic actuator from chosen policy |
| `ml_entrenamiento_adaptativo.R` | Reexpress, do not copy | vMAR.MLP + vMAR.ML | Historical discrete Euler-style updates differ from RK4 integration |
| `ml_evaluacion_politicas_control.R` | Recover | vMAR.ML | Independent comparisons; metrics configurable |
| `ml_meta_control.R` | Recover as comparison layer | vMAR.ML | Compare candidate policies; do not label as learned meta-policy |
| `ml_optimizacion_meta_control.R` | Keep optional consumer first | vMAR.ML examples | Weighted grids/rankings are study-specific, not a universal core criterion |
| `ml_base_dinamica_aprendida.R` | Formalize | vMAR.ML | Typed collection of comparable learning trajectories |
| `ml_ecosistema_dinamico_aprendido.R` | Recover selectively | vMAR.ML analytics | Multi-trajectory relationships under compatible scales |
| `ml_comunidades_patrones.R` | Keep analytics/consumer | vMAR.ML examples | Clustering method and interpretation are context-sensitive |
| Graph/report/save functions | Keep out of C23 core | R/Python consumers | Presentation and export concerns, not mathematical kernel |

## Minimum future vMAR.ML contracts

1. **Learning unit:** identifier, observed phenomenon/learned object,
   architecture/solver specification, loss semantics, input availability,
   trace reference, evaluation task and configuration metadata.
2. **Learning trajectory:** recorded parameter state or summary, loss type,
   gradient, parameter speed, memory/control diagnostics and distinct times.
3. **Learned dynamical base:** collection of learning units and trajectories
   with explicit normalization and comparability conditions.
4. **Boundary/regime:** online classifier with thresholds and intervention
   timestamp, not a hindsight label used causally in training.
5. **Meta-control policy:** input learning state, controlled parameter/action,
   admissible range, update cadence, reset semantics and safety bounds.
6. **Meta-evaluation:** frozen configs, independent evaluation tasks, metrics,
   reproducible seeds, parameter-cost accounting and documented ranking rules.

## Mathematical compatibility warning

The historical `ml_aprender_variable_adaptativa()` initializes a local 1-hidden
layer R network and updates weights with `W <- W - eta_current*gradient`.
It also applies boundary policies before updating `eta_current`. A direct
copy into vMAR.ML would duplicate vMAR.MLP neural learning and potentially
change the approved numerical contract. Instead, meta-control should regulate
the existing vMAR.MLP integration through documented input/solver controls.

## Sequence for eventual implementation

1. Compare current vMAR/vMAR.MLP trace, regime and controller API to the
   selected historical interfaces, recording exact field mappings.
2. Establish general learning-unit and trajectory schemas in R, then validate
   numeric C23 counterparts with independent parity fixtures.
3. Build learned dynamical base and controlled boundary/eta interfaces.
4. Recover empirical comparison of control policies and independent meta-
   evaluation. Avoid exhaustive configuration grids unless needed for evidence.
5. Only if justified, investigate learned meta-policies and transfer between
   tasks; do not treat grid search as proof of meta-generalization.

# vMAR.MLP.RL change history

## 0.0.1 — GitHub distribution candidate, not a stable release

- C23 optional static RL library and versioned shared C ABI for Python.
- R package with mathematical contracts, episodic/replay orchestration,
  differential neural learning, roxygen2 documentation, and testthat.
- Python consumer exposing Bellman targets, masks, policies, configurable
  MLP inference/loss/gradients, native Euler/RK4 training, frozen target
  updates, episodes, replay, traces, and all five validated scenarios.
- Deterministic C23/R correspondence demonstrated in previously reported
  RL and G1.1-R scientific fixtures. Local Python-to-C23 behavioral tests.
- Explicitly preserved negative generalization: factory learned reward
  **-24.80**, fixed **-19.20**, reference **-8.40**. Reservoir learned
  **-9.36**, equal to fixed; reference **-10.84**.
- No demonstration of universal RL improvement, robustness to regime
  change, or advantage of neural memory/control.

This version is for **review and replication**, not an ABI-stable release.

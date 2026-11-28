# vMAR.MLP.RL 0.0.1 (review candidate)

- Add validated one-step frozen Bellman targets with separate `terminated`
  and `truncated` semantics.
- Add output-width-aware target construction compatible with the existing
  vMAR.MLP mean squared error.
- Add local reproducible epsilon-greedy action selection.
- Add bounded experience replay and read-only policy evaluation episodes.
- Add an adapter to the established differential Euler/RK4 training API.
- Preserve target-network configuration and learning trajectories as
  explicit caller-owned responsibilities.
- Experimental evidence is mixed: the factory learned policy did not match
  fixed or one-step references in the representative scenario.

This is not a stable release. R CMD check and public C23-R numerical parity
must be performed in the investigator's authoritative installation.

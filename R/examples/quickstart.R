# Run from the installed vMAR.MLP.RL package and its vMAR.MLP dependency.
# R action indices are one-based. No global random seed is modified.
library(vMAR.MLP.RL)

observations <- matrix(c(0, 1), ncol = 1)
experiences <- vmar_mlp_rl_transitions(
  observations = observations,
  actions = c(1L, 2L),
  rewards = c(1, 2),
  next_observations = matrix(c(1, NA_real_), ncol = 1),
  terminated = c(FALSE, TRUE),
  truncated = c(FALSE, FALSE)
)

online_values <- matrix(c(0, 0, 0, 0), nrow = 2, ncol = 2)
target_values <- matrix(c(3, 0, 4, 0), nrow = 2, ncol = 2)
targets <- vmar_mlp_rl_targets(
  experiences, online_values, target_values, gamma = 0.5
)
stopifnot(is.list(targets), length(targets$bellman) == 2L)
print(targets)

state <- vmar_mlp_rl_seed(42)
decision <- vmar_mlp_rl_action(c(0.5, 0.8), epsilon = 0, state = state)
print(decision)

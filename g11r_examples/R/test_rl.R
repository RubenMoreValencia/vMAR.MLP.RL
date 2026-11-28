# Execute from g11r_examples: source("R/test_rl.R")
source("R/rl.R")

obs <- matrix(c(0, 0, 1, 1), ncol = 1)
next_obs <- matrix(c(1, NA, 0, 0), ncol = 1)
trans <- g11r_rl_transitions(obs, c(1, 2, 2, 1),
                             c(1, 2, -1, 5), next_obs,
                             c(FALSE, TRUE, FALSE, FALSE),
                             c(FALSE, FALSE, TRUE, FALSE))
next_q <- matrix(c(3, 9, 0, 0, -2, 4, -7, 5), ncol = 2, byrow = TRUE)
mask <- matrix(c(TRUE, FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE),
               ncol = 2, byrow = TRUE)
y <- g11r_rl_bellman_targets(trans, next_q, 0.5, mask)
stopifnot(isTRUE(all.equal(y, c(2.5, 2, 1, 7.5), tolerance = 1e-13)))
q <- matrix(seq(0.1, 0.8, by = 0.1), ncol = 2, byrow = TRUE)
full <- g11r_rl_mlp_targets(trans, q, y)
stopifnot(isTRUE(all.equal(as.vector(t(full)),
                           c(2.5, 0.2, 0.3, 2, 0.5, 1, 7.5, 0.8),
                           tolerance = 1e-13)))
draw <- g11r_rl_select_action(c(9, 9, -1), 0, g11r_rl_seed(42),
                              c(TRUE, TRUE, FALSE))
stopifnot(draw$action == 1L)
draw2 <- g11r_rl_select_action(c(9, 9, -1), 1, draw$state,
                               c(TRUE, TRUE, FALSE))
stopifnot(draw2$action %in% c(1L, 2L))

failed <- try(g11r_rl_bellman_targets(trans, next_q, 1.1, mask), silent = TRUE)
stopifnot(inherits(failed, "try-error"))

cat("G1.1-RL R contracts: PASS (Bellman, terminal, truncated, masks, MLP, RNG)\n")

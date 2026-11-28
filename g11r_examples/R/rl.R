# G1.1-RL independent mathematical reference (consumer-level, not package API).
# All functions use one-based R actions; C23 accepts zero-based actions.

g11r_rl_transitions <- function(observation, action, reward,
                                next_observation, terminated, truncated) {
  stopifnot(is.matrix(observation), is.numeric(observation),
            is.matrix(next_observation), is.numeric(next_observation),
            nrow(observation) > 0L, nrow(next_observation) == nrow(observation),
            ncol(observation) == ncol(next_observation),
            ncol(observation) > 0L, all(is.finite(observation)),
            length(action) == nrow(observation), is.numeric(action),
            all(is.finite(action)), all(action == floor(action)),
            all(action >= 1L), length(reward) == nrow(observation),
            is.numeric(reward), all(is.finite(reward)),
            is.logical(terminated), is.logical(truncated),
            length(terminated) == nrow(observation),
            length(truncated) == nrow(observation),
            !anyNA(terminated), !anyNA(truncated),
            !any(terminated & truncated),
            all(is.finite(next_observation[!terminated, , drop = FALSE])))
  structure(list(observation = observation, action = as.integer(action),
                 reward = reward, next_observation = next_observation,
                 terminated = terminated, truncated = truncated),
            class = "g11r_rl_transitions")
}

#' Construct one-step frozen-target Q-learning targets.
#' A truncated (nonterminal) transition retains bootstrap.
g11r_rl_bellman_targets <- function(transitions, next_scores, gamma,
                                    next_allowed = NULL) {
  stopifnot(inherits(transitions, "g11r_rl_transitions"),
            is.matrix(next_scores), is.numeric(next_scores),
            nrow(next_scores) == length(transitions$action),
            ncol(next_scores) > 0L, is.numeric(gamma), length(gamma) == 1L,
            is.finite(gamma), gamma >= 0, gamma <= 1,
            all(transitions$action <= ncol(next_scores)))
  if (is.null(next_allowed)) {
    next_allowed <- matrix(TRUE, nrow(next_scores), ncol(next_scores))
  }
  stopifnot(is.matrix(next_allowed), is.logical(next_allowed),
            identical(dim(next_allowed), dim(next_scores)), !anyNA(next_allowed))
  result <- transitions$reward
  for (i in which(!transitions$terminated)) {
    available <- which(next_allowed[i, ])
    if (!length(available)) stop("No eligible next actions")
    scores <- next_scores[i, available]
    if (any(!is.finite(scores))) stop("Non-finite next Q values")
    result[i] <- result[i] + gamma * max(scores)
  }
  if (any(!is.finite(result))) stop("Non-finite Bellman targets")
  result
}

#' Build full targets using a frozen prediction snapshot. Existing MLP
#' averages MSE over action_count outputs, not only selected actions.
g11r_rl_mlp_targets <- function(transitions, current_scores, bellman_targets) {
  stopifnot(inherits(transitions, "g11r_rl_transitions"),
            is.matrix(current_scores), is.numeric(current_scores),
            nrow(current_scores) == length(transitions$action),
            ncol(current_scores) > 0L, all(is.finite(current_scores)),
            all(transitions$action <= ncol(current_scores)),
            length(bellman_targets) == nrow(current_scores),
            is.numeric(bellman_targets), all(is.finite(bellman_targets)))
  result <- current_scores
  result[cbind(seq_len(nrow(result)), transitions$action)] <- bellman_targets
  result
}

g11r_rl_seed <- function(seed) {
  stopifnot(length(seed) == 1L, is.numeric(seed), is.finite(seed),
            seed == floor(seed), seed >= 1, seed < 2147483647)
  as.numeric(seed)
}

g11r_rl_next_uniform <- function(state) {
  state <- (16807 * state) %% 2147483647
  list(state = state, u = state / 2147483647)
}

#' Epsilon-greedy policy with independent Park-Miller random state.
#' Returns one-based action and updated RNG state; ties choose first.
g11r_rl_select_action <- function(scores, epsilon, state,
                                  allowed = rep(TRUE, length(scores))) {
  stopifnot(is.numeric(scores), length(scores) > 0L,
            is.logical(allowed), length(allowed) == length(scores),
            !anyNA(allowed), any(allowed), all(is.finite(scores[allowed])),
            is.numeric(epsilon), length(epsilon) == 1L,
            is.finite(epsilon), epsilon >= 0, epsilon <= 1)
  state <- g11r_rl_seed(state)
  indices <- which(allowed)
  choice <- indices[which.max(scores[allowed])]
  draw <- g11r_rl_next_uniform(state)
  if (draw$u < epsilon) {
    draw <- g11r_rl_next_uniform(draw$state)
    choice <- indices[floor(draw$u * length(indices)) + 1L]
  }
  list(action = as.integer(choice), state = draw$state)
}

#' One training step using the established differential vMAR.MLP trainer.
#' The target network and all targets are computed before RK4 starts.
#' This is a consumer adapter, not a replacement neural integrator.
g11r_rl_step <- function(network, transitions, target_network, gamma,
                         method = "rk4", time = 0, step = 0.1, eta = 1,
                         next_allowed = NULL) {
  stopifnot(inherits(network, "vmar_mlp"),
            inherits(target_network, "vmar_mlp"),
            inherits(transitions, "g11r_rl_transitions"),
            identical(network$layers, target_network$layers),
            ncol(transitions$observation) == network$layers[1L],
            max(transitions$action) <= tail(network$layers, 1L))
  n <- nrow(transitions$observation)
  outputs <- tail(network$layers, 1L)
  current <- matrix(NA_real_, n, outputs)
  next_q <- matrix(NA_real_, n, outputs)
  for (i in seq_len(n)) {
    current[i, ] <- vMAR.MLP::vmar_mlp_predict(network, transitions$observation[i, ])
    if (!transitions$terminated[i]) {
      next_q[i, ] <- vMAR.MLP::vmar_mlp_predict(target_network,
                                               transitions$next_observation[i, ])
    }
  }
  y <- g11r_rl_bellman_targets(transitions, next_q, gamma, next_allowed)
  full <- g11r_rl_mlp_targets(transitions, current, y)
  trained <- vMAR.MLP::vmar_mlp_step(network, transitions$observation, full,
                                     method = method, time = time,
                                     step = step, eta = eta)
  list(network = trained, bellman_targets = y, full_targets = full,
       loss_scale = 1 / outputs)
}

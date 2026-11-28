#' Validate a batch of reinforcement-learning transitions
#'
#' @param observations Numeric matrix of sample-major observations.
#' @param actions One-based integer action indices (R convention).
#' @param rewards Finite numeric rewards per transition.
#' @param next_observations Numeric matrix with the same shape as `observations`.
#'   Nonterminal rows must be finite. Terminal rows may contain `NA`.
#' @param terminated Logical vector of physical episode terminations.
#' @param truncated Logical vector of artificial episode stops.
#' @return A validated `vmar_mlp_rl_transitions` object.
#' @details Terminal and truncated cannot both be TRUE for one transition.
#'   The replay history is not the differentiable neural memory of vMAR.
#' @examples
#' x <- matrix(c(1, 0), ncol = 1)
#' vmar_mlp_rl_transitions(x, c(1L, 1L), c(1, 0), x,
#'                         c(FALSE, TRUE), c(FALSE, FALSE))
#' @export
vmar_mlp_rl_transitions <- function(observations, actions, rewards,
                                    next_observations, terminated, truncated) {
  stopifnot(is.matrix(observations), is.numeric(observations),
            nrow(observations) > 0L, ncol(observations) > 0L,
            all(is.finite(observations)),
            is.matrix(next_observations), is.numeric(next_observations),
            identical(dim(observations), dim(next_observations)),
            is.numeric(actions), length(actions) == nrow(observations),
            all(is.finite(actions)), all(actions == floor(actions)),
            all(actions >= 1), is.numeric(rewards),
            length(rewards) == nrow(observations), all(is.finite(rewards)),
            is.logical(terminated), is.logical(truncated),
            length(terminated) == nrow(observations),
            length(truncated) == nrow(observations),
            !anyNA(terminated), !anyNA(truncated),
            !any(terminated & truncated),
            all(is.finite(next_observations[!terminated, , drop = FALSE])))
  structure(list(observations = observations, actions = as.integer(actions),
                 rewards = rewards, next_observations = next_observations,
                 terminated = terminated, truncated = truncated),
            class = "vmar_mlp_rl_transitions")
}

#' Build frozen one-step Bellman and full-width neural targets
#'
#' @param transitions Validated transition batch.
#' @param current_q Numeric matrix of online-model predictions.
#' @param next_q Numeric matrix of *frozen* target-network predictions.
#'   Terminal rows may be nonfinite because no bootstrap is performed.
#' @param gamma Finite discount factor between zero and one.
#' @param next_allowed Optional logical matrix of eligible next actions.
#' @return List with `bellman`, `full_targets`, `td_error`, `td_rmse` and
#'   `mlp_loss` (MSE averaged over all outputs).
#' @details The target for the chosen action is
#'   \eqn{y = r + \gamma(1 - d)\max_a Q_{target}(s',a)}, where
#'   \eqn{d} is the physical terminal indicator. A truncated
#'   nonterminal episode **retains** bootstrap. Other output targets equal
#'   the frozen online predictions, so the established vMAR.MLP loss is
#'   scaled by `1 / ncol(current_q)` compared with unscaled selected-action MSE.
#' @examples
#' x <- matrix(0, nrow = 1, ncol = 1)
#' t <- vmar_mlp_rl_transitions(x, 1L, 1, x, FALSE, FALSE)
#' vmar_mlp_rl_targets(t, matrix(c(0, 0), 1), matrix(c(2, 3), 1), 0.5)
#' @export
vmar_mlp_rl_targets <- function(transitions, current_q, next_q, gamma,
                                next_allowed = NULL) {
  stopifnot(inherits(transitions, "vmar_mlp_rl_transitions"),
            is.matrix(current_q), is.numeric(current_q),
            nrow(current_q) == length(transitions$actions),
            ncol(current_q) > 0L, all(is.finite(current_q)),
            is.matrix(next_q), is.numeric(next_q),
            identical(dim(current_q), dim(next_q)),
            all(transitions$actions <= ncol(current_q)),
            is.numeric(gamma), length(gamma) == 1L,
            is.finite(gamma), gamma >= 0, gamma <= 1)
  if (is.null(next_allowed))
    next_allowed <- matrix(TRUE, nrow(current_q), ncol(current_q))
  stopifnot(is.matrix(next_allowed), is.logical(next_allowed),
            identical(dim(next_allowed), dim(current_q)), !anyNA(next_allowed))
  bellman <- transitions$rewards
  for (i in which(!transitions$terminated)) {
    indices <- which(next_allowed[i, ])
    if (!length(indices)) stop("No allowed next actions", call. = FALSE)
    q <- next_q[i, indices]
    if (any(!is.finite(q))) stop("Nonfinite next action values", call. = FALSE)
    bellman[i] <- bellman[i] + gamma * max(q)
  }
  if (any(!is.finite(bellman))) stop("Nonfinite Bellman targets", call. = FALSE)
  selected <- cbind(seq_len(nrow(current_q)), transitions$actions)
  errors <- current_q[selected] - bellman
  full <- current_q
  full[selected] <- bellman
  td_rmse <- sqrt(mean(errors^2))
  list(bellman = bellman, full_targets = full, td_error = errors,
       td_rmse = td_rmse, mlp_loss = td_rmse^2 / ncol(current_q))
}

#' Initialize a portable action-selection random state
#' @param seed Integer-valued seed from 1 to 2147483646.
#' @return Numeric RNG state, independent from the R global RNG.
#' @export
vmar_mlp_rl_seed <- function(seed) {
  stopifnot(is.numeric(seed), length(seed) == 1L, is.finite(seed),
            seed == floor(seed), seed >= 1, seed < 2147483647)
  as.numeric(seed)
}

#' Select an action using portable epsilon-greedy exploration
#' @param values Finite scores for permitted actions.
#' @param epsilon Exploration probability from zero through one (inclusive).
#' @param state State returned by `vmar_mlp_rl_seed()` or a previous call.
#' @param allowed Optional logical action mask.
#' @return List of one-based `action` and updated `state`.
#' @details Ties select the first eligible action. Uses Park-Miller 16807;
#'   exploration consumes a second RNG draw only when selected.
#' @export
vmar_mlp_rl_action <- function(values, epsilon, state,
                               allowed = rep(TRUE, length(values))) {
  stopifnot(is.numeric(values), length(values) > 0L,
            is.logical(allowed), length(allowed) == length(values),
            !anyNA(allowed), any(allowed), all(is.finite(values[allowed])),
            is.numeric(epsilon), length(epsilon) == 1L,
            is.finite(epsilon), epsilon >= 0, epsilon <= 1)
  state <- vmar_mlp_rl_seed(state)
  candidates <- which(allowed)
  chosen <- candidates[which.max(values[allowed])]
  state <- (16807 * state) %% 2147483647
  if (state / 2147483647 < epsilon) {
    state <- (16807 * state) %% 2147483647
    chosen <- candidates[floor(state / 2147483647 * length(candidates)) + 1L]
  }
  list(action = as.integer(chosen), state = state)
}

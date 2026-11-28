#' Copy a frozen target-network snapshot
#' @param online An existing `vmar_mlp` model.
#' @param target Optional existing target network, used for architecture
#'   compatibility checks; set `NULL` when creating the initial snapshot.
#' @return Separate R model value with online parameters.
#' @details This checks the full layer and activation specifications.
#'   C23 consumers must additionally enforce compatible layer layouts.
#' @export
vmar_mlp_rl_sync_target <- function(online, target = NULL) {
  stopifnot(inherits(online, "vmar_mlp"), all(is.finite(online$theta)))
  if (!is.null(target))
    stopifnot(inherits(target, "vmar_mlp"),
              identical(online$layers, target$layers),
              identical(online$acts, target$acts),
              length(online$theta) == length(target$theta))
  result <- online
  result$theta <- as.numeric(online$theta)
  result
}

#' Update a Q network with frozen Bellman targets and differential learning
#'
#' @param online Existing vMAR.MLP neural network.
#' @param target_network Fixed target model with the same layers/activations.
#' @param transitions Validated transition batch with one-based actions.
#' @param gamma Discount factor between zero and one.
#' @param time Continuous optimizer time; distinct from environment time.
#' @param step Positive integrator step.
#' @param eta Positive learning-field multiplier.
#' @param method Integrator, `"rk4"` or `"euler"`.
#' @param next_allowed Optional logical matrix with one row per transition.
#' @return List with `network`, a single-row `trace` containing TD RMSE,
#'   output-averaged loss, optimizer time and parameter norm, and frozen
#'   `bellman` and `full_targets` values for reproducibility.
#' @details The target model, Bellman values and full target matrix remain
#'   fixed during every integrator substep; no second trainer is created.
#'   The network is returned as a new R value. The caller chooses when to
#'   synchronize the target network and owns any experience replay buffer.
#' @export
vmar_mlp_rl_train_step <- function(online, target_network, transitions,
                                   gamma = 0.9, time = 0, step = 0.1, eta = 1,
                                   method = c("rk4", "euler"),
                                   next_allowed = NULL) {
  method <- match.arg(method)
  stopifnot(inherits(transitions, "vmar_mlp_rl_transitions"),
            inherits(online, "vmar_mlp"),
            inherits(target_network, "vmar_mlp"),
            identical(online$layers, target_network$layers),
            identical(online$acts, target_network$acts),
            ncol(transitions$observations) == online$layers[1L],
            max(transitions$actions) <= online$layers[length(online$layers)],
            is.finite(time), is.finite(step), step > 0,
            is.finite(eta), eta > 0)
  n <- nrow(transitions$observations)
  output_count <- online$layers[length(online$layers)]
  current <- matrix(NA_real_, n, output_count)
  next_q <- matrix(NA_real_, n, output_count)
  for (i in seq_len(n)) {
    current[i, ] <- vMAR.MLP::vmar_mlp_predict(online,
                                               transitions$observations[i, ])
    if (!transitions$terminated[i])
      next_q[i, ] <- vMAR.MLP::vmar_mlp_predict(target_network,
                                                transitions$next_observations[i, ])
  }
  objectives <- vmar_mlp_rl_targets(transitions, current, next_q,
                                    gamma, next_allowed)
  updated <- vMAR.MLP::vmar_mlp_step(online, transitions$observations,
                                     objectives$full_targets, method = method,
                                     time = time, step = step, eta = eta)
  list(network = updated, bellman = objectives$bellman,
       full_targets = objectives$full_targets,
       trace = data.frame(optimizer_time = time + step,
                          experiences = n, td_rmse = objectives$td_rmse,
                          mlp_loss = objectives$mlp_loss,
                          parameter_norm = sqrt(sum(updated$theta^2))))
}

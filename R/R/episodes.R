#' Create a bounded experience replay buffer
#' @param capacity Positive number of stored transitions.
#' @param observation_width Positive observation-vector length.
#' @return Replay object owning R copies of experience transitions.
#' @details This buffer is distinct from vMAR neural dynamic memory.
#' @export
vmar_mlp_rl_replay <- function(capacity, observation_width) {
  stopifnot(length(capacity) == 1L, is.finite(capacity),
            capacity >= 1, capacity == floor(capacity),
            length(observation_width) == 1L, is.finite(observation_width),
            observation_width >= 1, observation_width == floor(observation_width))
  structure(list(capacity = as.integer(capacity),
                 observation_width = as.integer(observation_width),
                 records = list()), class = "vmar_mlp_rl_replay")
}

#' Append an owned experience record with FIFO eviction
#' @param replay Replay object from `vmar_mlp_rl_replay()`.
#' @param observation Numeric state observation.
#' @param action One-based selected action index.
#' @param reward Finite reward.
#' @param next_observation Numeric next observation (terminal may be NA).
#' @param terminated Physical terminal flag.
#' @param truncated Artificial episode stop flag.
#' @return Updated replay buffer, without mutating the input object.
#' @export
vmar_mlp_rl_replay_push <- function(replay, observation, action, reward,
                                    next_observation, terminated, truncated) {
  stopifnot(inherits(replay, "vmar_mlp_rl_replay"),
            is.numeric(observation), is.numeric(next_observation),
            length(observation) == replay$observation_width,
            length(next_observation) == replay$observation_width)
  batch <- vmar_mlp_rl_transitions(matrix(observation, 1L), action, reward,
                                   matrix(next_observation, 1L), terminated, truncated)
  replay$records[[length(replay$records) + 1L]] <- list(
    observation = batch$observations[1L, ], action = batch$actions[1L],
    reward = reward, next_observation = batch$next_observations[1L, ],
    terminated = terminated, truncated = truncated)
  if (length(replay$records) > replay$capacity)
    replay$records <- utils::tail(replay$records, replay$capacity)
  replay
}

#' Run a frozen policy for one environment episode
#' @param environment List containing `observation_width`, `action_count`,
#'   `max_steps`, and callback functions `reset()` and `step(action)`.
#'   Step returns `list(observation, reward, terminated)`.
#' @param policy Function mapping observation to one-based action index.
#'   This function is not called with mutable model parameters.
#' @param replay Optional replay buffer for collection; pass `NULL` for a
#'   read-only evaluation (no replay writes).
#' @return List containing `steps`, `total_reward`, `terminated`, `truncated`,
#'   per-interaction `trace`, and updated `replay` (when requested).
#' @details The physical clock belongs to the environment, not to optimizer
#'   time. This function does not train a neural model.
#' @export
vmar_mlp_rl_episode <- function(environment, policy, replay = NULL) {
  stopifnot(is.list(environment), is.function(environment$reset),
            is.function(environment$step), is.function(policy),
            environment$observation_width > 0, environment$action_count > 0,
            environment$max_steps > 0,
            is.null(replay) || inherits(replay, "vmar_mlp_rl_replay"))
  observation <- environment$reset()
  stopifnot(is.numeric(observation),
            length(observation) == environment$observation_width,
            all(is.finite(observation)))
  trace <- vector("list", environment$max_steps)
  total <- 0
  for (k in seq_len(environment$max_steps)) {
    action <- policy(observation)
    stopifnot(length(action) == 1L, is.numeric(action),
              is.finite(action), action == floor(action),
              action >= 1L, action <= environment$action_count)
    transition <- environment$step(action)
    stopifnot(is.list(transition), is.numeric(transition$observation),
              length(transition$observation) == environment$observation_width,
              all(is.finite(transition$observation)),
              is.numeric(transition$reward), length(transition$reward) == 1L,
              is.finite(transition$reward),
              is.logical(transition$terminated),
              length(transition$terminated) == 1L,
              !is.na(transition$terminated))
    terminated <- transition$terminated
    truncated <- !terminated && k == environment$max_steps
    if (!is.null(replay))
      replay <- vmar_mlp_rl_replay_push(replay, observation, action,
                                        transition$reward, transition$observation,
                                        terminated, truncated)
    total <- total + transition$reward
    trace[[k]] <- data.frame(interaction = k - 1L, action = action,
                             reward = transition$reward, cumulative_reward = total,
                             terminated = terminated, truncated = truncated)
    if (terminated || truncated) break
    observation <- transition$observation
  }
  list(steps = k, total_reward = total, terminated = terminated,
       truncated = truncated, trace = do.call(rbind, trace[seq_len(k)]),
       replay = replay)
}

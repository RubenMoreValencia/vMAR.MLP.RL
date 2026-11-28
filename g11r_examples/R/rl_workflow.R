# Independent R implementation of the G1.1-RL02 episode/replay protocol.
# Uses the public vMAR.MLP R package only for neural prediction and RK4 update.

source("R/rl.R")

g11r_rl_chain <- function(max_steps = 6L) {
  position <- 0L
  list(
    observation_width = 3L, action_count = 2L, max_steps = max_steps,
    reset = function() {
      position <<- 0L
      c(1, 0, 0)
    },
    step = function(action) {
      stopifnot(action %in% 1:2)
      if (action == 2L && position < 2L) position <<- position + 1L
      terminal <- position == 2L
      list(observation = as.numeric(seq.int(0L, 2L) == position),
           reward = if (terminal) 1 else -0.1,
           terminated = terminal)
    }
  )
}

# Replay is a bounded sequence of experiences (not vMAR neural memory).
g11r_rl_replay <- function(capacity, observation_width) {
  stopifnot(capacity > 0L, observation_width > 0L)
  list(capacity = capacity, width = observation_width,
       records = list())
}

g11r_rl_episode <- function(environment, policy, replay = NULL) {
  obs <- environment$reset()
  stopifnot(length(obs) == environment$observation_width,
            all(is.finite(obs)))
  trace <- vector("list", environment$max_steps)
  final <- list(steps = 0L, total_reward = 0,
                terminated = FALSE, truncated = FALSE)
  for (k in seq_len(environment$max_steps)) {
    action <- policy(obs)
    stopifnot(length(action) == 1L, action %in% seq_len(environment$action_count))
    transition <- environment$step(action)
    terminal <- transition$terminated
    truncation <- !terminal && k == environment$max_steps
    stopifnot(length(transition$observation) == environment$observation_width,
              all(is.finite(transition$observation)),
              length(transition$reward) == 1L, is.finite(transition$reward),
              is.logical(terminal), length(terminal) == 1L, !is.na(terminal))
    if (!is.null(replay)) {
      stopifnot(replay$width == environment$observation_width)
      replay$records[[length(replay$records) + 1L]] <- list(
        observation = obs, action = action, reward = transition$reward,
        next_observation = transition$observation,
        terminated = terminal, truncated = truncation)
      if (length(replay$records) > replay$capacity) replay$records <-
        tail(replay$records, replay$capacity)
    }
    final$steps <- k
    final$total_reward <- final$total_reward + transition$reward
    final$terminated <- terminal
    final$truncated <- truncation
    trace[[k]] <- data.frame(interaction = k - 1L, action = action,
                             reward = transition$reward,
                             cumulative_reward = final$total_reward,
                             terminated = terminal, truncated = truncation)
    if (terminal || truncation) break
    obs <- transition$observation
  }
  final$trace <- do.call(rbind, trace[seq_len(final$steps)])
  final$replay <- replay
  final
}

g11r_rl_replay_matrix <- function(replay) {
  n <- length(replay$records)
  stopifnot(n > 0)
  obs <- matrix(NA_real_, n, replay$width)
  next_obs <- matrix(NA_real_, n, replay$width)
  action <- numeric(n); reward <- numeric(n)
  terminated <- logical(n); truncated <- logical(n)
  for (i in seq_len(n)) {
    e <- replay$records[[i]]
    obs[i, ] <- e$observation
    next_obs[i, ] <- e$next_observation
    action[i] <- e$action
    reward[i] <- e$reward
    terminated[i] <- e$terminated
    truncated[i] <- e$truncated
  }
  g11r_rl_transitions(obs, action, reward, next_obs, terminated, truncated)
}

g11r_rl_train_epoch <- function(online, target, transitions, epoch,
                                gamma = 0.9, dt = 0.1, eta = 3,
                                sync_period = 15L) {
  n <- nrow(transitions$observation)
  actions <- tail(online$layers, 1L)
  q <- matrix(NA_real_, n, actions)
  next_q <- matrix(NA_real_, n, actions)
  for (i in seq_len(n)) {
    q[i, ] <- vMAR.MLP::vmar_mlp_predict(online, transitions$observation[i, ])
    if (!transitions$terminated[i])
      next_q[i, ] <- vMAR.MLP::vmar_mlp_predict(target,
                                                transitions$next_observation[i, ])
  }
  targets <- g11r_rl_bellman_targets(transitions, next_q, gamma)
  error <- q[cbind(seq_len(n), transitions$action)] - targets
  td_rmse <- sqrt(mean(error^2))
  integration_time <- (epoch - 1L) * dt
  result <- g11r_rl_step(online, transitions, target, gamma,
                         method = "rk4", time = integration_time,
                         step = dt, eta = eta)
  record <- data.frame(epoch = epoch, optimizer_time = integration_time + dt,
                       td_rmse = td_rmse, mlp_loss = td_rmse^2 / actions,
                       parameter_norm = sqrt(sum(result$network$theta^2)),
                       target_synced = epoch %% sync_period == 0L)
  list(network = result$network, trace = record)
}

g11r_rl_run_study <- function(epochs = 360L, seed = 15L) {
  stopifnot(length(epochs) == 1L, epochs >= 1L, epochs == floor(epochs))
  env <- g11r_rl_chain()
  replay <- g11r_rl_replay(512L, env$observation_width)
  for (episode in 0:11) {
    calls <- 0L
    collect <- function(observation) {
      value <- (episode + calls) %% 2L + 1L
      calls <<- calls + 1L
      value
    }
    episode_result <- g11r_rl_episode(env, collect, replay)
    replay <- episode_result$replay
  }
  transitions <- g11r_rl_replay_matrix(replay)
  online <- vMAR.MLP::vmar_mlp_create(c(3L, 2L),
                                       output_activation = "identity", seed = seed)
  online$theta[] <- 0
  target <- online
  traces <- vector("list", epochs)
  parameter_trajectory <- matrix(NA_real_, epochs, length(online$theta))
  for (epoch in seq_len(epochs)) {
    update <- g11r_rl_train_epoch(online, target, transitions, epoch)
    online <- update$network
    parameter_trajectory[epoch, ] <- online$theta
    traces[[epoch]] <- update$trace
    if (epoch %% 15L == 0L) target <- online
  }
  fixed <- g11r_rl_episode(env, function(observation) 1L)
  reference <- g11r_rl_episode(env, function(observation) 2L)
  learned <- g11r_rl_episode(env, function(observation) {
    value <- vMAR.MLP::vmar_mlp_predict(online, observation)
    which.max(value)
  })
  summary <- data.frame(policy = c("fixed", "one_step_reference", "learned"),
                        steps = c(fixed$steps, reference$steps, learned$steps),
                        total_reward = c(fixed$total_reward,
                                         reference$total_reward,
                                         learned$total_reward),
                        terminated = as.integer(c(fixed$terminated,
                                                  reference$terminated,
                                                  learned$terminated)))
  list(summary = summary, training_trace = do.call(rbind, traces),
       parameter_trajectory = parameter_trajectory,
       evaluation_traces = list(fixed = fixed$trace,
                                reference = reference$trace,
                                learned = learned$trace),
       replay_count = length(replay$records), network = online)
}

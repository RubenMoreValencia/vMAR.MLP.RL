# Independent R consumer for reservoir and factory RL evaluations.
source("R/rl_workflow.R")
source("R/g11r_examples.R")

g11r_rl_dynamic_environment <- function(scenario, holdout = FALSE) {
  stopifnot(scenario %in% c("reservoir", "factory"))
  current <- NULL
  feature <- function(state) c(state$state / 12, (state$time %% 12) / 12)
  list(observation_width = 4L, action_count = 3L, max_steps = 12L,
       reset = function() {
         initial <- g11r_initial(scenario)
         if (holdout) {
           initial$state[1L] <- if (scenario == "reservoir") 4.5 else 2
           initial$time <- 1L
         }
         current <<- initial
         feature(current)
       },
       step = function(action) {
         t <- g11r_step(scenario, current, action - 1L)
         current <<- t$next_state
         list(observation = feature(current), reward = t$reward,
              terminated = t$terminal)
       },
       reference = function() g11r_reference_policy(scenario, current) + 1L)
}

g11r_rl_run_dynamic <- function(scenario, epochs = 100L) {
  env <- g11r_rl_dynamic_environment(scenario)
  replay <- g11r_rl_replay(256L, 4L)
  rng_state <- g11r_rl_seed(12345)
  random_policy <- function(observation) {
    draw <- g11r_rl_select_action(rep(0, 3), 1, rng_state)
    rng_state <<- draw$state
    draw$action
  }
  for (i in seq_len(8L)) {
    episode <- g11r_rl_episode(env, random_policy, replay)
    replay <- episode$replay
  }
  experiences <- g11r_rl_replay_matrix(replay)
  online <- vMAR.MLP::vmar_mlp_create(c(4L, 3L),
                                       output_activation = "identity", seed = 12)
  online$theta[] <- 0
  target <- online
  trace <- vector("list", epochs)
  for (epoch in seq_len(epochs)) {
    update <- g11r_rl_train_epoch(online, target, experiences, epoch,
                                  gamma = 0.8, dt = 0.07, eta = 1,
                                  sync_period = 10L)
    online <- update$network
    trace[[epoch]] <- update$trace
    if (epoch %% 10L == 0L) target <- online
  }
  holdout <- g11r_rl_dynamic_environment(scenario, holdout = TRUE)
  fixed <- g11r_rl_episode(holdout, function(observation) 2L)
  reference <- g11r_rl_episode(holdout, function(observation) holdout$reference())
  learned <- g11r_rl_episode(holdout, function(observation) {
    which.max(vMAR.MLP::vmar_mlp_predict(online, observation))
  })
  trace <- do.call(rbind, trace)
  data.frame(scenario = scenario, experiences = length(replay$records),
             epochs = epochs, fixed_reward = fixed$total_reward,
             reference_reward = reference$total_reward,
             learned_reward = learned$total_reward,
             final_td_rmse = tail(trace$td_rmse, 1L),
             parameter_norm = tail(trace$parameter_norm, 1L))
}

g11r_rl_dynamic_study <- function() {
  do.call(rbind, lapply(c("reservoir", "factory"), g11r_rl_run_dynamic))
}

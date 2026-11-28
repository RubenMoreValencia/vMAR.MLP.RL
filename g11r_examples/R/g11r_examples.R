# G1.1-R independent R mathematical reference for five consumer scenarios.
# No additional package dependency. The neural policy is an injected callback.

g11r_names <- c("explorer", "reservoir", "regime_detection", "factory", "rescue")

g11r_initial <- function(scenario) {
  stopifnot(scenario %in% g11r_names)
  state <- c(0, 0, 0)
  if (scenario %in% c("explorer", "rescue")) state[2] <- 10
  if (scenario == "reservoir") state[1] <- 6
  if (scenario == "factory") state[1] <- 4
  if (scenario == "rescue") state[3] <- 4
  list(state = state, time = 0L)
}

g11r_step <- function(scenario, current, action) {
  stopifnot(scenario %in% g11r_names, length(action) == 1L,
            !is.na(action), action %in% 0:2)
  k <- current$time
  v <- current$state
  z <- v
  reward <- 0
  terminal <- FALSE
  a <- action + 1L
  clamp <- function(x, lo, hi) min(hi, max(lo, x))
  if (scenario == "explorer") {
    move <- c(0, 1, 2)[a]
    cost <- c(0.2, 1, 2.2)[a]
    hazard <- if ((k + 2) %% 5 == 0) 1 else 0
    z[1] <- clamp(v[1] + move, 0, 8)
    z[2] <- clamp(v[2] - cost, 0, 10)
    z[3] <- hazard
    reward <- 2 * (z[1] - v[1]) - cost - (if (action == 2 && hazard > 0) 3 else 0)
    terminal <- z[1] >= 8 || z[2] <= 0
  } else if (scenario == "reservoir") {
    release <- c(0, 1.5, 3)[a]
    demand <- 1.5 + if (k %% 4 == 0) 1 else 0
    inflow <- if (k %% 6 < 2) 2.5 else 0.7
    actual <- min(v[1] + inflow, release)
    z <- c(clamp(v[1] + inflow - actual, 0, 12), demand, inflow)
    reward <- -2 * abs(demand - actual) - 0.1 * abs(6 - z[1])
  } else if (scenario == "regime_detection") {
    regime <- if ((k %/% 5) %% 2 == 0) 1 else -1
    signal <- regime + 0.2 * sin(k)
    z <- c(signal, 0.7 * v[2] + 0.3 * signal, regime)
    correct_action <- if (regime > 0) 2L else 0L
    reward <- if (action == 1) -0.2 else if (action == correct_action) 1 else -1
  } else if (scenario == "factory") {
    production <- c(0, 2, 4)[a]
    demand <- 2 + if (k %% 4 == 1) 2 else 0
    available <- v[1] + production
    deficit <- max(0, demand - available)
    z <- c(max(0, available - demand), demand, deficit)
    reward <- -3 * deficit - 0.3 * production - 0.2 * z[1]
  } else if (scenario == "rescue") {
    progress <- c(0, 1, 2)[a]
    cost <- c(0.2, 0.8, 1.8)[a]
    danger <- if (k %% 3 == 2) 2 else 0
    z <- c(clamp(v[1] + progress, 0, 8), max(0, v[2] - cost), max(0, v[3] - 0.35))
    reward <- 2 * progress - cost - (if (action == 2) danger else 0)
    terminal <- z[1] >= 8 || z[2] <= 0 || z[3] <= 0
  }
  list(next_state = list(state = z, time = k + 1L),
       reward = reward, terminal = terminal)
}

g11r_fixed_policy <- function(scenario, current) 1L

# Greedy one-step reference; this is NOT a learned policy or global optimum.
g11r_reference_policy <- function(scenario, current) {
  rewards <- vapply(0:2, function(a) g11r_step(scenario, current, a)$reward, numeric(1))
  as.integer(which.max(rewards) - 1L)
}

g11r_simulate <- function(scenario, policy, horizon = 12L) {
  stopifnot(horizon >= 1, is.function(policy))
  current <- g11r_initial(scenario)
  total <- 0
  steps <- 0L
  terminal <- FALSE
  for (i in seq_len(horizon)) {
    action <- policy(scenario, current)
    transition <- g11r_step(scenario, current, action)
    total <- total + transition$reward
    steps <- steps + 1L
    current <- transition$next_state
    terminal <- transition$terminal
    if (terminal) break
  }
  list(total_reward = total, steps = steps, terminal = terminal,
       final_state = current$state)
}

g11r_run <- function() {
  do.call(rbind, lapply(g11r_names, function(s) {
    do.call(rbind, lapply(list(fixed = g11r_fixed_policy,
                                one_step_reference = g11r_reference_policy), function(p) {
      x <- g11r_simulate(s, p)
      data.frame(scenario = s,
                 policy = if (identical(p, g11r_fixed_policy)) "fixed" else "one_step_reference",
                 steps = x$steps, total_reward = x$total_reward,
                 terminal = as.integer(x$terminal), final_state0 = x$final_state[1])
    }))
  }))
}

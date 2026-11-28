source("R/g11r_examples.R")
stopifnot(length(g11r_names) == 5L)
for (scenario in g11r_names) {
  current <- g11r_initial(scenario)
  for (action in 0:2) {
    next_step <- g11r_step(scenario, current, action)
    stopifnot(is.finite(next_step$reward), next_step$next_state$time == 1L,
              all(is.finite(next_step$next_state$state)))
  }
  fixed_a <- g11r_simulate(scenario, g11r_fixed_policy)
  fixed_b <- g11r_simulate(scenario, g11r_fixed_policy)
  reference <- g11r_simulate(scenario, g11r_reference_policy)
  stopifnot(identical(fixed_a, fixed_b), fixed_a$steps <= 12L,
            reference$steps <= 12L)
}
cat("G1.1-R R consumer contracts: PASS\n")

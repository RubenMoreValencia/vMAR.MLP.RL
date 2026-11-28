# Execute in RStudio after devtools::load_all("../vMAR.MLP.R") or install.
source("R/rl_workflow.R")
env <- g11r_rl_chain(max_steps = 4L)
experience <- g11r_rl_replay(3L, 3L)
stay <- g11r_rl_episode(env, function(obs) 1L, experience)
stopifnot(stay$steps == 4L, stay$truncated, !stay$terminated,
          isTRUE(all.equal(stay$total_reward, -0.4)),
          length(stay$replay$records) == 3L,
          tail(stay$replay$records, 1L)[[1L]]$truncated)
frozen <- g11r_rl_episode(env, function(obs) 2L)
stopifnot(frozen$steps == 2L, frozen$terminated,
          isTRUE(all.equal(frozen$total_reward, 0.9)))
cat("G1.1-RL02 R episode/replay/frozen policy contracts: PASS\n")
if (requireNamespace("vMAR.MLP", quietly = TRUE) &&
    requireNamespace("vMAR.Core", quietly = TRUE)) {
  study <- g11r_rl_run_study()
  print(study$summary, row.names = FALSE)
  stopifnot(study$summary$total_reward[3L] > study$summary$total_reward[1L],
            study$summary$total_reward[3L] <= study$summary$total_reward[2L] + 1e-9,
            nrow(study$training_trace) == 360L,
            sum(study$training_trace$target_synced) == 24L)
  cat("G1.1-RL02 R differential learning study: PASS\n")
} else {
  cat("G1.1-RL02 R neural study: SKIP (install vMAR.MLP and vMAR.Core)\n")
}

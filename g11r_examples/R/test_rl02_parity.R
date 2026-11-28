# Independent R-vs-C23 comparison of the full 360-update RL02 study.
# Run the C23 executable with --trace before sourcing this file.
source("R/rl_workflow.R")
fixture <- "reference/g11r_rl02_c23_trace.csv"
if (!file.exists(fixture)) stop("Run C23 g11r_rl_study --trace to generate the fixture")
lines <- readLines(fixture, warn = FALSE)
stopifnot(length(lines) >= 365L,
          startsWith(lines[1L], "epoch,optimizer_time,td_rmse"),
          startsWith(lines[362L], "# summary:"))
c_trace <- read.csv(text = paste(lines[1:361], collapse = "\n"))
c_summary <- read.csv(text = paste(c("policy,steps,total_reward,terminated",
                                    lines[363:365]), collapse = "\n"))
study <- g11r_rl_run_study()
stopifnot(nrow(c_trace) == nrow(study$training_trace),
          identical(c_summary$policy, study$summary$policy),
          identical(as.integer(c_summary$steps), as.integer(study$summary$steps)),
          identical(as.integer(c_summary$terminated), as.integer(study$summary$terminated)),
          identical(as.integer(c_trace$target_synced),
                    as.integer(study$training_trace$target_synced)))
numeric_fields <- c("optimizer_time", "td_rmse", "mlp_loss", "parameter_norm")
differences <- vapply(numeric_fields, function(field) {
  max(abs(c_trace[[field]] - study$training_trace[[field]]))
}, numeric(1L))
reward_difference <- max(abs(c_summary$total_reward - study$summary$total_reward))
print(differences)
cat(sprintf("G1.1-RL02 C23-R neural parity: max coordinate difference %.3e, reward difference %.3e\n",
            max(differences), reward_difference))
stopifnot(max(differences) <= 1e-7, reward_difference <= 1e-12)
parameter_fixture <- "reference/g11r_rl02_c23_parameters.csv"
if (file.exists(parameter_fixture)) {
  rows <- readLines(parameter_fixture, warn = FALSE)
  rows <- rows[!startsWith(rows, "#")]
  # The final three policy-summary rows are not part of the parameter matrix.
  rows <- rows[grepl("^[0-9]+,[0-9]+,", rows) | startsWith(rows, "epoch,index,")]
  c_parameters <- read.csv(text = paste(rows, collapse = "\n"))
  expected_rows <- length(study$parameter_trajectory)
  stopifnot(nrow(c_parameters) == expected_rows)
  c_matrix <- matrix(c_parameters$theta, nrow = nrow(study$parameter_trajectory),
                     byrow = TRUE)
  parameter_difference <- max(abs(c_matrix - study$parameter_trajectory))
  cat(sprintf("G1.1-RL02 parameter trajectory max difference %.3e\n",
              parameter_difference))
  stopifnot(parameter_difference <= 1e-7)
}
cat("G1.1-RL02 independent R-C23 learning trajectory parity: PASS\n")

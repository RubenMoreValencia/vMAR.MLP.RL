# Requires vMAR.Core + vMAR.MLP R packages, run in g11r_examples directory.
source("R/rl_dynamic_study.R")
result <- g11r_rl_dynamic_study()
print(result, row.names = FALSE)
stopifnot(nrow(result) == 2L, all(result$experiences == 96L),
          all(result$epochs == 100L),
          all(is.finite(as.matrix(result[, 4:8]))))
cat("G1.1-RL dynamic R consumers: PASS\n")

fixture <- "reference/g11r_rl_dynamic_c23.csv"
if (file.exists(fixture)) {
  c23 <- read.csv(fixture)
  stopifnot(identical(c23$scenario, result$scenario),
            all(c23$experiences == result$experiences),
            all(c23$epochs == result$epochs))
  numeric_fields <- c("fixed_reward", "reference_reward", "learned_reward",
                      "final_td_rmse", "parameter_norm")
  diffs <- vapply(numeric_fields, function(field) {
    max(abs(c23[[field]] - result[[field]]))
  }, numeric(1))
  print(diffs)
  stopifnot(max(diffs) <= 1e-7)
  cat("G1.1-RL dynamic system independent R-C23 parity: PASS\n")
} else cat("G1.1-RL dynamic C23 fixture absent: run C23 study first\n")

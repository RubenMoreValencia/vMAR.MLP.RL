# Execute from g11r_examples after reviewing the independent R reference.
source("R/test_rl.R")
dir.create("reference", recursive = TRUE, showWarnings = FALSE)
fixture <- data.frame(
  kind = c(rep("bellman", 4L), rep("mlp", 8L)),
  index = c(seq_len(4L), seq_len(8L)),
  expected = c(y, as.vector(t(full)))
)
write.csv(fixture, "reference/g11r_rl_parity.csv", row.names = FALSE,
          quote = FALSE, na = "")
cat("G1.1-RL generated", nrow(fixture), "R-C23 reference coordinates.\n")

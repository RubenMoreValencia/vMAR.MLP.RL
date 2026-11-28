source("R/g11r_examples.R")
dir.create("reference", showWarnings = FALSE)
fixture <- g11r_run()
rownames(fixture) <- NULL
previous_digits <- getOption("digits")
options(digits = 16)
write.csv(fixture, "reference/g11r_parity.csv", row.names = FALSE,
          quote = FALSE)
options(digits = previous_digits)
cat("Generated", nrow(fixture), "R parity rows.\n")

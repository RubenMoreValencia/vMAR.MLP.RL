test_that("optional C23 published-interface fixture equals R reference", {
  path <- Sys.getenv("VMAR_MLP_RL_C23_FIXTURE", unset = "")
  if (!nzchar(path) || !file.exists(path)) skip("C23 fixture not configured")
  actual <- read.csv(path)
  x <- matrix(c(0, 0, 1, 1), ncol = 1)
  nx <- matrix(c(1, NA, 0, 0), ncol = 1)
  t <- vmar_mlp_rl_transitions(x, c(1, 2, 2, 1),
                               c(1, 2, -1, 5), nx,
                               c(FALSE, TRUE, FALSE, FALSE),
                               c(FALSE, FALSE, TRUE, FALSE))
  current <- matrix(seq(0.1, 0.8, by = 0.1), ncol = 2, byrow = TRUE)
  frozen <- matrix(c(3, 9, NA, NA, -2, 4, -7, 5), ncol = 2, byrow = TRUE)
  allowed <- matrix(c(TRUE, FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE),
                    ncol = 2, byrow = TRUE)
  result <- vmar_mlp_rl_targets(t, current, frozen, 0.5, allowed)
  reference <- data.frame(kind = c(rep("bellman", 4), rep("mlp", 8)),
                          index = c(1:4, 1:8),
                          expected = c(result$bellman,
                                       as.vector(base::t(result$full_targets))))
  expect_identical(actual$kind, reference$kind)
  expect_identical(actual$index, reference$index)
  expect_equal(actual$expected, reference$expected, tolerance = 1e-12)
})

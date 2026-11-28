# Independent, test-only mathematical oracle for vMAR.MLP's 4-12-3 training.
# This is deliberately NOT a replacement implementation of vMAR.MLP.
# Run from the g11r_examples directory after generating the C23 CSV fixture.

source("R/g11r_examples.R")

g11r_oracle_training_data <- function(scenario) {
  current <- g11r_initial(scenario)
  x <- matrix(0, 12, 4)
  target <- matrix(0, 12, 3)
  for (k in seq_len(12)) {
    x[k, ] <- c(current$state / 12, (current$time %% 12) / 12)
    for (a in 0:2) {
      target[k, a + 1L] <- g11r_step(scenario, current, a)$reward / 12
    }
    fixed <- g11r_step(scenario, current, 1)
    current <- if (fixed$terminal) g11r_initial(scenario) else fixed$next_state
  }
  list(x = x, y = target)
}

# Layer parameter layout: 4x12 row-major weights, 12 biases;
# then 12x3 row-major weights, 3 biases.
g11r_oracle_unpack <- function(theta) {
  stopifnot(length(theta) == 99L)
  list(
    W1 = matrix(theta[1:48], 4, 12, byrow = TRUE),
    b1 = theta[49:60],
    W2 = matrix(theta[61:96], 12, 3, byrow = TRUE),
    b2 = theta[97:99]
  )
}

g11r_oracle_predict <- function(theta, x) {
  p <- g11r_oracle_unpack(theta)
  h <- tanh(sweep(x %*% p$W1, 2, p$b1, `+`))
  sweep(h %*% p$W2, 2, p$b2, `+`)
}

g11r_oracle_loss_gradient <- function(theta, x, y) {
  p <- g11r_oracle_unpack(theta)
  n <- nrow(x)
  h <- tanh(sweep(x %*% p$W1, 2, p$b1, `+`))
  predictions <- sweep(h %*% p$W2, 2, p$b2, `+`)
  error <- predictions - y
  d_output <- (2 / (n * ncol(y))) * error
  d_hidden <- (d_output %*% t(p$W2)) * (1 - h^2)
  gradient <- c(as.vector(t(t(x) %*% d_hidden)), colSums(d_hidden),
                as.vector(t(t(h) %*% d_output)), colSums(d_output))
  list(loss = mean(error^2), gradient = gradient)
}

g11r_oracle_rk4 <- function(theta, x, y, step = 0.1, eta = 2) {
  field <- function(p) -eta * g11r_oracle_loss_gradient(p, x, y)$gradient
  k1 <- field(theta)
  k2 <- field(theta + step * k1 / 2)
  k3 <- field(theta + step * k2 / 2)
  k4 <- field(theta + step * k3)
  theta + (step / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
}

g11r_verify_training_parity <- function(path = "reference/g11r_training_c23.csv",
                                        tolerance = 2e-10) {
  stopifnot(file.exists(path))
  fixture <- read.csv(path, stringsAsFactors = FALSE)
  stopifnot(identical(names(fixture),
                      c("scenario", "kind", "step", "index", "expected")))
  failures <- character()
  compared <- 0L
  max_error <- 0
  check <- function(case, kind, step, got, expected) {
    if (length(got) != length(expected) || !length(got)) {
      failures <<- c(failures, sprintf("%s/%s/%d: dimension mismatch", case, kind, step))
      return(invisible(NULL))
    }
    error <- max(abs(got - expected))
    if (!is.finite(error) || error > tolerance) {
      failures <<- c(failures,
                     sprintf("%s/%s/%d: max error %.12g", case, kind, step, error))
    }
    compared <<- compared + length(got)
    max_error <<- max(max_error, error)
  }
  for (scenario in g11r_names) {
    part <- fixture[fixture$scenario == scenario, , drop = FALSE]
    values <- function(kind, step) {
      selected <- part[part$kind == kind & part$step == step, , drop = FALSE]
      selected <- selected[order(selected$index), , drop = FALSE]
      selected$expected
    }
    data <- g11r_oracle_training_data(scenario)
    # C is sample-major, while R matrices use column-major storage.
    check(scenario, "input", 0, as.vector(t(data$x)), values("input", 0))
    check(scenario, "target", 0, as.vector(t(data$y)), values("target", 0))
    theta <- values("theta", 0) # exact C23 initial weights: no RNG ambiguity
    stopifnot(length(theta) == 99L)
    reference <- g11r_oracle_loss_gradient(theta, data$x, data$y)
    check(scenario, "gradient", 0, reference$gradient, values("gradient", 0))
    check(scenario, "loss", 0, reference$loss, values("loss", 0))
    for (step in 1:3) {
      theta <- g11r_oracle_rk4(theta, data$x, data$y)
      check(scenario, "theta", step, theta, values("theta", step))
      check(scenario, "loss", step,
            g11r_oracle_loss_gradient(theta, data$x, data$y)$loss,
            values("loss", step))
    }
    predictions <- g11r_oracle_predict(theta, data$x[1:3, , drop = FALSE])
    for (k in 1:3) {
      check(scenario, "prediction", k, predictions[k, ], values("prediction", k))
    }
  }
  cat(sprintf("G1.1-R independent neural R-C23 oracle: %d coordinates, max |diff| %.3g, %d failures\n",
              compared, max_error, length(failures)))
  if (length(failures)) stop(paste(failures, collapse = "\n"), call. = FALSE)
  invisible(list(compared = compared, max_error = max_error, failures = 0L))
}

g11r_verify_training_parity()

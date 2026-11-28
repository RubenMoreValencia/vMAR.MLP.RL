test_that("Bellman bootstraps truncation and freezes terminal values", {
  x <- matrix(c(0, 0, 1, 1), ncol = 1)
  next_x <- matrix(c(1, NA, 0, 0), ncol = 1)
  t <- vmar_mlp_rl_transitions(x, c(1, 2, 2, 1),
                               c(1, 2, -1, 5), next_x,
                               c(FALSE, TRUE, FALSE, FALSE),
                               c(FALSE, FALSE, TRUE, FALSE))
  q <- matrix(seq(0.1, 0.8, 0.1), ncol = 2, byrow = TRUE)
  next_q <- matrix(c(3, 9, NA, NA, -2, 4, -7, 5), ncol = 2, byrow = TRUE)
  allowed <- matrix(c(TRUE, FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, TRUE),
                    ncol = 2, byrow = TRUE)
  objective <- vmar_mlp_rl_targets(t, q, next_q, 0.5, allowed)
  expect_equal(objective$bellman, c(2.5, 2, 1, 7.5))
  expect_equal(as.vector(base::t(objective$full_targets)),
               c(2.5, 0.2, 0.3, 2, 0.5, 1, 7.5, 0.8))
  expect_equal(objective$mlp_loss,
               mean(objective$td_error^2) / 2)
  expect_error(vmar_mlp_rl_targets(t, q, next_q, 1.1, allowed))
})

test_that("portable policy has deterministic tie resolution and RNG", {
  state <- vmar_mlp_rl_seed(42)
  greedy <- vmar_mlp_rl_action(c(9, 9, -1), 0, state,
                               c(TRUE, TRUE, FALSE))
  expect_equal(greedy$action, 1L)
  exploratory <- vmar_mlp_rl_action(c(9, 9, -1), 1, greedy$state,
                                    c(TRUE, TRUE, FALSE))
  expect_true(exploratory$action %in% 1:2)
  expect_error(vmar_mlp_rl_seed(0))
})

test_that("replay is bounded and frozen evaluation cannot modify it", {
  position <- 0L
  env <- list(observation_width = 1L, action_count = 2L, max_steps = 4L,
              reset = function() { position <<- 0L; 0 },
              step = function(action) {
                if (action == 2L) position <<- position + 1L
                list(observation = as.numeric(position),
                     reward = if (position == 2L) 1 else -0.1,
                     terminated = position == 2L)
              })
  replay <- vmar_mlp_rl_replay(3, 1)
  wait <- vmar_mlp_rl_episode(env, function(obs) 1L, replay)
  expect_equal(wait$steps, 4L)
  expect_true(wait$truncated)
  expect_length(wait$replay$records, 3L)
  expect_true(wait$replay$records[[3L]]$truncated)
  learned <- vmar_mlp_rl_episode(env, function(obs) 2L)
  expect_true(learned$terminated)
  expect_equal(learned$total_reward, 0.9)
  expect_null(learned$replay)
  expect_length(replay$records, 0L)
})

test_that("frozen target remains separate during differential RK4", {
  online <- vMAR.MLP::vmar_mlp_create(c(1L, 2L),
                                      output_activation = "identity")
  online$theta[] <- 0
  target <- vmar_mlp_rl_sync_target(online)
  x <- matrix(0, nrow = 1, ncol = 1)
  t <- vmar_mlp_rl_transitions(x, 1L, 1, x, TRUE, FALSE)
  step <- vmar_mlp_rl_train_step(online, target, t,
                                 gamma = 0.9, step = 0.1, eta = 1)
  expect_true(step$network$theta[3L] > 0)
  expect_equal(target$theta, rep(0, length(target$theta)))
  expect_equal(step$trace$experiences, 1L)
  expect_equal(step$bellman, 1)
  expect_equal(step$trace$mlp_loss, 0.5)
  synced <- vmar_mlp_rl_sync_target(step$network, target)
  expect_equal(synced$theta, step$network$theta)
})

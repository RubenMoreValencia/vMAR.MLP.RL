# RStudio consumer: vMAR.MLP.RL 0.0.1

This R package is **not** a replacement for `vMAR.Core` or `vMAR.MLP`.
Install those two mathematical dependencies from their authoritative current
source trees before installing the RL consumer.

```r
install.packages(c("devtools", "testthat", "roxygen2"))
devtools::install("/absolute/path/vMAR.Core", upgrade = FALSE)
devtools::install("/absolute/path/vMAR.MLP/R-package", upgrade = FALSE)

setwd("/absolute/path/vMAR.MLP.RL/R")
devtools::document()   # Generate NAMESPACE and man/*.Rd from roxygen2
devtools::test()
devtools::check()      # Publication gate: 0 errors, 0 warnings, 0 notes
```

The shown dependency directories are *examples*; check the actual local R
package roots contain `DESCRIPTION` before installing. The `upgrade`
argument for `devtools::install()` is logical (`FALSE`), not the string
`"never"`.

For the independent native R–C23 fixture, build `C23/`, run its
`vmar_mlp_rl_public_fixture` executable and set
`VMAR_MLP_RL_C23_FIXTURE` to the absolute path of its CSV output before
`devtools::test()`. If no fixture is configured, the parity test is skipped
and MUST NOT be presented as passed.

Indices are one-based in R. Physical termination prevents Bellman
bootstrapping, while artificial truncation does not. Replay memory and
vMAR's internal dynamic neural memory remain separate.

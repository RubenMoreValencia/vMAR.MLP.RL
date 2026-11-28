# G1.1-R — Formal scientific and functional consolidation

**Project:** DSNeuralRNAS / vMAR / vMAR.MLP  
**Author:** Rubén Alexander More Valencia  
**Status:** Approved within the declared experimental scope; pending integration into the public vMAR.MLP repository.  
**Date:** 2026-11-24

## Decision

G1.1-R recovered two **general** neural consumers from the historical
DSNeuralRNAS.MLP and DSNeural-STD2 projects: action-value evaluation and
temporal-window preparation. The vMAR mathematical core and vMAR.MLP neural
core were preserved. The five additional systems are illustrative
**consumers**, not new public mathematical primitives.

This closes the selected recovery/correspondence scope. It does **not** claim
that all historical algorithms, applications or book concepts have been ported.
In particular, neither general reinforcement learning nor meta-learning is
implemented by G1.1-R.

## Evidence recorded from the investigator's executions

| Gate | Evidence | Decision |
| --- | --- | --- |
| Existing C23 contracts | 5/5 CTests, including recovery R-C23 parity | PASS, reported |
| Existing R package 0.1.3 | 79 testthat assertions; R CMD check 0 ERROR/WARNING/NOTE | PASS, reported |
| Recovery operators | Independent R-C23 oracle: 68 coordinates | PASS, reported |
| Applied decisions | Learned accuracy 1.0; mean regret 0; fixed regret 0.17454545 | Synthetic representative evidence only |
| Applied temporal | RMSE 0.09262466 vs persistence 0.09413765 | Relative improvement 1.607215%, one scenario |
| Five example consumers C23 | AppleClang 17, 1/1 CTest | PASS, reported |
| Ten consumer summaries R-C23 | CSV generated in R; 2/2 CTests | PASS, reported |
| Five neural C23 consumers | Linked production vMAR/vMAR.MLP C23, learned-policy study executed | PASS, reported |
| Neural mathematical oracle | 2,465 coordinates, maximum absolute error 2.78e-17, 0 failures | PASS, reported |

The last oracle verifies **three fixed RK4 updates** of a 4-12-3 model in five
cases, not every training trajectory of the ecosystem. The R oracle is an
independent mathematical reference rather than a direct invocation of every
function of the installed vMAR.MLP R package.

## Scope boundaries

1. Values learned from immediate rewards are **not** general RL state-action
   values or proof of effective sequential decision-making.
2. The five neural experiments have mixed results: learned control improves
   the regime example but fails to surpass fixed baselines in the others.
3. Holdout samples can share states across synthetic generated streams;
   perturbation/generalization claims require another design.
4. Phenomenon time, optimizer time, neural memory and experience history are
   four distinct objects and must remain distinguishable in future APIs.
5. The public library must not acquire application-specific reward functions,
   reservoir physics, game rules or visualization dependencies.
6. Formal API additions require roxygen2, testthat, R CMD check, CTest,
   versioning and numerical parity fixtures.

## Incorporation decision

**Public vMAR.MLP C23/R:** retain existing tested action-evaluation and
temporal-window recovery operators, with their validated API and tests.

**Examples:** incorporate the five `g11r_examples` scenarios as a standalone
examples subtree, using the production vMAR.MLP library through an optional
adapter. Do not merge its `simulation.h` into public headers.

**Documentation:** publish this dossier, R-C23 parity instructions, scientific
limitations, API dependency boundaries, reproducibility commands and license
review. Keep the historical projects independent and properly attributed.

## Closure and forward dependency

G1.1-R does not wait for RL or vMAR.ML. The next development activity may
formally specify RL on top of the consolidated vMAR.MLP interface. After that,
the historical `ML.DSNeuralRNAS` capabilities can be classified as the basis
of an **independent** vMAR.ML C23/R library. No circular dependency between
vMAR.MLP.RL and vMAR.ML is permitted.

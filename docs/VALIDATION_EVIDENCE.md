# Validation register — observed vs. pending

## Additional release-folder validation (Linux GCC, 2026-11-28)

The prepared source folder was tested by directly linking the current
available vMAR and vMAR.MLP C sources with the candidate RL sources into a
Linux C23 shared library. The public `test_rl_public.c` executable passed;
`python -m unittest discover` passed **5/5** real native-backed tests with
no skips. This checks the native shared ABI and consumption, but is **not** a
substitute for the pending clean CMake install/export check or the author-run
R `devtools::check()` on the exact final folder.

The following numbers are preserved from the investigator's Lion/RStudio
logs, not fabricated reruns in the preparation environment.

| Evidence | Observed result | Scope |
| --- | --- | --- |
| vMAR.MLP.RL C23 native contracts | 6/6 CTest passed | macOS AppleClang 17, including dependency tests |
| vMAR.MLP.RL R package check | 0 errors, 0 warnings, 0 notes | RStudio, package `0.0.1` |
| R contract/parity tests | 24 passed; 0 skipped | public RL C23 fixture configured |
| G1.1-R retrieval parity | 68 coords, 0 mismatches | R–C23 |
| Independent neural training parity | 2465 coords, max 2.78e-17 | R–C23 |
| RL02 full training parity | max 4.990e-13, parameter max 1.110e-16 | R–C23 |
| Dynamic two-system parity | max 2.684732e-10 | R–C23 |
| Python full consumer tests | 5 test functions passed on macOS, and 5 locally after repository reorganization | macOS `.dylib` plus local C23 shared ABI compiled with strict compiler flags |

## Negative outcomes remain primary scientific evidence

| Scenario | Fixed reward | Reference reward | Learned reward |
| --- | ---: | ---: | ---: |
| Delayed-reward chain | -0.60 | 0.90 | 0.90 |
| Reservoir / perturbed initial state | -9.36 | -10.84 | -9.36 |
| Factory / perturbed initial state | -19.20 | -8.40 | -24.80 |

The factory learner is **worse** than both comparisons; reservoir only
matches the fixed policy. Scientific correspondence does **not** establish
advantage over benchmarks, robust generalization, or demonstrated benefit
from neuronal memory and control. Testing beyond these validated cases is
needed before general effectiveness claims.

## Remaining publication gates

1. **Completed in the investigator's supplied macOS logs:** the shared
   `libvmar_mlp_rl.dylib` built and Python passed all five test functions.
   The reorganized stand-alone `C23/` repository layout should still be
   smoke-tested once after downloading the final GitHub folder.
2. Confirm the exact authoritative current vMAR.MLP source tree is used;
   do not overwrite it with the historical ZIP snapshot.
3. Confirm owner contact and destination GitHub repository/branch, inspect
   redistribution rights of the historical consumer sources, and verify
   `CMake --install` + `find_package(vMARMLPRL)` in a clean consumer.
4. Generate and commit authoritative `.Rd` files with local roxygen2, then
   re-run `devtools::check()` with zero notes, as already reported for the
   earlier RC.
5. Verify exported symbols on macOS (`nm -gU libvmar_mlp_rl.dylib`) and
   platform-specific installation paths. No tag/push has been performed.

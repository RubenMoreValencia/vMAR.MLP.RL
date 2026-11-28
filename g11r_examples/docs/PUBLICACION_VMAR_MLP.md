# Publication handoff for vMAR.MLP

**Purpose:** non-destructive, reviewable integration into the investigator's
current `vMAR.MLP` C23 and `vMAR.MLP` R repositories.

## Source-of-truth warning

The supplied project snapshot predates the **approved** G1.1-R recovery files
(`src/recovery.c`, `tests/test_recovery_parity.c`, R 0.1.3 equivalents).
The investigator's macOS copies produced the authoritative PASS evidence.
**Do not overwrite the current repositories with the historical ZIP.**
This handoff does not purport to contain a complete newer vMAR.MLP checkout.

## Recommended repository layout

```text
vMAR.MLP/
  include/vmar_mlp/              # existing public API, unchanged by examples
  src/                           # existing implementations, including recovery
  tests/                         # existing contract and parity tests
  reference/                     # approved independent numeric fixtures
  examples/
    g11r/                        # contents of this g11r_examples folder
      CMakeLists.txt
      include/ adapters/ src/ tests/ R/ reference/ docs/
  docs/
    G11R_CIERRE_FORMAL.md
    ESPECIFICACION_RL_PRELIMINAR.md
    CLASIFICACION_ML_HISTORICA.md
```

`examples/g11r` is **standalone**: its top-level CMake definition remains
independent. It must not be added to vMAR.MLP's primary `add_library()` source
list, nor installed as part of the public API. Its optional neural mode uses
`-DG11R_VMAR_MLP_SOURCE_DIR=<absolute existing sibling path>` or an installed
`vMARMLP` package. Do **not** call `add_subdirectory(examples/g11r)` from
vMAR.MLP unless first resolving recursive target creation of `vmar_mlp`.

### C23 build from the copied example directory

```sh
cmake -S examples/g11r -B build-g11r-examples -DCMAKE_BUILD_TYPE=Debug
cmake --build build-g11r-examples
ctest --test-dir build-g11r-examples --output-on-failure
```

Neural source mode in a repository-local example must point back to the actual
`vMAR.MLP` source root; if using a sibling clone, prefer `CMAKE_PREFIX_PATH`
with an independently installed package to avoid a recursive CMake project.

### RStudio sequence

```r
setwd("/absolute/path/to/vMAR.MLP/examples/g11r")
source("R/test_examples.R")
source("R/generate_parity.R")
source("R/test_train_parity.R")  # after generating the C23 training fixture
```

Reconfigure CMake after fixture generation so the optional numeric CTest is
registered. Store authoritative fixtures as deliberate versioned test data;
avoid checking in build directories or private macOS paths.

## Documentation and release hygiene

1. Confirm the **current** recovery API headers, `src/recovery.c`, `NAMESPACE`,
   roxygen2 `.Rd` and tests are present and synchronized; never reconstruct
   them from this package.
2. Run C23 CTest for the library and examples separately, then R `devtools::test()`
   and `devtools::check()` for the `vMAR.MLP` R package.
3. Keep the 68-coordinate recovery fixture, 10-row scenario fixture and
   2,465-coordinate neural oracle identified as different **scope** tests.
4. Use a stable release tag only after checks succeed in the actual target
   repository, review license compatibility, dependency version bounds,
   `CITATION.cff`, README and changelog.
5. Publish `vMAR.MLP` C23 as a static or shared CMake library as appropriate;
   Python/R consumers should use an explicitly versioned C ABI wrapper, not
   assume direct ABI compatibility with every internal struct.
6. List application/game rewards as examples, not as generally optimal RL
   algorithms. Negative learned-policy outcomes are part of the evidence.

## Release decision

**Prepared for repository review, not pushed or released.** The repository
owner should review this subtree and the current authoritative production
checkout before performing the integration and publication.

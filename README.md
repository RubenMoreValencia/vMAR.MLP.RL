# vMAR.MLP.RL — Experimental reinforcement learning with differential neural networks

**Author:** Rubén Alexander More Valencia · **DSNeuralRNAS research ecosystem**  
**GitHub review candidate:** `0.0.1` · **License:** MIT · **Language of public mathematical contracts:** English

> **Publication status.** This folder is an uploadable source distribution, not a
> previously published repository or a certified stable release. Before creating
> a GitHub tag, complete the explicit gates in
> [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md). The R maintainer
> address is deliberately left for the author to approve. No clinical or
> universally optimal RL policy is claimed.

This optional extension builds on the independent C23 cores [vMAR](https://github.com/RubenMoreValencia/vMAR) and `vMAR.MLP`, preserving their integration, neuronal memory, control, and tracing contracts. It provides reusable RL mathematical operations and practical **C23, R, and Python** consumers. Python delegates numerical work and the five example environments to the native C23 shared library rather than recreating neural integrators.

## Architecture and directories

| Directory | Contents | Entry point |
| --- | --- | --- |
| `C23/` | static `vmar::mlp_rl`, shared `vmar::mlp_rl_shared`, versioned FFI | `include/vmar_mlp_rl/rl.h`, `ffi.h` |
| `R/` | standalone R package, roxygen2 APIs, testthat | `DESCRIPTION`, `R/` |
| `python/` | full RL Python consumer using C23 `ctypes` | `src/vmar_mlp_rl/`, `examples/` |
| `g11r_examples/` | native RL algorithms, five dynamic environments, parity fixtures/studies | `src/`, `include/`, `tests/` |
| `docs/` | mathematical contracts, functionality matrix and scientific evidence | `API_MATRIX.md`, `VALIDATION_EVIDENCE.md` |

**Dependencies:** `vMAR` C23 and `vMAR.MLP` C23 are independently maintained. The R package also requires installed `vMAR.MLP` R and its `vMAR.Core` dependency. The Python package requires the C23 shared library; there is no independent Python integrator.

## Mathematical contracts

For transitions \((s,a,r,s',d,\tau)\), one-step fitted Q targets are

\[
y = r + \gamma(1-d)\max_{a'\in A(s')}Q_{\theta^-}(s',a').
\]

Physical termination \(d=1\) removes the bootstrap; artificial truncation \(\tau=1\) does **not** remove it. The supervised MLP target vector changes only at the selected action. The online network evolves through existing differential Euler/RK4 training; the target network stays frozen until explicitly synchronized. Replay history is **not** vMAR's differentiable neuronal memory. Python/C23 action indices start at 0, R indices at 1.

## 1. CLion / macOS build

Clone or place sibling source directories as:

```text
vMAR_Proyecto/
  vMAR/
  vMAR.MLP/
  vMAR.MLP.RL/
```

From the `vMAR.MLP.RL` repository root:

```sh
cmake -S C23 -B build-vmar-mlp-rl \
  -DCMAKE_BUILD_TYPE=Debug \
  -DVMAR_MLP_RL_BUILD_SHARED=ON \
  -DVMAR_MLP_RL_MLP_SOURCE_DIR="$(pwd)/../vMAR.MLP"
cmake --build build-vmar-mlp-rl
ctest --test-dir build-vmar-mlp-rl --output-on-failure
```

This builds `libvmar_mlp_rl.a` and `libvmar_mlp_rl.dylib`. Existing upstream vMAR.MLP test executables are also built. Optional external R–C23 fixtures must be generated independently and are **not** counted as passed when absent.

## 2. RStudio package

In RStudio, open the `R/` directory as the package root. Install the current **authoritative** `vMAR.Core` and `vMAR.MLP` R dependencies first:

```r
setwd("/absolute/path/to/vMAR.MLP.RL/R")
devtools::document()
devtools::test()
devtools::check()
```

To enable the public C23 parity fixture, generate it from the C23 executable and set `VMAR_MLP_RL_C23_FIXTURE` to its absolute CSV path. See `R/README.md` or `R/tests/testthat/test-parity.R`.

## 3. Python full consumer: installation and first example

```sh
python3 -m pip install -e python
export VMAR_MLP_RL_LIBRARY="$(pwd)/build-vmar-mlp-rl/libvmar_mlp_rl.dylib"
python3 -m unittest discover -s python/tests -v
python3 python/examples/complete_consumer.py
```

An initial neural training example (after setting the library path):

```python
from vmar_mlp_rl import NativeLibrary, Network, ReplayBuffer, Transition, FittedQAgent

engine = NativeLibrary()
with Network(engine, (3, 6, 2), ("tanh", "identity"), seed=11) as online:
    with online.copy() as target:
        history = ReplayBuffer(20, observation_width=3, action_count=2)
        history.append(Transition((1., 0., 0.), 1, 1., None, True))
        learner = FittedQAgent(online, target, target_period=3)
        for _ in range(6):
            print(learner.update(history))
        print("Frozen evaluation decision:", learner.greedy_policy((1., 0., 0.)))
```

Use `Scenario(engine, "factory")`, `Scenario(engine, "reservoir")`, etc., with `run_episode` to reproduce the five C23 scenarios. The `python/README.md` documents all Python functional groups, including gradients, masks, RNG, frozen evaluations, replay and parameter traces.

## 4. Native C23 and R examples

- `C23/tests/test_rl_public.c`: validated examples for public Bellman, masks and policies.
- `g11r_examples/src/rl_study.c`: chain decision-training study.
- `g11r_examples/src/rl_dynamic_study.c`: independent dynamic environments.
- `R/tests/testthat/test-contracts.R`: executable R examples.
- `R/` roxygen2 blocks provide parameter/return documentation (`devtools::document()` generates `man/*.Rd`).

## Scientific evidence and limitations

Previously reported macOS results: 6/6 C23 tests, 5/5 Python tests, R `devtools::check()` **0 errors / 0 warnings / 0 notes**. The independent RL02 R–C23 neural trajectory parity reached maximum coordinate difference about `4.99e-13` on the checked fixture. See `docs/VALIDATION_EVIDENCE.md` for dates, case boundaries and observed-versus-pending distinctions.

| Application | Fixed | One-step reference | Learned |
| --- | ---: | ---: | ---: |
| Delayed-reward chain | −0.60 | 0.90 | 0.90 |
| Reservoir (perturbed state) | −9.36 | −10.84 | −9.36 |
| Factory (perturbed state) | −19.20 | −8.40 | **−24.80** |

The factory learning outcome is **worse** than the fixed baseline. Numerical correspondence is not evidence of universal policy improvement, stability or generalized advantage of memory/control mechanisms.

## Publication and citation

See `LICENSE`, `CITATION.cff`, `NEWS.md`, `docs/API_MATRIX.md` and `docs/VALIDATION_EVIDENCE.md`. API `0.0.1` is a **review candidate**, not a 1.0-compatible ABI promise. The R `DESCRIPTION` still has a provisional maintainer email; the repository owner must replace it with an approved real contact before tagging a public release. No current `vMAR` or `vMAR.MLP` source should be overwritten by older archives.

For a fresh Google Colab/Linux consumer, see
[`docs/COLAB_AND_PYTHON.md`](docs/COLAB_AND_PYTHON.md). A reproducible
scientific interpretation (including the negative factory result) is in
[`docs/SCIENTIFIC_RESULTS.es.md`](docs/SCIENTIFIC_RESULTS.es.md).

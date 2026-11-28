# Consumer quick start: C23, R and Python

## C23

Public headers: `C23/include/vmar_mlp_rl/rl.h` and `ffi.h`.
Link the installed CMake target `vmar::mlp_rl` for static native access,
or `vmar::mlp_rl_shared` to load the ABI from a foreign-language runtime.
Use a 0-based action index and ensure caller-owned arrays match the declared
sample-major dimensions. Start with `C23/tests/test_rl_public.c` for working
target construction and epsilon-greedy selection. ABI version is `1`.

## RStudio

Open `R/`, install the current authoritative `vMAR.MLP` R package, and run:

```r
devtools::document()
devtools::test()
devtools::check()
source("examples/quickstart.R")
```

The R example exercises transition validation, Bellman/full-width targets,
and deterministic portable action selection; R uses 1-based indices.

## Python

After building C23 with `VMAR_MLP_RL_BUILD_SHARED=ON`:

```sh
python3 -m pip install -e python
export VMAR_MLP_RL_LIBRARY="$(pwd)/build-vmar-mlp-rl/libvmar_mlp_rl.dylib"
python3 python/examples/complete_consumer.py
```

The Python package exposes the full **RL distribution** functionality:
native configurable MLPs, prediction, gradients, Euler/RK4 differential
updates, target networks, Bellman masks, episodes, replay, policies, traces,
and native scenarios. It is deliberately not a Python binding for every
unrelated vMAR memory/control API.

## Interpretation

The fixed policy, one-step reference and learned policy are distinct
benchmarks. The reference is not necessarily globally optimal. See
`VALIDATION_EVIDENCE.md` for the negative factory outcome and the previous
independent R–C23 mathematical parity evidence.

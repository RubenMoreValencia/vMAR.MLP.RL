# vMAR.MLP.RL C23 optional ABI (candidate 0.0.1)

This is an optional, separately installable `vmar::mlp_rl` CMake target
that depends on `vmar::mlp` and retains the existing vMAR numerical core.
Public C23 declarations are in `include/vmar_mlp_rl/rl.h`.

The target currently compiles and links the validated general consumer
implementation in `../../g11r_examples`, using one ABI facade translation
unit; it does not duplicate Bellman or integrator algorithms.

The v0.0.1 facade intentionally exports only Bellman targets, output-averaged
MLP targets, portable epsilon-greedy action selection and frozen-target
batch training. Public C23 replay buffer, environment callbacks, architecture
introspection and automatic target synchronisation require a separate
ownership/ABI decision before stable publication. Their experimental
implementations remain available in the independent consumer.

See `../README.md` for Lion builds, RStudio tests and release gates.
# Shared-library Python interface (ABI v1)

Enable `-DVMAR_MLP_RL_BUILD_SHARED=ON` (default) when configuring CMake.
This builds the static `vmar::mlp_rl` target and the shared
`vmar::mlp_rl_shared` target (`libvmar_mlp_rl.dylib` on macOS).
The public FFI header is `include/vmar_mlp_rl/ffi.h` and supports
configurable networks, parameters, predictions, gradients,
Euler/RK4 steps, frozen-target batches, scenario transition/ref policies.

`vMAR.MLP.RL.Python` wraps these with full RL orchestration and examples.
The exposed opaque handles are caller-owned; do not serialize raw pointers.
The shared ABI returns version 1, and is experimental until tested on the
maintainer's macOS source tree.


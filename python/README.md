# Python consumer for the complete vMAR.MLP.RL experimental distribution

The `vmar_mlp_rl` Python module exposes every functional family in this
distribution: finite Bellman targets and action masks; full MLP targets;
seeded epsilon-greedy decisions; configurable native MLP inference,
parameters, gradients, Euler/RK4 differential learning; frozen target-network
updates; replay memory; episodes with termination/truncation; training and
parameter trajectories; and all five existing C23 systems-dynamics scenarios.

The numerical engine and scenario transitions execute in the **C23 shared
library**. Python performs high-level orchestration only. It does *not* offer
bindings to all the unrelated, internal APIs of the vMAR/vMAR.MLP kernels.

## macOS (Lion) build

From the `vMAR.MLP.RL` repository root (with the separately cloned
`vMAR.MLP` and `vMAR` as siblings):

```sh
cmake -S C23 -B build-vmar-mlp-rl \
  -DCMAKE_BUILD_TYPE=Debug -DVMAR_MLP_RL_BUILD_SHARED=ON \
  -DVMAR_MLP_RL_MLP_SOURCE_DIR="/Users/rubenmorevalencia/Desktop/vMAR_Proyecto/vMAR.MLP"
cmake --build build-vmar-mlp-rl
python3 -m pip install -e python
export VMAR_MLP_RL_LIBRARY="$(pwd)/build-vmar-mlp-rl/libvmar_mlp_rl.dylib"
python3 -m unittest discover -s python/tests -v
python3 python/examples/complete_consumer.py
```

On Linux use `libvmar_mlp_rl.so` and on Windows a compatible `.dll`. The
native library must be compiled for the **same CPU architecture** as Python.
If CMake emits the dylib in a configuration subfolder, locate it in the build
directory and set `VMAR_MLP_RL_LIBRARY` to the actual absolute path.

## API overview

```python
from vmar_mlp_rl import NativeLibrary, Network, ReplayBuffer, Transition, FittedQAgent

native = NativeLibrary()
with Network(native, (3, 8, 2), ("tanh", "identity"), seed=17) as online:
    with online.copy() as frozen_target:
        replay = ReplayBuffer(128, observation_width=3, action_count=2)
        replay.append(Transition((0., 1., 0.), 1, 1., None, True))
        agent = FittedQAgent(online, frozen_target, gamma=.9, target_period=5)
        print(agent.update(replay))
        print(agent.greedy_policy((0., 1., 0.)))
```

Actions use **0-based C/Python indices**; the R consumer uses R's 1-based
indices. Experience replay is separate from neuronal dynamic memory. This
is an experimental API, not a claim of policy optimality. Frozen-policy
evaluation never calls the training function or mutates model parameters.

See `../docs/API_MATRIX.md` for complete contracts and `../docs/VALIDATION_EVIDENCE.md`
for the reported negative factory result and independent R–C23 comparisons.

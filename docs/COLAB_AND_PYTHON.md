# Python and Google Colab — complete RL consumer / Consumidor RL completo

The repository intentionally keeps three independent layers: `vMAR` for native
integration, `vMAR.MLP` for neural networks, and `vMAR.MLP.RL` for RL episodes,
replay, Bellman targets, frozen networks and evaluation. Python calls the
published C23 ABI; it does not approximate the numerical implementation.

## Google Colab from a clean runtime

Execute these shell commands in **one Colab code cell** (`%%bash`) *after*
publishing all three repositories in the same GitHub account:

```bash
%%bash
set -euo pipefail
apt-get -qq update >/dev/null
apt-get -qq install -y cmake build-essential >/dev/null
git clone --depth 1 https://github.com/RubenMoreValencia/vMAR.git /content/vMAR
git clone --depth 1 https://github.com/RubenMoreValencia/vMAR.MLP.git /content/vMAR.MLP
git clone --depth 1 https://github.com/RubenMoreValencia/vMAR.MLP.RL.git /content/vMAR.MLP.RL
cmake -S /content/vMAR.MLP.RL/C23 -B /content/build-vmar-mlp-rl \
  -DCMAKE_BUILD_TYPE=Release -DVMAR_MLP_RL_BUILD_SHARED=ON \
  -DVMAR_MLP_RL_MLP_SOURCE_DIR=/content/vMAR.MLP
cmake --build /content/build-vmar-mlp-rl --parallel 2
python -m pip install -q /content/vMAR.MLP.RL/python
```

In the next **Python code cell**:

```python
import os
os.environ["VMAR_MLP_RL_LIBRARY"] = "/content/build-vmar-mlp-rl/libvmar_mlp_rl.so"

from vmar_mlp_rl import NativeLibrary, Network, ReplayBuffer, Transition, FittedQAgent

engine = NativeLibrary()
with Network(engine, (3, 8, 2), ("tanh", "identity"), seed=17) as online:
    with online.copy() as target:
        replay = ReplayBuffer(32, observation_width=3, action_count=2)
        replay.append(Transition((1., 0., 0.), 1, 1., None, True))
        learner = FittedQAgent(online, target, gamma=0.9, target_period=3)
        for step in range(6):
            print(step, learner.update(replay))
        print("Frozen decision:", learner.greedy_policy((1., 0., 0.)))
```

Use the `python/examples/complete_consumer.py` file for all the five C23
simulation environments, gradients, training and parameter traces. The
`python/README.md` documents the Python class contracts.

## Before GitHub publication: local archive

Until the repository exists, upload the complete `vMAR.MLP.RL` folder or its
ZIP to Colab, together with up-to-date **sibling** vMAR and vMAR.MLP source
trees. Extract them to `/content` using Colab's upload/Drive interface;
replace the three `git clone` commands above with those extracted paths.
The remaining build, pip and Python commands are identical. Do not use an
old `vMAR.MLP` archive as a replacement for the current published core.

## Contracts / Contratos esenciales

- C23 and Python action indices are zero-based; R indices are one-based.
- A **terminated** transition disables bootstrap. A **truncated** transition
  preserves bootstrap unless it is also terminated (the R validation rejects
  both flags together).
- Replay is experience storage and never replaces the dynamic neuronal memory.
- A frozen evaluation never mutates the online or target parameters.
- Explicit `sync_from` copies network parameters; the target network must
  share identical layer widths and activation functions.
- Python must load the native shared library compiled for its CPU/OS.

## macOS (CLion) quick commands

```sh
cmake -S C23 -B build-vmar-mlp-rl -DCMAKE_BUILD_TYPE=Debug \
  -DVMAR_MLP_RL_BUILD_SHARED=ON \
  -DVMAR_MLP_RL_MLP_SOURCE_DIR="$(pwd)/../vMAR.MLP"
cmake --build build-vmar-mlp-rl
ctest --test-dir build-vmar-mlp-rl --output-on-failure
python3 -m pip install -e python
export VMAR_MLP_RL_LIBRARY="$(pwd)/build-vmar-mlp-rl/libvmar_mlp_rl.dylib"
python3 -m unittest discover -s python/tests -v
python3 python/examples/complete_consumer.py
```

The corresponding RStudio procedure is documented in `../R/README.md`.

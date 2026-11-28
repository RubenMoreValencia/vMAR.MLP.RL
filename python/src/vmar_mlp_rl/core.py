"""Full RL distribution consumer via the versioned C23 shared-library ABI.

Physics and the differential neural integrator live in C23. Python owns
high-level replay orchestration and immutable episode/learning records.
Python action indexes are zero-based, as in C23; R uses one-based indexes.
"""
from __future__ import annotations

import ctypes as C
import ctypes.util
from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

ACTIVATIONS = {"tanh": 1, "sigmoid": 2, "identity": 3, "softplus": 4,
               "relu": 5, "leaky_relu": 6}
INTEGRATORS = {"euler": 1, "rk4": 2}
SCENARIOS = {"explorer": 0, "reservoir": 1, "regime_detection": 2,
             "factory": 3, "rescue": 4}


def _finite_vector(values: Sequence[float], width: int, name: str) -> tuple[float, ...]:
    try:
        values = tuple(float(x) for x in values)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must be a numeric vector") from err
    if len(values) != width or not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} must have {width} finite coordinates")
    return values


def _matrix(rows: Sequence[Sequence[float]], cols: int, name: str):
    if not rows:
        raise ValueError(f"{name} must contain at least one sample")
    flat = [v for row in rows for v in _finite_vector(row, cols, name)]
    return (C.c_double * len(flat))(*flat)


@dataclass(frozen=True)
class Transition:
    observation: tuple[float, ...]
    action: int
    reward: float
    next_observation: Optional[tuple[float, ...]]
    terminated: bool
    truncated: bool = False


@dataclass(frozen=True)
class EpisodeResult:
    steps: int
    total_reward: float
    terminated: bool
    truncated: bool
    trace: tuple[dict, ...]


class _CTransition(C.Structure):
    _fields_ = [("observation", C.POINTER(C.c_double)),
                ("action", C.c_size_t), ("reward", C.c_double),
                ("next_observation", C.POINTER(C.c_double)),
                ("terminated", C.c_int), ("truncated", C.c_int)]


class _RNG(C.Structure):
    _fields_ = [("state", C.c_uint32)]


def _bind(lib, name, argtypes, result):
    fun = getattr(lib, name)
    fun.argtypes = argtypes
    fun.restype = result
    return fun


class NativeLibrary:
    """Load C23 shared library; no global Python RNG or duplicate integrator."""

    def __init__(self, path: Optional[str] = None):
        resolved = path or os.getenv("VMAR_MLP_RL_LIBRARY")
        if not resolved:
            resolved = ctypes.util.find_library("vmar_mlp_rl")
        if not resolved:
            raise FileNotFoundError(
                "Set VMAR_MLP_RL_LIBRARY to libvmar_mlp_rl.dylib/.so/.dll")
        self.path = str(resolved)
        self._lib = C.CDLL(self.path)
        dp = C.POINTER(C.c_double)
        up = C.POINTER(C.c_ubyte)
        sp = C.POINTER(C.c_size_t)
        ip = C.POINTER(C.c_int)
        self._version = _bind(self._lib, "vmar_mlp_rl_ffi_version", [], C.c_uint)
        if self._version() != 1:
            raise RuntimeError("Unsupported vMAR.MLP.RL FFI ABI version")
        self._create = _bind(self._lib, "vmar_mlp_rl_ffi_create",
                             [sp, C.c_size_t, ip, C.c_uint64], C.c_void_p)
        self._free = _bind(self._lib, "vmar_mlp_rl_ffi_free", [C.c_void_p], None)
        self._nin = _bind(self._lib, "vmar_mlp_rl_ffi_input_width", [C.c_void_p], C.c_size_t)
        self._nout = _bind(self._lib, "vmar_mlp_rl_ffi_output_width", [C.c_void_p], C.c_size_t)
        self._nparam = _bind(self._lib, "vmar_mlp_rl_ffi_parameter_count", [C.c_void_p], C.c_size_t)
        self._get = _bind(self._lib, "vmar_mlp_rl_ffi_get_parameters",
                          [C.c_void_p, dp, C.c_size_t], C.c_int)
        self._set = _bind(self._lib, "vmar_mlp_rl_ffi_set_parameters",
                          [C.c_void_p, dp, C.c_size_t], C.c_int)
        self._predict = _bind(self._lib, "vmar_mlp_rl_ffi_predict", [C.c_void_p, dp, dp], C.c_int)
        self._loss_gradient = _bind(self._lib, "vmar_mlp_rl_ffi_loss_gradient",
                                    [C.c_void_p, dp, dp, C.c_size_t, dp, dp], C.c_int)
        self._supervised = _bind(self._lib, "vmar_mlp_rl_ffi_supervised_step",
                                 [C.c_void_p, dp, dp, C.c_size_t, C.c_int,
                                  C.c_double, C.c_double, C.c_double], C.c_int)
        self._sync = _bind(self._lib, "vmar_mlp_rl_ffi_sync_target",
                           [C.c_void_p, C.c_void_p], C.c_int)
        self._train = _bind(self._lib, "vmar_mlp_rl_ffi_train_batch",
                            [C.c_void_p, C.c_void_p, C.POINTER(_CTransition),
                             C.c_size_t, up, C.c_double, C.c_int, C.c_double,
                             C.c_double, C.c_double], C.c_int)
        self._bellman = _bind(self._lib, "vmar_mlp_rl_bellman_targets",
                              [C.POINTER(_CTransition), C.c_size_t, dp,
                               C.c_size_t, up, C.c_double, dp], C.c_int)
        self._full = _bind(self._lib, "vmar_mlp_rl_full_targets",
                           [C.POINTER(_CTransition), C.c_size_t, dp,
                            C.c_size_t, dp, dp], C.c_int)
        self._seed = _bind(self._lib, "vmar_mlp_rl_seed", [C.POINTER(_RNG), C.c_uint32], C.c_int)
        self._action = _bind(self._lib, "vmar_mlp_rl_action",
                             [dp, up, C.c_size_t, C.c_double,
                              C.POINTER(_RNG), sp], C.c_int)
        self._s_initial = _bind(self._lib, "vmar_mlp_rl_ffi_scenario_initial",
                                [C.c_int, dp, C.POINTER(C.c_uint)], C.c_int)
        self._s_step = _bind(self._lib, "vmar_mlp_rl_ffi_scenario_step",
                             [C.c_int, dp, C.c_uint, C.c_size_t, dp,
                              C.POINTER(C.c_uint), dp, ip], C.c_int)
        self._s_ref = _bind(self._lib, "vmar_mlp_rl_ffi_scenario_reference",
                            [C.c_int, dp, C.c_uint, sp], C.c_int)

    def _transitions(self, transitions, width, actions):
        if not transitions:
            raise ValueError("At least one experience is required")
        buffers, records = [], []
        for t in transitions:
            if not isinstance(t, Transition) or not isinstance(t.action, int) or not 0 <= t.action < actions:
                raise ValueError("Invalid transition or action")
            if not math.isfinite(t.reward) or (t.terminated and t.truncated):
                raise ValueError("Invalid reward or termination flags")
            obs = (C.c_double * width)(*_finite_vector(t.observation, width, "observation"))
            buffers.append(obs)
            if t.next_observation is None:
                if not t.terminated:
                    raise ValueError("Nonterminal transition needs a next observation")
                next_p = C.POINTER(C.c_double)()
            else:
                next_obs = (C.c_double * width)(*_finite_vector(t.next_observation, width, "next observation"))
                buffers.append(next_obs)
                next_p = C.cast(next_obs, C.POINTER(C.c_double))
            records.append(_CTransition(obs, t.action, t.reward, next_p,
                                        int(t.terminated), int(t.truncated)))
        return (_CTransition * len(records))(*records), buffers

    @staticmethod
    def _mask(mask, rows, cols):
        if mask is None:
            return None
        if len(mask) != rows or any(len(row) != cols for row in mask):
            raise ValueError("Action mask has invalid dimensions")
        return (C.c_ubyte * (rows * cols))(*(int(bool(x)) for row in mask for x in row))

    def bellman_targets(self, transitions, next_scores, gamma, next_allowed=None):
        rows = list(transitions)
        if not next_scores or len(next_scores) != len(rows):
            raise ValueError("Next action scores must match transitions")
        actions = len(next_scores[0])
        if not actions:
            raise ValueError("At least one action is required")
        # Buffer content for terminal rows is deliberately ignored by C.
        scores = []
        for i, row in enumerate(next_scores):
            if len(row) != actions:
                raise ValueError("Inconsistent Q dimensions")
            for v in row:
                value = float(v)
                if not rows[i].terminated and not math.isfinite(value):
                    raise ValueError("Nonfinite next action value")
                scores.append(value)
        width = len(rows[0].observation)
        ts, keepalive = self._transitions(rows, width, actions)
        # Keep the observation arrays alive until the native call finishes.
        c_scores = (C.c_double * len(scores))(*scores)
        mask = self._mask(next_allowed, len(rows), actions)
        out = (C.c_double * len(rows))()
        if self._bellman(ts, len(rows), c_scores, actions, mask, gamma, out):
            raise ValueError("Bellman target construction failed")
        return list(out)

    def full_targets(self, transitions, current_scores, bellman):
        rows = list(transitions)
        if not rows or len(current_scores) != len(rows) or len(bellman) != len(rows):
            raise ValueError("Full target dimensions do not match")
        actions = len(current_scores[0])
        q = _matrix(current_scores, actions, "current scores")
        ts, keepalive = self._transitions(rows, len(rows[0].observation), actions)
        target = (C.c_double * len(rows))(*(float(y) for y in bellman))
        out = (C.c_double * (len(rows) * actions))()
        if self._full(ts, len(rows), q, actions, target, out):
            raise ValueError("MLP target construction failed")
        return [list(out[i * actions:(i + 1) * actions]) for i in range(len(rows))]


class RNG:
    """Portable Park-Miller RNG used by the native epsilon-greedy policy."""
    def __init__(self, native: NativeLibrary, seed: int):
        self.native = native
        self._state = _RNG()
        if native._seed(C.byref(self._state), seed):
            raise ValueError("Seed must be 1..2147483646")

    @property
    def state(self):
        return self._state.state

    def action(self, scores: Sequence[float], epsilon=0., allowed=None):
        scores = tuple(float(v) for v in scores)
        if not scores:
            raise ValueError("No actions")
        mask = None if allowed is None else [bool(x) for x in allowed]
        if mask is not None and len(mask) != len(scores):
            raise ValueError("Mask dimensions do not match")
        c_scores = (C.c_double * len(scores))(*scores)
        c_mask = None if mask is None else (C.c_ubyte * len(mask))(*mask)
        out = C.c_size_t()
        if self.native._action(c_scores, c_mask, len(scores), epsilon,
                               C.byref(self._state), C.byref(out)):
            raise ValueError("Invalid epsilon-greedy action selection")
        return out.value


class Network:
    """Configurable MLP backed by C23 with explicit ownership and RK4/Euler."""
    def __init__(self, native: NativeLibrary, layers=(3, 2),
                 activations=None, seed=42):
        layers = tuple(int(x) for x in layers)
        if len(layers) < 2 or any(x <= 0 for x in layers):
            raise ValueError("Layer widths must be positive")
        if activations is None:
            activations = ["tanh"] * (len(layers) - 2) + ["identity"]
        if len(activations) != len(layers) - 1:
            raise ValueError("One activation per network layer is required")
        try:
            codes = [ACTIVATIONS[k] if isinstance(k, str) else int(k)
                     for k in activations]
        except KeyError as err:
            raise ValueError("Unknown activation") from err
        widths = (C.c_size_t * len(layers))(*layers)
        acts = (C.c_int * len(codes))(*codes)
        ptr = native._create(widths, len(layers), acts, seed)
        if not ptr:
            raise ValueError("C23 network creation failed")
        self.native = native
        self.layers = layers
        self.activations = tuple(codes)
        self._handle = ptr

    def close(self):
        if self._handle:
            self.native._free(self._handle)
            self._handle = None

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _alive(self):
        if not self._handle:
            raise RuntimeError("Network is closed")

    @property
    def input_width(self):
        return self.layers[0]

    @property
    def output_width(self):
        return self.layers[-1]

    @property
    def parameter_count(self):
        self._alive()
        return self.native._nparam(self._handle)

    @property
    def parameters(self):
        n = self.parameter_count
        out = (C.c_double * n)()
        if self.native._get(self._handle, out, n):
            raise RuntimeError("Native parameter read failed")
        return list(out)

    @parameters.setter
    def parameters(self, values):
        values = _finite_vector(values, self.parameter_count, "parameters")
        arr = (C.c_double * len(values))(*values)
        if self.native._set(self._handle, arr, len(values)):
            raise ValueError("Native parameter write failed")

    def predict(self, observation):
        self._alive()
        x = (C.c_double * self.input_width)(
            *_finite_vector(observation, self.input_width, "observation"))
        y = (C.c_double * self.output_width)()
        if self.native._predict(self._handle, x, y):
            raise RuntimeError("Native neural prediction failed")
        return list(y)

    def copy(self):
        clone = Network(self.native, self.layers, self.activations, 1)
        clone.parameters = self.parameters
        return clone

    def sync_from(self, online):
        self._alive(); online._alive()
        if self.native is not online.native:
            raise ValueError("Networks must share the same native engine")
        if self.native._sync(self._handle, online._handle):
            raise ValueError("Network architectures are incompatible")

    def loss_gradient(self, x, y):
        xs = _matrix(x, self.input_width, "inputs")
        ys = _matrix(y, self.output_width, "targets")
        if len(x) != len(y):
            raise ValueError("Dataset sample count mismatch")
        loss = C.c_double()
        grad = (C.c_double * self.parameter_count)()
        if self.native._loss_gradient(self._handle, xs, ys, len(x),
                                      C.byref(loss), grad):
            raise RuntimeError("Native loss-gradient failed")
        return loss.value, list(grad)

    def supervised_step(self, x, y, *, integrator="rk4", time=0., step=0.1, eta=1.):
        if len(x) != len(y):
            raise ValueError("Dataset sample count mismatch")
        xs = _matrix(x, self.input_width, "inputs")
        ys = _matrix(y, self.output_width, "targets")
        if self.native._supervised(self._handle, xs, ys, len(x),
                                    INTEGRATORS[integrator], time, step, eta):
            raise ValueError("Native differential update failed")

    def train_batch(self, target, transitions, *, gamma=0.9,
                    integrator="rk4", time=0., step=0.1, eta=1., next_allowed=None):
        if self.native is not target.native:
            raise ValueError("Networks must share a native engine")
        rows = tuple(transitions)
        ts, keepalive = self.native._transitions(rows, self.input_width,
                                                 self.output_width)
        mask = self.native._mask(next_allowed, len(rows), self.output_width)
        if self.native._train(self._handle, target._handle, ts, len(rows), mask,
                              gamma, INTEGRATORS[integrator], time, step, eta):
            raise ValueError("Native frozen-target learning step failed")


class ReplayBuffer:
    """Bounded FIFO experience memory, separate from vMAR neural memory."""
    def __init__(self, capacity, observation_width, action_count):
        if capacity < 1 or observation_width < 1 or action_count < 1:
            raise ValueError("Replay dimensions must be positive")
        self.capacity = int(capacity)
        self.width = int(observation_width)
        self.action_count = int(action_count)
        self._entries = deque(maxlen=self.capacity)

    def append(self, transition: Transition):
        if not isinstance(transition.action, int) or not 0 <= transition.action < self.action_count:
            raise ValueError("Invalid action")
        _finite_vector(transition.observation, self.width, "observation")
        if transition.next_observation is not None:
            _finite_vector(transition.next_observation, self.width, "next observation")
        elif not transition.terminated:
            raise ValueError("Nonterminal experience has no next observation")
        if not math.isfinite(transition.reward) or (transition.terminated and transition.truncated):
            raise ValueError("Invalid experience flags or reward")
        self._entries.append(transition)

    def __len__(self):
        return len(self._entries)

    @property
    def transitions(self):
        return tuple(self._entries)


def run_episode(environment, policy: Callable[[tuple[float, ...]], int],
                *, horizon: int, replay: Optional[ReplayBuffer] = None):
    """Run/evaluate a policy: no training or replay writes when replay is None."""
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    width, actions = environment.observation_width, environment.action_count
    observation = _finite_vector(environment.reset(), width, "initial observation")
    trace, total = [], 0.
    for k in range(horizon):
        action = policy(observation)
        if not isinstance(action, int) or not 0 <= action < actions:
            raise ValueError("Policy selected invalid action")
        next_obs, reward, terminated = environment.step(action)
        next_obs = _finite_vector(next_obs, width, "next observation")
        reward = float(reward)
        if not math.isfinite(reward) or not isinstance(terminated, bool):
            raise ValueError("Invalid environment response")
        truncated = not terminated and k + 1 == horizon
        if replay is not None:
            replay.append(Transition(observation, action, reward,
                                     next_obs, terminated, truncated))
        total += reward
        trace.append(dict(interaction=k, action=action, reward=reward,
                          cumulative_reward=total, terminated=terminated,
                          truncated=truncated))
        if terminated or truncated:
            break
        observation = next_obs
    return EpisodeResult(len(trace), total, terminated, truncated, tuple(trace))


class FittedQAgent:
    """Offline full-batch fitted Q using native Bellman and differential RK4."""
    def __init__(self, network: Network, target: Network, gamma=0.9,
                 target_period=15, integrator="rk4", step=0.1, eta=1.):
        if network is target or network.layers != target.layers or network.activations != target.activations:
            raise ValueError("Online and target networks must be separate and compatible")
        if not 0 <= gamma <= 1 or target_period < 1 or step <= 0 or eta <= 0:
            raise ValueError("Invalid training schedule")
        self.network, self.target, self.gamma = network, target, gamma
        self.target_period, self.integrator = int(target_period), integrator
        self.step, self.eta, self.epoch = step, eta, 0
        self.trace = []
        self.parameter_trajectory = []
        self.target.sync_from(self.network)

    def update(self, replay: ReplayBuffer, next_allowed=None):
        transitions = replay.transitions
        if not transitions:
            raise ValueError("Replay buffer is empty")
        online_q = [self.network.predict(e.observation) for e in transitions]
        target_q = [self.target.predict(e.next_observation) if not e.terminated
                    else [0.] * self.network.output_width for e in transitions]
        y = self.network.native.bellman_targets(
            transitions, target_q, self.gamma, next_allowed)
        errors = [online_q[i][e.action] - y[i] for i, e in enumerate(transitions)]
        td_rmse = math.sqrt(sum(d*d for d in errors) / len(errors))
        self.network.train_batch(self.target, transitions, gamma=self.gamma,
                                 integrator=self.integrator,
                                 time=self.epoch * self.step, step=self.step,
                                 eta=self.eta, next_allowed=next_allowed)
        self.epoch += 1
        synchronized = self.epoch % self.target_period == 0
        if synchronized:
            self.target.sync_from(self.network)
        params = self.network.parameters
        item = dict(epoch=self.epoch, optimizer_time=self.epoch*self.step,
                    experiences=len(transitions), td_rmse=td_rmse,
                    mlp_loss=td_rmse*td_rmse/self.network.output_width,
                    parameter_norm=math.sqrt(sum(x*x for x in params)),
                    target_synced=synchronized)
        self.trace.append(item)
        self.parameter_trajectory.append(tuple(params))
        return item

    def greedy_policy(self, obs):
        q = self.network.predict(obs)
        return max(range(len(q)), key=lambda a: q[a])

    def epsilon_policy(self, rng: RNG, epsilon):
        return lambda obs: rng.action(self.network.predict(obs), epsilon)


class Scenario:
    """One of the five existing G1.1-R C23 example environments."""
    def __init__(self, native: NativeLibrary, name: str, *,
                 initial_state=None, initial_time=0):
        if name not in SCENARIOS:
            raise ValueError("Unknown scenario")
        self.native, self.name, self.id = native, name, SCENARIOS[name]
        self.observation_width, self.action_count = 4, 3
        self.initial_state, self.initial_time = initial_state, initial_time
        self._state, self.time = (0., 0., 0.), 0

    def reset(self):
        if self.initial_state is None:
            state = (C.c_double * 3)()
            time = C.c_uint()
            if self.native._s_initial(self.id, state, C.byref(time)):
                raise RuntimeError("Failed to reset C23 scenario")
            self._state = tuple(state)
            self.time = time.value
        else:
            self._state = _finite_vector(self.initial_state, 3, "initial state")
            self.time = int(self.initial_time)
        return self.features

    @property
    def features(self):
        return tuple(v/12 for v in self._state) + (self.time % 12 / 12.,)

    def step(self, action):
        state = (C.c_double * 3)(*self._state)
        next_s = (C.c_double * 3)()
        next_time = C.c_uint()
        reward = C.c_double()
        terminal = C.c_int()
        if self.native._s_step(self.id, state, self.time, action, next_s,
                                C.byref(next_time), C.byref(reward),
                                C.byref(terminal)):
            raise ValueError("Invalid C23 scenario transition")
        self._state, self.time = tuple(next_s), next_time.value
        return self.features, reward.value, bool(terminal.value)

    def reference_action(self, observation=None):
        state = (C.c_double * 3)(*self._state)
        choice = C.c_size_t()
        if self.native._s_ref(self.id, state, self.time, C.byref(choice)):
            raise RuntimeError("C23 one-step reference failed")
        return choice.value

    @staticmethod
    def fixed_action(observation):
        return 1

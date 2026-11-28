"""C23-backed RL operators, episode/replay orchestration and neural training."""
from .core import (NativeLibrary, Network, RNG, Transition, ReplayBuffer,
                   EpisodeResult, run_episode, FittedQAgent, Scenario,
                   ACTIVATIONS, INTEGRATORS)

__version__ = "0.0.1"
__all__ = ["NativeLibrary", "Network", "RNG", "Transition", "ReplayBuffer",
           "EpisodeResult", "run_episode", "FittedQAgent", "Scenario",
           "ACTIVATIONS", "INTEGRATORS"]

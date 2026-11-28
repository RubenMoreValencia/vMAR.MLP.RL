"""Reproducible C23-backed end-to-end examples without external Python deps."""
from vmar_mlp_rl import (NativeLibrary, Network, ReplayBuffer, Transition,
                         FittedQAgent, Scenario, run_episode)


def main():
    native = NativeLibrary()
    print("scenario,fixed_reward,one_step_reference_reward")
    for name in ("explorer", "reservoir", "regime_detection", "factory", "rescue"):
        env = Scenario(native, name)
        horizon = 8 if name in ("explorer", "rescue") else 12
        fixed = run_episode(env, env.fixed_action, horizon=horizon)
        reference = run_episode(env, env.reference_action, horizon=horizon)
        print(f"{name},{fixed.total_reward:.9f},{reference.total_reward:.9f}")

    with Network(native, (3, 6, 2), ("tanh", "identity"), seed=11) as online:
        with online.copy() as target:
            replay = ReplayBuffer(10, 3, 2)
            replay.append(Transition((1., 0., 0.), 1, 1., None, True))
            replay.append(Transition((0., 1., 0.), 0, .2, (0., 0., 1.), False))
            agent = FittedQAgent(online, target, gamma=.9, target_period=3)
            for _ in range(6):
                agent.update(replay)
            frozen_parameters = online.parameters[:]
            print("training_trace:", agent.trace)
            print("frozen_action:", agent.greedy_policy((1., 0., 0.)))
            assert online.parameters == frozen_parameters
            print("parameter_trace_count:", len(agent.parameter_trajectory))


if __name__ == "__main__":
    main()

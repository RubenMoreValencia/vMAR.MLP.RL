import math
import os
import unittest

from vmar_mlp_rl import (NativeLibrary, Network, RNG, Transition,
                         ReplayBuffer, FittedQAgent, Scenario, run_episode)


@unittest.skipUnless(os.getenv("VMAR_MLP_RL_LIBRARY"), "Native C23 library not configured")
class CompleteConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = NativeLibrary()

    def test_bellman_and_full_targets(self):
        ts = [Transition((0.,), 0, 1., (1.,), False),
              Transition((1.,), 1, 2., None, True),
              Transition((2.,), 0, -1., (3.,), False, True)]
        targets = self.c.bellman_targets(ts, [[3., 4.], [0., 0.], [1., 2.]], .5)
        self.assertEqual([3., 2., 0.], targets)
        full = self.c.full_targets(ts, [[8., 9.], [5., 6.], [7., 8.]], targets)
        self.assertEqual([[3., 9.], [5., 2.], [0., 8.]], full)
        masked = self.c.bellman_targets(ts, [[3., 4.], [0., 0.], [1., 2.]], .5,
                                        [[True, False], [False, False], [True, False]])
        self.assertEqual([2.5, 2., -.5], masked)

    def test_rng_masks(self):
        rng = RNG(self.c, 42)
        self.assertEqual(1, rng.action([1., 3., 2.], 0.))
        self.assertEqual(2, rng.action([1., 3., 2.], 0., [False, False, True]))
        with self.assertRaises(ValueError):
            rng.action([1., 2.], 1., [False, False])

    def test_configurable_neural_and_differential_training(self):
        with Network(self.c, (2, 5, 3), ("tanh", "identity"), 10) as n:
            with n.copy() as target:
                self.assertEqual(n.parameters, target.parameters)
                self.assertEqual(3, len(n.predict([.3, -.2])))
                loss, gradient = n.loss_gradient([[.3, -.2]], [[1., 0., -.1]])
                self.assertGreater(loss, 0.)
                self.assertEqual(len(gradient), n.parameter_count)
                n.supervised_step([[.3, -.2]], [[1., 0., -.1]], step=.05)
                self.assertNotEqual(n.parameters, target.parameters)
                target.sync_from(n)
                self.assertEqual(n.parameters, target.parameters)
                with Network(self.c, (2, 3), ("identity",), 1) as bad:
                    with self.assertRaises(ValueError):
                        bad.sync_from(n)

    def test_replay_frozen_target_and_trace(self):
        replay = ReplayBuffer(2, 1, 2)
        replay.append(Transition((0.,), 1, 1., None, True))
        replay.append(Transition((1.,), 1, 1., None, True))
        replay.append(Transition((2.,), 1, 1., None, True))
        self.assertEqual(2, len(replay))
        with Network(self.c, (1, 2), ("identity",), 7) as online:
            online.parameters = [0.] * online.parameter_count
            with online.copy() as target:
                agent = FittedQAgent(online, target, target_period=2)
                original_target = target.parameters[:]
                first = agent.update(replay)
                self.assertFalse(first["target_synced"])
                self.assertEqual(original_target, target.parameters)
                self.assertGreater(online.predict([1.])[1], 0.)
                second = agent.update(replay)
                self.assertTrue(second["target_synced"])
                self.assertEqual(target.parameters, online.parameters)
                self.assertEqual(2, len(agent.parameter_trajectory))
                before = online.parameters[:]
                run_episode(_OneStep(), agent.greedy_policy, horizon=3)
                self.assertEqual(before, online.parameters)

    def test_all_five_native_scenarios(self):
        cases = {
            "explorer": (8, 8., 7.4),
            "reservoir": (12, -7.2, -8.52),
            "regime_detection": (12, -2.4, 12.),
            "factory": (12, -15.6, -8.2),
            "rescue": (8, 9.6, 10.),
        }
        for name, (horizon, fixed, reference) in cases.items():
            with self.subTest(scenario=name):
                env = Scenario(self.c, name)
                actual_fixed = run_episode(env, env.fixed_action, horizon=horizon)
                actual_ref = run_episode(env, env.reference_action, horizon=horizon)
                self.assertAlmostEqual(fixed, actual_fixed.total_reward, places=9)
                self.assertAlmostEqual(reference, actual_ref.total_reward, places=9)


class _OneStep:
    observation_width, action_count = 1, 2

    def reset(self):
        return (0.,)

    def step(self, action):
        return (1.,), 1. if action == 1 else 0., True


if __name__ == "__main__":
    unittest.main()

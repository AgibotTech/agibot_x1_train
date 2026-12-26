import unittest

import torch

from humanoid.algo.ppo.rollout_storage import RolloutStorage


class RolloutStatisticsTest(unittest.TestCase):
    def test_statistics_preserve_bootstrap_for_unfinished_episodes(self):
        storage = RolloutStorage(2, 3, (1,), (None,), (1,))
        storage.dones[0, 1] = 1
        storage.dones[-1, 1] = 1
        storage.rewards.fill_(1)
        original = storage.dones.clone()

        # The unfinished trajectory counts toward the mean length.
        length, reward = storage.get_statistics()
        self.assertEqual(length.item(), 2)
        self.assertEqual(reward.item(), 1)

        storage.compute_returns(torch.tensor([[4.0], [4.0]]), gamma=0.5, lam=1.0)
        torch.testing.assert_close(storage.returns[-1, :, 0], torch.tensor([3.0, 1.0]))
        self.assertTrue(torch.equal(storage.dones, original))

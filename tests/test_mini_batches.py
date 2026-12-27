import unittest

import torch

from humanoid.algo.ppo.rollout_storage import RolloutStorage


class RolloutBatchTest(unittest.TestCase):
    def test_every_transition_is_used_once_per_epoch(self):
        storage = RolloutStorage(2, 5, (1,), (1,), (1,))
        ids = torch.arange(10).reshape(5, 2, 1)
        storage.observations.copy_(ids)
        storage.privileged_observations.copy_(ids + 10)
        storage.actions.copy_(ids + 20)

        batches = storage.mini_batch_generator(num_mini_batches=3, num_epochs=2)
        for _ in range(2):
            seen = []
            sizes = []
            for _ in range(3):
                obs, critic, actions, *_ = next(batches)
                torch.testing.assert_close(critic, obs + 10)
                torch.testing.assert_close(actions, obs + 20)
                seen.extend(obs[:, 0].tolist())
                sizes.append(len(obs))
            self.assertEqual(sorted(seen), list(range(10)))
            self.assertEqual(sorted(sizes), [3, 3, 4])
        self.assertIsNone(next(batches, None))

    def test_rejects_empty_mini_batches(self):
        storage = RolloutStorage(1, 2, (1,), (None,), (1,))
        for count in (0, 3):
            with self.subTest(count=count), self.assertRaises(ValueError):
                next(storage.mini_batch_generator(count))

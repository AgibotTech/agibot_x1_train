import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import humanoid.envs  # Load Isaac Gym before torch, as in the training entry point.
from humanoid.utils.task_registry import TaskRegistry


class TaskSeedTest(unittest.TestCase):
    def test_environment_and_runner_use_the_same_seed(self):
        for seed, expected in ((None, 42), (0, 0), (13, 13)):
            with self.subTest(seed=seed):
                registry = TaskRegistry()
                task = Mock()
                env_cfg = SimpleNamespace(sim={})
                train_cfg = SimpleNamespace(
                    seed=42, runner_class_name="DHOnPolicyRunner", runner=SimpleNamespace(resume=False)
                )
                registry.register("x1", task, env_cfg, train_cfg)
                args = SimpleNamespace(
                    seed=seed, num_envs=None, physics_engine=None, sim_device="cpu", headless=True,
                    max_iterations=None, resume=False, experiment_name=None, run_name=None,
                    load_run=None, checkpoint=None, rl_device="cpu",
                )
                with patch("humanoid.utils.task_registry.parse_sim_params"), \
                     patch("humanoid.utils.task_registry.set_seed") as set_seed, \
                     patch("humanoid.utils.task_registry.DHOnPolicyRunner") as runner:
                    env, config = registry.make_env("x1", args)
                    set_seed.assert_called_once_with(expected)
                    self.assertEqual(config.seed, expected)
                    registry.make_alg_runner(env, name="x1", args=args, log_root=None)
                    self.assertEqual(config.seed, expected)
                    self.assertEqual(runner.call_args[0][1]["seed"], expected)


if __name__ == "__main__":
    unittest.main()

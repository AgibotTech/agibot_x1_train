import io
import unittest
from contextlib import redirect_stdout

import numpy as np

from humanoid.utils.logger import Logger


class LoggerTest(unittest.TestCase):
    def test_reset_starts_a_new_reward_average(self):
        logger = Logger(dt=0.02)
        logger.log_rewards({"rew_speed": np.float32(9)}, 4)
        logger.reset()
        logger.log_rewards({"rew_speed": np.float32(2)}, 3)
        logger.log_rewards({"rew_speed": np.float32(6)}, 1)

        report = io.StringIO()
        with redirect_stdout(report):
            logger.print_rewards()
        self.assertIn("rew_speed: 3.0", report.getvalue())
        self.assertIn("Total number of episodes: 4", report.getvalue())

"""Check terrain interpolation without Isaac Gym or a training run."""

import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from numpy import random


def build(rows, curriculum=True):
    cfg = SimpleNamespace(
        mesh_type="heightfield", num_rows=rows, num_cols=1, curriculum=curriculum,
        selected=False, terrain_length=4, terrain_width=4, terrain_proportions=[0, 1],
        platform=1, border_size=0, horizontal_scale=1, vertical_scale=0.01,
        rough_flat_range=[0.1, 0.5], rough_slope_range=[0, 1], slope_range=[0, 1],
        stair_width_range=[0, 1], stair_height_range=[0, 1], discrete_height_range=[0, 1],
    )
    utils = Mock()
    utils.SubTerrain.return_value = SimpleNamespace(
        height_field_raw=np.zeros((4, 4)), horizontal_scale=1, vertical_scale=0.01,
    )
    modules = {
        "isaacgym": SimpleNamespace(terrain_utils=utils),
        "scipy": Mock(),
        "humanoid.envs.base.legged_robot_config": Mock(),
    }
    path = Path(__file__).resolve().parents[1] / "humanoid/utils/terrain.py"
    with patch.dict(sys.modules, modules):
        terrain = runpy.run_path(str(path))["Terrain"]
    terrain(cfg, num_robots=1)
    return [call.kwargs["max_height"] for call in utils.random_uniform_terrain.call_args_list]


class TerrainDifficultyTest(unittest.TestCase):
    def test_one_curriculum_row_uses_the_lower_bound(self):
        self.assertEqual(build(1), [0.1])

    def test_one_random_row_keeps_the_sampled_difficulty(self):
        with patch.object(random, "choice", return_value=0.5):
            np.testing.assert_allclose(build(1, curriculum=False), [0.3])

    def test_multiple_rows_still_cover_the_full_range(self):
        np.testing.assert_allclose(build(3), [0.1, 0.3, 0.5])

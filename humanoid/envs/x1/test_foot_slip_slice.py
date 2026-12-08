"""Offline check for `_reward_foot_slip`'s tensor slice.

Isaac Gym exposes each rigid body as 13 floats, in the order
    [0:3] position, [3:7] quaternion, [7:10] linear velocity, [10:13] angular velocity
which this repo relies on in `humanoid/envs/base/legged_robot.py`:

    self.rigid_state = gymtorch.wrap_tensor(rigid_body_state).view(self.num_envs, self.num_bodies, 13)   # L858
    self.feet_quat = self.rigid_state[:, self.feet_indices, 3:7]                                        # L859
    self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])               # L178
    self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])              # L179

Foot slip must therefore read 7:10. Reading 10:12 measures two angular-velocity
components instead, so a foot sliding flat on the ground scores as if it were
not slipping, while a foot pivoting in place is penalised.

Run: python humanoid/envs/x1/test_foot_slip_slice.py   (numpy only, no Isaac Gym)
"""
import ast
import pathlib

import numpy as np

ENV = pathlib.Path(__file__).with_name("x1_dh_stand_env.py")
LIN_VEL = slice(7, 10)


def slice_from_source():
    """Read the slice the reward actually indexes, straight out of the AST."""
    tree = ast.parse(ENV.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_reward_foot_slip":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Attribute):
                    if sub.value.attr == "rigid_state":
                        # `rigid_state[:, feet_indices, a:b]` -> the index is a Tuple; take the last slice
                        dims = sub.slice.elts if isinstance(sub.slice, ast.Tuple) else [sub.slice]
                        sl = dims[-1]
                        return (sl.lower.value, sl.upper.value)
    raise AssertionError("no rigid_state slice found in _reward_foot_slip")


def reward(rigid_state, feet, contact):
    """Mirror of _reward_foot_slip, with the slice taken from the source."""
    lo, hi = slice_from_source()
    speed = np.linalg.norm(rigid_state[:, feet, lo:hi], axis=2)
    return float(np.sum(np.sqrt(speed) * contact))


def demo():
    lo, hi = slice_from_source()
    assert (lo, hi) == (7, 10), f"foot slip reads {lo}:{hi}, expected 7:10 (linear velocity)"
    assert slice(7, 10) == LIN_VEL

    # one body, one foot. sliding flat with pure translation, no rotation
    sliding = np.zeros((1, 1, 13))
    sliding[0, 0, 7:10] = [0.8, 0.0, 0.0]
    # pivoting in place: no translation, spin about z
    pivoting = np.zeros((1, 1, 13))
    pivoting[0, 0, 10:13] = [0.0, 0.0, 1.5]

    feet = [0]
    touching = np.array([[1.0]])

    r_slide = reward(sliding, feet, touching)
    r_pivot = reward(pivoting, feet, touching)

    print(f"slice {lo}:{hi}")
    print(f"sliding reward {r_slide:.4f}   (must be > 0: the foot is slipping)")
    print(f"pivoting reward {r_pivot:.4f}  (must be 0.0: translation is zero)")

    assert r_slide > 0.0, "flat sliding foot scored as no-slip: slice is not linear velocity"
    assert r_pivot == 0.0, "pivoting foot was penalised: slice is angular velocity"

    # airborne foot must not be scored even when moving fast
    assert reward(sliding, feet, np.array([[0.0]])) == 0.0

    print("OK")


if __name__ == "__main__":
    demo()

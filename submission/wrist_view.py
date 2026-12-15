# SPDX-License-Identifier: Apache-2.0
"""Assign the grasp to WAM and aim the other wrist with bounded movements."""
import numpy as np

from rby1 import ARMS, CENTRE, EXEC, HANDS, HIGH, LEFT, LOW, PALM_FOCAL, palm, wrist


def grasp_prompt(task, hand):
    """Keep the task (including lane or box exclusions) intact for the model."""
    active, observer = ("left", "right") if hand == LEFT else ("right", "left")
    return f"{task.rstrip()} Use only your {active} hand. Keep your {observer} hand still."


def sightline(q, side, target, pixel):
    """Aim the wrist near a pose known to clear the other arm and the shelf."""
    arm = ARMS[side]
    angles = slice(arm.start + 4, arm.stop)
    pose = q.copy()
    ray = np.r_[(pixel - CENTRE) / PALM_FOCAL, 1.]
    ray /= np.linalg.norm(ray)
    lo = np.maximum(LOW[angles], q[angles] - .24)
    hi = np.minimum(HIGH[angles], q[angles] + .24)
    for _ in range(4):
        center, _, _, axes = wrist(pose, side)
        lens, orientation = palm(pose, side)
        delta = target - lens
        dist = max(.12, np.linalg.norm(delta))
        look = orientation @ ray
        jac = np.cross(axes[4:], look + (lens - center) / dist).T
        rhs = jac.T @ (delta / dist - look) - .02 * (pose[angles] - q[angles])
        step = np.linalg.solve(jac.T @ jac + .02 * np.eye(3), rhs)
        pose[angles] = np.clip(pose[angles] + step, lo, hi)
    return pose[arm].copy()


class WristView:
    """Own only the non-grasping arm and fingers during a WAM pick."""
    def __init__(self, home, side):
        self.side = side
        self.fingers = np.clip(home[HANDS[side]], LOW[HANDS[side]], HIGH[HANDS[side]])
        self.goal = None

    def aim(self, q, target):
        seed = q.copy()
        if self.side == LEFT:
            # A slight off-centre view avoids the thumb covering the can.
            seed[4:7] = [-.30, -.42, .55]
            pixel = [455., 171.]
        else:
            # Look over the near rail, covering both the incoming bag and
            # the interception point without chasing it during the pinch.
            seed[7:14] = [-.18, -.31, .55, -2.10, -.65, .77, .19]
            pixel = [295., 195.]
        self.goal = sightline(seed, self.side, target, pixel)

    def apply(self, chunk, q):
        arm = ARMS[self.side]
        # Advance toward the camera pose over the executed prefix, then hold.
        d = self.goal - q[arm]
        d *= min(1., .55 / max(.001, np.max(abs(d))))
        u = np.minimum(1., np.arange(1, len(chunk)+1)[:, None] / EXEC)
        chunk[:, arm] = q[arm] + u*u*(3.-2.*u) * d
        chunk[:, HANDS[self.side]] = self.fingers
        return chunk

# SPDX-License-Identifier: Apache-2.0
"""R2 right-hand grip offsets and local corrections for the shelf and basket."""
import numpy as np

from rby1 import ARMS, HIGH, LOW, RIGHT, stereo, wrist

ARM_MIN, ARM_MAX = LOW[ARMS[RIGHT]], HIGH[ARMS[RIGHT]]


def triangulate(q, x, y, disparity):
    return stereo(q, [x, y], disparity)


# Approximate thumb-to-little-finger midpoint in link_right_arm_6 coordinates.
# The pinch point shifts in the palm as the other fingers wrap around the can.
PINCH = np.array([-0.048, -0.010, -0.275])
GRIP = np.array([-0.042, 0.029, -0.253])


def hand_frame(q, offset=GRIP):
    position, orientation, origins, axes = wrist(q, RIGHT)
    point = position + orientation @ offset
    return point, np.cross(axes, point - origins).T, axes.T


def align_hand(q, goal, offset=GRIP, limit=0.16):
    """Damped position IK around a nominal pose with a wrist rotation penalty."""
    result = q.copy()
    arm = q[7:14]
    for _ in range(5):
        point, linear, angular = hand_frame(result, offset)
        error = goal - point
        if np.linalg.norm(error) < 0.0005:
            break
        jacobian = np.vstack((linear, 0.20 * angular))
        step = np.linalg.solve(
            jacobian.T @ jacobian + 0.003 * np.eye(7),
            linear.T @ error - 0.04 * angular.T @ angular @ (result[7:14] - arm),
        )
        adjusted = np.clip(result[7:14] + step, arm - limit, arm + limit)
        result[7:14] = np.clip(adjusted, ARM_MIN, ARM_MAX)
    return result

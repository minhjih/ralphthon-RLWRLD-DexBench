# SPDX-License-Identifier: Apache-2.0
"""Preserve grasp inclination in the robot base frame while following a path."""
import numpy as np

from rby1 import ARMS, HIGH, LOW, X, Z, rot, wrist


def inclination_reference(state, side):
    """World up expressed in the measured wrist frame at the grasp."""
    return wrist(state, side)[1].T @ Z


def level_path(path, side, offset, up, *, lower_body=False, initial_up=None):
    """Keep the grasp point and its pitch/roll, leaving yaw free for the turn.

    Each arm has seven joints. For the low R2 basket, a symmetric bend of
    the three torso pitch joints adds vertical travel without pitching the
    shoulders. The previous correction regularizes motion between samples.
    """
    arm = ARMS[side]
    bend = np.array([1., -2., 1.])
    penalty = np.diag([1.] * 7 + [2.])
    last = np.zeros(8)
    result = np.array(path, dtype=float, copy=True)
    for i, q in enumerate(result):
        # The shelf grasp can rotate slightly as WAM clears the fridge.
        # Restore the contact inclination gradually, before lowering.
        reference = up
        if initial_up is not None:
            t = min((i + 1) / 38., 1.)
            reference = initial_up + t*t*(3.-2.*t) * (up - initial_up)
            reference /= np.linalg.norm(reference)
        center, orientation, _, _ = wrist(q, side)
        target = center + orientation @ offset
        seed = q[arm].copy()
        waist = q[57:60].copy()
        bend_max = 0.
        if lower_body:
            bend_max = max(0., min(.36, HIGH[57] - waist[0], (waist[1] - LOW[58]) / 2,
                                   HIGH[59] - waist[2]))
        lo = np.r_[LOW[arm] - seed, 0.]
        hi = np.r_[HIGH[arm] - seed, bend_max]
        delta = np.clip(last, lo, hi)
        for _ in range(7):
            q[arm] = seed + delta[:7]
            q[57:60] = waist + bend * delta[7]
            center, orientation, origins, axes = wrist(q, side)
            point = center + orientation @ offset
            vertical = orientation @ reference
            # Only the two 0.35 m torso segments translate under the bend.
            a, b = q[57], q[57] + q[58]
            travel = .35 * rot(X, q[56]) @ [np.cos(a) - np.cos(b), 0., np.sin(b) - np.sin(a)]
            linear = np.column_stack((np.cross(axes, point - origins).T, travel))
            angular = np.column_stack((np.cross(axes, vertical).T, np.zeros(3)))
            jac = np.vstack((linear, .22 * angular))
            error = np.r_[target - point, .22 * (Z - vertical)]
            lhs = jac.T @ jac + .00256 * penalty
            rhs = jac.T @ error - penalty @ (.00026 * delta + .0018 * (delta - last))
            step = np.linalg.solve(lhs, rhs)
            blocked = ((delta <= lo + 1e-6) & (step < 0)) | ((delta >= hi - 1e-6) & (step > 0))
            if blocked.any():
                free = ~blocked
                step[blocked] = 0.
                step[free] = np.linalg.solve(lhs[np.ix_(free, free)], rhs[free])
            delta = np.clip(delta + np.clip(step, -.16, .16), lo, hi)
            if np.max(abs(step)) < .0001:
                break
        q[arm] = seed + delta[:7]
        q[57:60] = waist + bend * delta[7]
        last = delta
    return result

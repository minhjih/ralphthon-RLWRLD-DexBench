# SPDX-License-Identifier: Apache-2.0
"""RBY1-M / Wuji2 geometry in the robot base frame (+x ahead, +y left, +z up).

The fixed transforms and joint limits are from the public beta2 URDF and
the ZED Mini calibration in the public camera catalog. No simulator imports.
"""
import cv2
import numpy as np

HZ = 30
EXEC = 16
DT = EXEC / HZ
HORIZON = 32
LEFT, RIGHT = 0, 1
ARMS = (slice(0, 7), slice(7, 14))
HEAD = slice(14, 16)
HANDS = (np.r_[16:21, 26:31, 36:41, 46:51], np.r_[21:26, 31:36, 41:46, 51:56])
TORSO = slice(56, 62)
X, Y, Z = np.eye(3)
TORSO_JOINTS = ((.2965, X), (0., Y), (.35, Y), (.35, Y), (0., X), (.309427, Z))
OFFSETS = np.array([[0, .22, .0800735], [0, 0, 0], [0, 0, 0],
                    [.031, 0, -.276], [-.031, 0, -.256], [0, 0, 0], [0, 0, 0]])
SHOULDER = np.array([[0., .9396927112, .3420198949], [0., .9396927112, -.3420198949]])
# Reference point between thumb and flexed index/middle fingertips.
GRIP = np.array([[-.057, -.012, -.267], [-.057, .012, -.267]])
FOCAL = 368.
BASELINE = .063
CENTRE = np.array([320., 180.])
CAM_OFFSET = np.array([.0276939721, .0158236910, .0579599336])
CAM_QUAT = np.array([-.4900831063, .5103343445, -.4984392868, .5009348093])


def rot(axis, angle):
    return cv2.Rodrigues(axis * angle)[0]


MOUNT = rot(CAM_QUAT[:3] / np.linalg.norm(CAM_QUAT[:3]), 2 * np.arccos(CAM_QUAT[3]))


def body(q):
    pos, R = np.zeros(3), np.eye(3)
    for angle, (height, axis) in zip(q[TORSO], TORSO_JOINTS):
        pos += height * R[:, 2]
        R = R @ rot(axis, angle)
    return pos, R


def head(q):
    """Position of the left lens and columns (right, down, forward)."""
    pos, R = body(q)
    pos += R @ [.022, 0, .200073]
    R = R @ rot(Z, q[14]) @ rot(Y, q[15])
    return pos + R @ CAM_OFFSET, R @ MOUNT


def project(q, points, right=False):
    pos, R = head(q)
    cam = (np.asarray(points) - pos) @ R
    cam[..., 0] -= right * BASELINE
    return CENTRE + FOCAL * cam[..., :2] / np.maximum(cam[..., 2:], 1e-6)


def on_plane(q, uv, height, right=False):
    """Intersect rays from head RGB pixels with a horizontal metric plane."""
    pos, R = head(q)
    pos += right * BASELINE * R[:, 0]
    rays = (np.asarray(uv) - CENTRE) @ R[:, :2].T + FOCAL * R[:, 2]
    t = (height - pos[2]) / np.minimum(rays[..., 2:], -1e-6)
    return pos + t * rays


def stereo(q, uv, disparity):
    pos, R = head(q)
    rays = (np.asarray(uv) - CENTRE) @ R[:, :2].T + FOCAL * R[:, 2]
    return pos + rays * (BASELINE / np.asarray(disparity))[..., None]


def wrist(q, side=LEFT):
    """Wrist frame and joint origins/axes for the spatial arm Jacobian."""
    pos, R = body(q)
    origins, axes = np.empty((7, 3)), np.empty((7, 3))
    joints = (SHOULDER[side], X, Z, Y, Z, Y, Z)
    for i, (axis, angle) in enumerate(zip(joints, q[ARMS[side]])):
        pos += R @ OFFSETS[i]
        if i == 0 and side == RIGHT:
            pos -= .44 * R[:, 1]
        origins[i] = pos
        axes[i] = R @ axis
        R = R @ rot(axis, angle)
    return pos, R, origins, axes


def grip(q, side=LEFT):
    p, R, _, _ = wrist(q, side)
    return p + R @ GRIP[side]


def _limits():
    low, high = np.empty(62), np.empty(62)
    for side, arm in enumerate(ARMS):
        low[arm] = [-3.14159, -.0174533 if side == LEFT else -3.14159, -3.14159,
                    -2.61799, -3.14159, -1.5708, -2.70526]
        high[arm] = [3.14159, 3.14159 if side == LEFT else .0174533, 3.14159,
                     .0174533, 3.14159, 1.91986, 2.70526]
        low[HANDS[side]] = [-1.187] + [-1.047]*4 + [-1.484] + [-.698]*4 + [-1.047]*10
        high[HANDS[side]] = [1.291] + [1.57]*4 + [.698]*5 + [1.57] + [2.094]*4 + [1.57]*5
    low[HEAD], high[HEAD] = -1.57, 1.57
    low[TORSO] = [-.261799, -.523599, -2.61799, -.785398, -.523599, -2.35619]
    high[TORSO] = [.261799, 1.5708, 1.5708, 1.5708, .523599, 2.35619]
    return low, high


LOW, HIGH = _limits()

# Public wrist_cameras.json, optical pose composed into link_{side}_arm_6.
PALM_FOCAL = 737. / 3
_PALM_MOUNT = np.array([[-.05713578, -.99732713, -.04554223],
                        [-.99806932, .05594654, .02697433],
                        [-.02435430, .04699550, -.99859816]])


def palm(q, side):
    p, R, _, _ = wrist(q, side)
    sign = 1 if side == LEFT else -1
    optical = _PALM_MOUNT * np.array([[1], [sign], [1]]) * [sign, 1, 1]
    return p + R @ [-.06519417, sign * .00390436, -.09576332], R @ optical


def reach(q, target, side=LEFT, limit=.8, angular_weight=.025, steps=14):
    """Damped differential IK, adjusting only one arm about a supplied pose."""
    out = q.copy()
    arm = ARMS[side]
    lo = np.maximum(LOW[arm], q[arm] - limit)
    hi = np.minimum(HIGH[arm], q[arm] + limit)
    for _ in range(steps):
        wrist_pos, R, origins, axes = wrist(out, side)
        point = wrist_pos + R @ GRIP[side]
        err = np.asarray(target) - point
        if np.linalg.norm(err) < .0007:
            break
        J = np.cross(axes, point - origins).T
        h = J.T @ J + angular_weight * (axes @ axes.T) + .0018 * np.eye(7)
        # Activate box constraints before solving the remaining joints. Simply
        # clamping one shoulder after each solve can move the wrist away.
        rhs = J.T @ err
        delta = np.linalg.solve(h, rhs)
        blocked = ((out[arm] <= lo + 1e-6) & (delta < 0)) | ((out[arm] >= hi - 1e-6) & (delta > 0))
        if blocked.any():
            free = ~blocked
            delta[blocked] = 0
            delta[free] = np.linalg.solve(h[np.ix_(free, free)], rhs[free])
        out[arm] = np.clip(out[arm] + np.clip(delta, -.15, .15), lo, hi)
    return out


def wam_chunk(client, images, q, prompt):
    """Validate before the policy stores a command or writes residual corrections."""
    chunk = np.array(client.predict(images, q, prompt), dtype=float, copy=True)
    if chunk.shape != (HORIZON, 62) or not np.isfinite(chunk).all():
        raise ValueError("Malformed OpenWAM chunk")
    return chunk

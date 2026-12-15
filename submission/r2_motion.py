"""R2 motion primitives in the Ralphthon absolute joint command order."""

import numpy as np

from carry import inclination_reference, level_path
from r2_geometry import GRIP, PINCH, align_hand, hand_frame
from rby1 import ARMS, EXEC, HANDS, HEAD, HIGH, LOW, RIGHT


EXECUTE = EXEC
HOLD_STEPS = 92  # Do not open before the measured grip is over the basket.
RIGHT_HAND = HANDS[RIGHT]
RIGHT_ARM = ARMS[RIGHT]


def ramp(start, end, steps):
    t = np.arange(1, steps + 1)[:, None] / steps
    return start + t * t * (3 - 2 * t) * (end - start)


def scan_action(home, state, step, horizon):
    # The right shoulder occludes the basket on a neck-only pan. Fold the
    # arms in and share the turn between the neck and the torso.
    pan = np.zeros_like(home)
    pan[[0, 1, 2, 5, 7, 8, 9, 14, 61]] = [
        0.60, -0.25, 0.20, -0.22, 0.23, 0.20, 0.47, -0.57, -0.69,
    ]
    weights = (0.48, 1.0, 1.0, 0.55)
    target = home + pan * weights[step] if step < len(weights) else home
    actions = np.tile(target, (horizon, 1))
    actions[:14] = ramp(state, target, 14)
    return actions


def secure_grip(state, command):
    # A commanded thumb flexion that the thumb cannot reach under load is a
    # contact cue. Require curled opposing fingers, not just a thumb bump.
    resistance = command[21] - state[21]
    fingers = state[42:46]
    return (resistance > 0.40 and state[41] > 0.15
            and np.count_nonzero(fingers > 0.36) >= 2)


class GraspMonitor:
    def __init__(self, target):
        self.target = target
        self.reached = False
        self.shelf_up = None

    def holding(self, state, command):
        pinch = hand_frame(state, PINCH)[0]
        if np.linalg.norm(pinch - self.target) < 0.09:
            self.reached = True
            # Capture the first closing pose while the can still stands on
            # the shelf. The pull-back can introduce a different pitch.
            if self.shelf_up is None and np.max(state[42:46]) > .35:
                self.shelf_up = inclination_reference(state, RIGHT)
        return (self.reached and secure_grip(state, command)
                and pinch[0] < self.target[0] - 0.22)


def guide_approach(actions, plan):
    """Keep WAM's pinch near the requested lane without changing finger timing."""
    guided = np.array(actions, dtype=float, copy=True)
    for q in guided:
        point = hand_frame(q, PINCH)[0]
        gap = plan.target[0] - point[0]
        if gap > 0.09 or q[45] > 0.4:
            continue
        weight = np.clip((0.09 - gap) / 0.07, 0, 1)
        shift = plan.target - point
        shift[0] = min(0, shift[0] + 0.006)
        shift[2] = 0
        correction = weight * np.clip(shift, -0.012, 0.012)
        if np.linalg.norm(correction) > 0.001:
            q[RIGHT_ARM] = align_hand(q, point + correction, PINCH, 0.045)[RIGHT_ARM]
    return guided


def _release_pose(seed, drop):
    """Give the arm a little extra reach across the near edge of the basket."""
    best, distance = seed, np.inf
    for lean in (0., .02, .04, .06, -.02, -.04):
        pose = seed.copy()
        pose[56] = np.clip(seed[56] + lean, LOW[56], HIGH[56])
        aligned = align_hand(pose, drop, limit=.20)
        error = np.linalg.norm(hand_frame(aligned)[0] - drop)
        if error < distance:
            best, distance = aligned, error
        if distance < .002:
            break
    return best


def transfer(state, command, plan, shelf_up=None):
    """Carry a grasped can around the fridge frame, lower, release, withdraw."""
    start = state.copy()
    # Preserve the force-producing finger targets. Copying measured angles
    # instead would remove the servo preload on the can.
    start[RIGHT_HAND] = command[RIGHT_HAND]

    def waypoint(arm, yaw, look, left):
        q = start.copy()
        q[RIGHT_ARM] = arm
        q[61] = yaw
        q[HEAD] = [look, 0.87]
        q[:7] = left
        return q

    # Joint-space via poses keep the elbow folded until the can clears the
    # open door. Tuck the idle arm away as the torso turns to the right.
    clear = waypoint([1.05, -0.26, 0.08, -2.59, -0.61, -0.12, 0.25], -0.28, -0.20,
                     [0.77, 0.27, 0.07, -2.16, 0.03, -0.05, 0.42])
    swing = waypoint([0.88, -0.28, -0.33, -2.34, -0.76, 0.04, 0.12], -0.55, -0.37,
                     [1.03, 0.11, 0.21, -2.18, 0.10, -0.18, 0.40])
    above = waypoint([0.43, -0.42, -0.32, -1.76, -0.65, 0.15, 0.08], -0.69, -0.48,
                     [1.21, 0.02, 0.25, -2.16, 0.27, -0.35, 0.30])
    down = waypoint([0.04, -0.53, -0.08, -1.13, -0.54, 0.19, 0.03], -0.71, -0.49,
                    [1.30, 0.04, 0.19, -2.14, 0.53, -0.49, 0.12])
    # Leave room to rotate the palm above the rim even when the image
    # planner suggests a short approach for a low release.
    above = align_hand(above, plan.drop + [0, 0, max(.17, plan.clearance)])
    down = _release_pose(down, plan.drop)
    carry = np.vstack((
        ramp(start, clear, 20), ramp(clear, swing, 18), ramp(swing, above, 20),
        ramp(above, down, 24),
    ))
    up = inclination_reference(state, RIGHT)
    level = level_path(carry, RIGHT, GRIP, up if shelf_up is None else shelf_up,
                       lower_body=True, initial_up=up)
    # A horizontal wrist would descend through the near rim. Keep the shelf
    # inclination on the way over, then turn the fingers down above the basket
    # so the wrist stays high while the grip reaches the planned release point.
    blend = ramp(np.zeros(1), np.ones(1), 28)
    carry[:-28] = level[:-28]
    carry[-28:] = level[-28:] + blend * (carry[-28:] - level[-28:])
    down = carry[-1]
    opened = down.copy()
    # Move the thumb away from the cylinder too. If it stays against the
    # label while the other fingers retract, it can tip the can on exit.
    opened[RIGHT_HAND] = [
        0.34, 0.04, 0.08, 0.14, 0.28, 0, 0.26, 0.34, 0.29, 0.32,
        -0.06, 0, 0, 0, -0.05, 0, 0, 0.03, 0.04, 0.13,
    ]
    # Lift straight back to the high approach pose without sweeping the rim.
    withdraw = above.copy()
    withdraw[RIGHT_HAND] = opened[RIGHT_HAND]
    # The commanded yaw lags when the torso is moving. Keep the grip until
    # the wrist has settled over the basket, then open before backing out.
    return np.vstack((
        carry, np.tile(down, (HOLD_STEPS - len(carry), 1)),
        ramp(down, opened, 16), np.tile(opened, (8, 1)), ramp(opened, withdraw, 28),
    ))


def transfer_chunk(path, cursor, state, drop, horizon):
    """Keep commanding the closed pose if the arm lags behind the trajectory."""
    indices = cursor + np.arange(horizon)
    next_cursor = cursor + EXECUTE
    end = len(path) - 1
    if cursor < HOLD_STEPS:
        # Only authorize opening in the chunk that actually executes it.
        if next_cursor <= HOLD_STEPS:
            end = HOLD_STEPS - 1
        elif (np.linalg.norm(hand_frame(state)[0] - drop) > 0.035
              or inclination_reference(state, RIGHT) @ inclination_reference(
                  path[HOLD_STEPS - 1], RIGHT) < np.cos(np.deg2rad(8.))):
            end = HOLD_STEPS - 1
            next_cursor = HOLD_STEPS - 1
    return path[np.minimum(indices, end)], next_cursor

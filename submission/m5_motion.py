# SPDX-License-Identifier: Apache-2.0
"""M5 joint-based pickup confirmation and timed, closed-finger transfer."""
import numpy as np

from rby1 import ARMS, DT, EXEC, HANDS, HEAD, HORIZON, LEFT, grip, reach, wrist

ARM = ARMS[LEFT]
FINGERS = HANDS[LEFT]
OPEN = np.array([.78,.49,.48,.42,.34,-.06,.25,.2,.09,.05,
                 -.06,.02,.02,.02,.04,.01,.01,.01,.01,.10])
# A vertical M24 can stay wedged between the straight fingers even after
# flexion has gone to zero. Increase the gaps while drawing the tips up.
SPREAD = OPEN.copy()
SPREAD[1:5] = [.24, .24, .20, .17]
SPREAD[6:10] = [-.30, -.12, .18, .37]
THUMB = FINGERS[::5]
# Move the thumb out from under a bolt head as the other fingers straighten.
# Leave the arm frame alone so we keep the calibrated drop point.
THUMB_DOWN = np.array([1.02, -.64, -.12, -.10])
MAX_FOLLOW = 6  # up to 3.2 s of extra travel, subject to reach and load
UNCLAMP_DELAY = .245  # finger opening and short free fall to the compartment floor
# Wrist tracking error in the last part of public Train lower/open strokes.
TRACKING_DELAY = .045
VERTICAL_SAG = .008


def ramp(steps=EXEC):
    u = np.minimum(1., np.arange(1, HORIZON+1)[:, None] / steps)
    return u*u*(3-2*u)


def scan(wam, state, index):
    """Use the approach time to see upstream then turn back toward the bin."""
    angles = ([1.06, .66], [1.16, .55], [.95, .68], [.76, .82])
    if index < len(angles):
        wam[:, HEAD] = state[HEAD] + ramp(14)*(angles[index]-state[HEAD])
    return wam


class Grasp:
    def __init__(self):
        self.low = None

    def holding(self, state, previous, t, visible=False):
        x, y, z = grip(state)
        if x < .32 and .32 < y < .68 and z < .842:
            self.low = t
        if self.low is None or t - self.low > 2.7 or previous is None or z < .855:
            return False
        hand = state[FINGERS]
        command = previous[FINGERS]
        error = command - hand
        wrap = (hand[11:15].mean() > .51 and command[11:15].mean() > .59
                and hand[16:20].mean() > .30)
        pinch = (np.min(hand[11:13]) > .77 and np.min(command[11:13]) > .78
                 and np.min(hand[16:18]) > .48)
        # The bolt can load a middle finger even with a fully closed thumb.
        # An empty hand transiently resists when opening; reject that stroke.
        norm, peak = np.linalg.norm(error), np.max(abs(error))
        resistance = (-.035 < error[11:15].mean() < .052 and
                      ((norm > .048 and peak > .031) or (visible and norm > .024 and peak > .016)))
        return command[0] > 1.0 and (wrap or pinch) and resistance


def unloaded(state, locked):
    error = locked - state[FINGERS]
    return np.max(abs(error)) < .010 and np.linalg.norm(error) < .020


def pose(state, arm, target, look):
    q = state.copy()
    q[ARM] = arm
    q[HEAD] = look
    return reach(q, target, limit=.88, angular_weight=.018)


def follow_speed(vy):
    return float(np.clip(vy, -.11, .11))


def velocity_joint(q, vy):
    # Damped inverse of the hand Jacobian, constrained to near-zero spin.
    _, _, origins, axes = wrist(q)
    J = np.cross(axes, grip(q)-origins).T
    H = J.T @ J + .055*(axes @ axes.T) + .0015*np.eye(7)
    return np.linalg.solve(H, J[1]*follow_speed(vy))


def follow(state, goal, vy, start=False):
    t = np.minimum(1., np.arange(1., HORIZON+1)[:, None]/EXEC)
    out = state + ramp()*(goal-state)
    if start:
        out[:, ARM] += t*(1.-t)**2 * DT * velocity_joint(state, vy)
    out[:, ARM] += t*t*(t-1.) * DT * velocity_joint(goal, vy)
    return out


def hold(state, goal, locked):
    out = state + ramp() * (goal - state)
    out[:, FINGERS] = locked
    return out


def staging(state, locked):
    # Lift over the bin wall before moving laterally. These are rounded
    # postures from public demonstrations, corrected by IK at each update.
    if grip(state)[0] < .29:
        seed = [1.04,.41,.22,-2.37,.25,-.42,.38]
        target = [.348, .396, 1.019]
    else:
        seed = [.82,.54,.25,-2.36,.13,-.14,.51]
        target = [.414, .365, 1.019]
    return hold(state, pose(state, seed, target, [.90,.70]), locked)


def drop_point(plan, tracker, seconds, bias):
    xy = plan.target(tracker, seconds + UNCLAMP_DELAY)
    # The part retains horizontal velocity while the fingers open and
    # during its brief fall. Subtract the predicted free displacement.
    xy[1] -= follow_speed(tracker.vy) * UNCLAMP_DELAY
    return np.r_[xy - bias, plan.height]


def carry(state, locked, plan, tracker, t, bias):
    """Predict arrival at release, updating the approach every executed chunk."""
    current = grip(state)
    # A negative count means the preferred workspace has already passed.
    eta = (plan.release_y - plan.target(tracker, t)[1]) / tracker.vy - UNCLAMP_DELAY
    chunks = max(0, round(eta / DT))
    if chunks > 3 or (current[0] < .30 and current[2] < .925):
        return staging(state, locked), "LIFT" if current[0] < .30 else "WAIT"
    next_point = drop_point(plan, tracker, t+DT, bias)
    distance = np.linalg.norm(current[:2] - next_point[:2])
    if (current[0] < .32 or (current[2] < .89 and current[0] < .40)
            or distance > .130):
        chunks = max(chunks, 2)
    # A late pickup can leave 35 cm or more between the fingers and the
    # moving cell. Split that path and include the extra time in the lead.
    if distance > .255:
        chunks = max(chunks, 3)
    opening = t + max(1, chunks)*DT
    target = drop_point(plan, tracker, opening, bias)
    target[1] = np.clip(target[1], -.405, .52)
    # A late grasp can leave the tray across the robot midline. Rotate
    # the torso into that part of the workspace instead of saturating the
    # left shoulder. Do not turn when the tray is still on the left.
    facing = state.copy()
    yaw = np.clip(1.21*(target[1]-.13), -.66, 0.)
    facing[61] = np.clip(yaw, state[61]-.25, state[61]+.25)
    look = [np.clip(.38+target[1]*1.08-facing[61], .06, .97), .81-.28*target[1]]
    if chunks >= 3:
        # Align to the chosen column while clearing neighbouring hardware.
        travel = target[:2] + [-.018, .034] - current[:2]
        max_step = .245 if target[1] < 0 else .205
        target[:2] = current[:2] + travel * min(.50, max_step / max(.001, np.linalg.norm(travel)))
        target[2] = 1.035
        seed = [.70, .58, .24, -2.28, .15, -.03, .51]
        phase = "CROSS"
    elif chunks >= 2:
        target += [-.018, .034, 0.]
        target[2] = 1.012 if plan.height < .89 else 1.045
        seed = [.45, .66, .13, -2.16, .09, .13, .54]
        phase = "ABOVE"
    else:
        # The wrist's horizontal direction matters when grasping at the
        # bolt head. Keep its protruding shaft clear of the outer wall.
        near = [.41,.76,.14,-1.93,.20,.14,.51]
        far = [.12,.69,-.10,-1.91,.09,.20,.43]
        seed = far if target[0] > .54 else near
        phase = "LOWER"
        # Re-center a lagging hand instead of trailing an entire slot.
        residual = current - drop_point(plan, tracker, t, bias)
        if abs(residual[2]) < .07 and np.linalg.norm(residual[:2]) < .10:
            target[:2] -= np.clip(.6*residual[:2], -.018, .018)
        target[1] += follow_speed(tracker.vy) * TRACKING_DELAY
        target[2] += VERTICAL_SAG
    goal = pose(facing, seed, target, look)
    if phase == "LOWER":
        action = follow(state, goal, tracker.vy)
        action[:, FINGERS] = locked
        return action, phase
    return hold(state, goal, locked), phase


def over_cell(state, point):
    delta = grip(state) - point
    return np.all(abs(delta) < [.015, .017, .025])


def release(state, point, vy, previous=None, hanging=False, clear_thumb=False):
    # Continue the last arm command without stepping back to a lagging
    # measured pose when opening. Preserve only a small tracking offset.
    start = state.copy()
    if previous is not None and np.max(abs(previous[ARM]-state[ARM])) < .055:
        start[ARM] = previous[ARM]
    offset = np.clip(grip(start)-grip(state), -.010, .010)
    target = point + [0., DT*follow_speed(vy), .004] + offset
    q = reach(start, target, limit=.36)
    result = follow(start, q, vy, start=True)
    fingers = SPREAD if hanging else OPEN
    result[:, FINGERS] = state[FINGERS] + ramp(10)*(fingers-state[FINGERS])
    if clear_thumb:
        result[:, THUMB] = state[THUMB] + ramp(8)*(THUMB_DOWN-state[THUMB])
    return result


def follow_loaded_thumb(state, previous, vy, attempt):
    """Follow a delayed release only while the thumb still resists opening."""
    if attempt >= MAX_FOLLOW or abs(state[26]-previous[26]) < .002:
        return None
    # Continue from the last command, avoiding another tracking lag each chunk.
    start = state.copy()
    start[ARM] = previous[ARM]
    point = grip(start)
    target = point + [0., DT*follow_speed(vy), .018 if attempt == 0 else 0.]
    if point[2] < .89 or target[1] < -.405 or np.linalg.norm(grip(state)-point) > .025:
        return None
    goal = reach(start, target, limit=.36)
    if np.linalg.norm(grip(goal)-target) > .012:
        return None
    result = follow(start, goal, vy, start=True)
    result[:, FINGERS] = SPREAD
    result[:, THUMB] = previous[THUMB] + ramp(10)*(THUMB_DOWN-previous[THUMB])
    return result


def withdraw(state, vy=None, thumb=None):
    if vy is not None:
        # A shaft can leave the fingertips part-way through withdrawal.
        # Lift vertically in the moving cell frame until completely clear.
        positions = grip(state) + ramp() * [0., 0., .134]
        positions[:EXEC, 1] += np.arange(1, EXEC+1) * DT/EXEC * follow_speed(vy)
        result = np.empty((HORIZON, len(state)))
        q = state
        for step, target in enumerate(positions[:EXEC]):
            q = reach(q, target, limit=.14, steps=4)
            result[step] = q
        result[EXEC:] = q
        result[:, FINGERS] = SPREAD
        if thumb is not None:
            result[:, THUMB] = thumb
        return result
    target = grip(state) + [-.042, -.022, .159]
    goal = reach(state, target, limit=.84)
    return hold(state, goal, OPEN)

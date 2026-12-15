# SPDX-License-Identifier: Apache-2.0
"""WAM approach guidance and closed-loop, joint-space transport for L1."""
import numpy as np

from carry import inclination_reference, level_path
from rby1 import (ARMS, DT, EXEC, GRIP, HANDS, HEAD, HIGH, HORIZON, LEFT, LOW,
                  RIGHT, TORSO, grip, reach)

ARM = ARMS[LEFT]
FINGERS = HANDS[LEFT]
OPEN = np.array([.46, -.09, -.10, -.09, -.07, .18, .34, .31, .25, .22,
                 -.05, .03, .03, .03, .03, .0, .01, .01, .01, .01])


def ramp(steps=EXEC):
    u = np.clip(np.arange(1., HORIZON+1)[:, None] / steps, 0, 1)
    return u*u*(3 - 2*u)


def between(q, goal, steps=EXEC):
    return q + ramp(steps)*(goal - q)


def scan(q, wam, index):
    """Keep the WAM arm motion. Sweep from upstream to the reachable belt."""
    target = ([.36, .44], [.65, .50])[index]
    wam[:, HEAD] = between(q[HEAD], np.array(target), EXEC-2)
    return wam


def approach(q, wam, plan, t, side=LEFT):
    """Nudge WAM in Cartesian space, keeping its grasp timing and finger control."""
    if plan is None:
        return wam
    finish = wam[EXEC - 1]
    pt = grip(finish, side)
    xy = plan.at(t + DT)
    if not (.16 < xy[0] < 1.00):
        return wam
    # Approach the predicted near edge. Avoid chasing an already lifting bag.
    if q[HANDS[side][11:15]].mean() > .32 or pt[2] > grip(q, side)[2] + .04:
        return wam
    if pt[1] < plan.contact[1] - .135 and pt[2] > .995:
        # A box just in front of the next bag can stall the approach. Move
        # the open WAM hand above the rail before the intercept window ends.
        eta = plan.contact_time - (t + DT)
        urgency = np.clip((2.35 - eta) / 1.6, 0., 1.)
        high = max(1.075, pt[2] - .065)
        desired = np.array([plan.contact[0], plan.contact[1] - .046, high])
        delta = np.clip((desired - pt) * .63, -.11, .11) * urgency
        aligned = reach(finish, pt + delta, side, limit=.21, steps=8)
    elif pt[1] >= .38 and pt[2] < 1.14:
        desired = np.array([xy[0] - .057, plan.contact[1], plan.contact[2]])
        scale = float(np.clip((1.14 - pt[2]) / .25, 0., 1.))
        delta = np.clip((desired - pt) * [.38, .55, .18], -.048, .048) * scale
        aligned = reach(finish, pt + delta, side, limit=.14, steps=6)
    else:
        return wam
    arm = ARMS[side]
    wam[:, arm] += ramp() * (aligned[arm] - finish[arm])
    return wam


def curled(q, side=LEFT):
    """Wait through the early closing stroke before freezing the WAM targets."""
    hand = q[HANDS[side]]
    pip = hand[11:15]
    wrap = (hand[0] > 1.10 and np.count_nonzero(pip > .71) >= 2
            and pip.mean() > .65 and hand[16:20].mean() > .36)
    # The second common demonstration style pinches a seam using just
    # thumb and index, flexing the other fingers at the knuckles instead.
    pinch = (hand[0] > 1.16 and pip[0] > .93 and hand[16] > .53
             and hand[1:5].mean() > .27)
    return wrap or pinch


def unloaded(q, locked, side=LEFT):
    """When fabric slips, all 20 servos can reach their targets again."""
    error = np.abs(locked - q[HANDS[side]])
    # A seam held between two fingertips produces little resistance. Only
    # relinquish control when all joints have settled like an empty hand.
    return error.max() < .004 and np.linalg.norm(error) < .007



def opened(q, side=LEFT):
    hand = q[HANDS[side]]
    return hand[0] < .85 and np.mean(hand[11:15]) < .25 and np.mean(hand[16:20]) < .25


def over_tote(q, drop, side=LEFT):
    pt = grip(q, side)
    return np.all(np.abs(pt[:2] - drop[:2]) < [.13, .105]) and 1.045 < pt[2] < 1.43


def _posture(q, arm, waist, look, side=LEFT):
    out = q.copy()
    out[ARMS[side]], out[TORSO], out[HEAD] = arm, waist, look
    return out


def _spline(poses, interval=EXEC):
    """Cubic Hermite segments with shared velocities and stationary endpoints."""
    poses = np.asarray(poses)
    tangents = np.zeros_like(poses)
    a, b = np.diff(poses, axis=0)[:-1], np.diff(poses, axis=0)[1:]
    tangents[1:-1] = np.where(a*b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0)
    u = np.arange(1., interval+1)[:, None] / interval
    pieces = []
    for i in range(len(poses)-1):
        h = u*u*(3 - 2*u)
        pieces.append(poses[i] + h*(poses[i+1]-poses[i]) +
                      (1-u)**2*u*tangents[i] + (u-1)*u*u*tangents[i+1])
    return np.clip(np.vstack(pieces), LOW, HIGH)


def transport(q, locked, drop, side=LEFT):
    """Lift first, cross the rails with clearance, decelerate, then lower."""
    start = grip(q, side)
    poses = [q.copy()]
    above = q.copy()
    above[61] = np.clip(q[61], -.15, .15) if side == LEFT else q[61]
    above[HEAD] = [.78 - above[61] if side == RIGHT else .78, .32]
    lift = [np.clip(start[0]+.085, .38, .63), np.clip(start[1]-.043, .48, .67), 1.245]
    poses.append(reach(above, lift, side, angular_weight=.009))
    # Rounded posture seeds from the public L1 Train demonstrations. IK
    # corrects each seed to the desired grasp point and tote, in metres.
    arc_x = .68
    if side == LEFT:
        # A drop near the middle of the tote is farther across the body.
        # Lean toward it so the elbow can stay bent through the final turn.
        extension = np.clip((-.625 - drop[1]) / .055, 0., 1.)
        arc_x -= .04 * extension
        arc = _posture(q, [-1.10,.35,.42,-1.17,.48,.60,.48],
                       [.02,.58,-1.22,.58,.02,-.26], [.26,.12])
        across = _posture(q, [-1.29,.08,.12,-1.12,.44,.68,.49],
                          [.04 + .04*extension,.56,-1.23,.58,.03,-.54], [-.18,.36])
        lower = _posture(q, [-1.32,.11,-.32,-1.04,.45,.81,.65],
                         [.07 + .07*extension,.51,-1.27,.58,.05,-.70], [-.45,.68])
        # For a folded wrist, stay on the same side of the wrist pitch
        # singularity instead of reversing two roll joints under load.
        if q[5] < -.25 and q[6] < -.8:
            arc[4:7] = [1.70, -.85, -1.82]
            across[4:7] = [2.15, -.73, -2.08]
            lower[4:7] = [2.50, -.75, -2.22]
    else:
        # The belt and tote stay fixed in world space. A right-handed pick
        # starts with the torso facing left and needs a different sweep.
        arc = _posture(q, [-1.10,-.35,-.42,-1.17,-.48,.60,-.48],
                       [0.,.58,-1.22,.58,0.,.78], [-.64,.12], RIGHT)
        across = _posture(q, [-.92,-.46,-.27,-1.31,-.41,.73,-.38],
                          [0.,.55,-1.2,.58,0.,-.01], [-.62,.36], RIGHT)
        lower = _posture(q, [-.49,-.48,-.55,-1.44,-.39,.79,-.31],
                         [0.,.55,-1.2,.58,0.,-.39], [-.68,.62], RIGHT)
    poses.append(reach(arc, [arc_x, .05, 1.39], side))
    poses.append(reach(across, [drop[0] + .15, drop[1] + .18, 1.365], side))
    poses.append(reach(lower, drop, side, angular_weight=.008))
    result = level_path(_spline(poses), side, GRIP[side], inclination_reference(q, side))
    result[:, HANDS[side]] = locked
    return result


def release(q, drop, side=LEFT):
    out = between(q, reach(q, drop, side, limit=.22))
    out[:, HANDS[side]] = between(q[HANDS[side]], OPEN, 11)
    return out


def recover(q, side=LEFT):
    """Pull clear of the rim before swinging back to look upstream."""
    above = reach(q, grip(q, side) + [.055, .02, .16], side, limit=.52)
    above[HEAD] = [.28, .56]
    if side == RIGHT:
        ready = _posture(above, [.07,-.055,.53,-2.08,.32,.81,-.98],
                         [0.,.55,-1.23,.59,0.,.04], [.67,.52], RIGHT)
        above[HANDS[side]] = ready[HANDS[side]] = OPEN
        return _spline([q, above, ready])
    waiting = _posture(q, [-1.01,.46,.23,-1.22,.12,.98,.52],
                       [0.,.56,-1.23,.59,0.,-.13], [.76,.49])
    # Complete the torso turn before handing the next moving pick to WAM.
    # Otherwise the forearm can hide the label during most of its approach.
    ready = _posture(waiting, [-.48,.56,.42,-1.55,.36,.79,.18],
                     [-.015,.55,-1.23,.59,0.,.045], [.67,.52])
    if q[5] < -.25 and q[6] < -.8:
        waiting[4:7] = (above[4:7] + ready[4:7]) / 2
    for pose in (above, waiting, ready):
        pose[FINGERS] = OPEN
    return _spline([q, above, waiting, ready])

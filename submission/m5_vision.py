# SPDX-License-Identifier: Apache-2.0
"""Track the blue kitting tray and infer its empty cell in robot coordinates."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from rby1 import CENTRE, LEFT, PALM_FOCAL, grip, on_plane, palm, project

EYES = ("camera_ego_left", "camera_ego_right")
WRISTS = ("camera_wrist_left", "camera_wrist_right")
# Stereo estimates from public Train demonstrations, in metres. The belt
# runs along -Y. Index the four cells in base coordinates, not screen order.
RIM_Z = .835
SIZE = np.array([.272, .366])
CELLS = .25 * SIZE * np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]])
NOMINAL_SPEED = -.1


@dataclass
class Reading:
    t: float
    center: np.ndarray
    vacancy: np.ndarray


def _rim(rgb, state, right):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (98, 88, 94), (125, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        hull = cv2.convexHull(contour)
        if cv2.contourArea(hull) < 1700:
            continue
        corners = cv2.approxPolyDP(hull, .042 * cv2.arcLength(hull, True), True)[:, 0]
        if (len(corners) != 4 or np.any(corners < 3)
                or np.any(corners >= [637, 357])):
            continue
        pts = on_plane(state, corners, RIM_Z, right)[:, :2]
        center = pts.mean(axis=0)
        # Reject a forearm occluding a corner, or the long blue guard rails.
        if not (.48 < center[0] < .64 and -.60 < center[1] < 1.65):
            continue
        if np.max(abs(abs(pts - center) - SIZE / 2)) > .024:
            continue
        return center
    return None


def _vacancy(rgb, state, center, right):
    """An empty cell shows a continuous blue floor. Metal interrupts that patch."""
    span = np.array([[-.043, -.041], [.036, -.041], [.036, .059], [-.043, .059]])
    corners = (center + CELLS[:, None] + span).reshape(-1, 2)
    uv = project(state, np.c_[corners, np.full(16, .792)], right)
    pixels = np.rint(uv).astype(np.int32).reshape(4, 4, 2)
    scores = []
    for cell in pixels:
        x, y, w, h = cv2.boundingRect(cell)
        if x < 0 or x + w > 640 or y < 0 or y + h > 360:
            return None
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, cell - [x, y], 1)
        red, green, blue = rgb[y:y+h, x:x+w][mask != 0].astype(np.int16).T
        metal = (blue < 34) | (blue-red < 26) | (green-red < 7)
        floor = (blue > 100) & (blue-red > 60)
        scores.append(floor.mean() - .7 * metal.mean())
    return np.array(scores)


def measure(images, state, t):
    eyes = []
    for right, key in enumerate(EYES):
        center = _rim(images[key], state, right)
        if center is None:
            continue
        scores = _vacancy(images[key], state, center, right)
        if scores is not None:
            eyes.append((center, scores))
    if not eyes:
        return None
    if len(eyes) == 2 and np.linalg.norm(eyes[0][0]-eyes[1][0]) > .035:
        return None
    centers, votes = zip(*eyes)
    return Reading(t, np.mean(centers, axis=0), np.mean(votes, axis=0))


class KitTracker:
    """Compensate head rotation before estimating belt velocity from time differences."""
    def __init__(self):
        self.history = deque(maxlen=18)
        self.vy = NOMINAL_SPEED
        self.slot = None
        self.margin = 0.

    def at(self, t):
        if not self.history:
            return None
        centers = [r.center + [0., (t-r.t) * self.vy] for r in self.history]
        return np.median(centers, axis=0)

    def update(self, sample):
        if sample is None:
            return False
        predicted = self.at(sample.t)
        if predicted is not None:
            if sample.t <= self.history[-1].t:
                return False
            dt = sample.t - self.history[-1].t
            if np.linalg.norm(sample.center - predicted) > .055 + .055 * dt:
                return False
        self.history.append(sample)
        pairs = [(b.center[1]-a.center[1])/(b.t-a.t)
                 for a, b in combinations(self.history, 2) if b.t-a.t >= .48]
        valid = [v for v in pairs if -.20 < v < -.04]
        if valid:
            speed = np.median(valid)
            # Short-baseline estimates are sensitive to a pixel of edge jitter.
            w = min(1., len(self.history)/5)
            self.vy = float(w*speed + (1-w)*NOMINAL_SPEED)
        votes = np.median([r.vacancy for r in self.history], axis=0)
        best, runner_up = np.argsort(votes)[-2:][::-1]
        self.margin = float(votes[best] - votes[runner_up])
        if self.slot is None or self.margin > .055:
            self.slot = int(best)
        return True


def _shaft_paths():
    # In left wrist pixels the grasp is just below the fingertips. Search
    # rays from there for a dark narrow shaft with lighter flanks. The rays
    # stay fixed in this camera even as the arm moves across the belt.
    x, y, degrees = np.mgrid[285:403:7, 146:192:10, -66:67:6].reshape(3, -1)
    u, v = np.sin(np.radians(degrees)), np.cos(np.radians(degrees))
    along = np.arange(5, 173, 8)
    cx = x[:, None] + u[:, None]*along
    cy = y[:, None] + v[:, None]*along
    across = np.array([-33, -26, -8, 0, 8, 26, 33])[:, None]
    tx = cx[:, None, :] + v[:, None, None]*across
    ty = cy[:, None, :] - u[:, None, None]*across
    offsets = np.clip(np.rint(ty), 0, 359)*640 + np.rint(tx)
    return offsets.astype(np.int32), cx, cy


_SHAFT, _X_END, _Y_END = _shaft_paths()


def hanging_bolt(wrist_rgb):
    """Estimate the location of a hanging bolt end in the left wrist frame."""
    r, g, b = cv2.split(wrist_rgb)
    dark = ((r < 23) & (g < 23) & (b < 25) & (cv2.subtract(b, r) < 12))
    votes = dark.ravel()[_SHAFT]
    inside = votes[:, 2:5].mean(axis=1)
    outer = votes[:, (0, 1, 5, 6)].mean(axis=1)
    score = (inside - 1.04*outer - .22).cumsum(axis=1)
    score[(_Y_END < 235) | (_Y_END > 344)] = 0
    i, j = np.unravel_index(score.argmax(), score.shape)
    if score[i, j] < 5.35 or inside[i, :j+1].mean() < .78:
        return None
    tip = np.array([_X_END[i, j], _Y_END[i, j]])
    # A blue rim in shadow or the rail behind it can give a stronger line
    # than the bolt. Require dark, nearly neutral steel close to the pinch.
    if not 222 < tip[0] < 496 or tip[1] < 240:
        return None
    samples = wrist_rgb.reshape(-1, 3)[_SHAFT[i, 2:5, :j+1]]
    red, green, blue = np.median(samples, axis=(0, 1))
    if green > 10 or blue-red > 6:
        return None
    return tip


def bolt_offset(slot, tip, state=None):
    """Estimate the horizontal displacement of the bolt center from grip()."""
    if tip is None:
        # Typical horizontal M24 offset with the two approach postures.
        return np.array([.021, -.044] if CELLS[slot, 0] > 0 else [.004, -.033])
    side = np.clip((350.-tip[0])*.00047, -.035, .040)
    prior = np.array([-.013, side])
    if state is None:
        return prior
    # At the tray, convert the end ray back to the base frame to account
    # for the roll of the wrist and the torso yaw. Optical depth is an
    # estimate, so limit how far this can move the midpoint in one update.
    camera, rotation = palm(state, LEFT)
    ray = np.r_[(tip-CENTRE)/PALM_FOCAL, 1.]
    end = camera + .153 * (rotation @ ray)
    midpoint = .5 * (end-grip(state))[:2]
    return prior + np.clip(.65*(midpoint-prior), -.012, .012)

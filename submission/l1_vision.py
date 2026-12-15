# SPDX-License-Identifier: Apache-2.0
"""Metric bag observations from the four allowed RGB inputs and measured joints."""
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

from rby1 import BASELINE, CENTRE, FOCAL, PALM_FOCAL, head, palm, project

# Estimated from public Train RGB with stereo and the published camera model.
TOP_Z = .885
TOTE_RIM = np.array([.23, -.68, 1.01])
BELT_PRIOR = -.20
SCALE = 400.
ORIGIN = np.array([.04, 1.00])
WIDTH, HEIGHT = 624, 248
_GRID = np.array([[1 / SCALE, 0, ORIGIN[0]],
                  [0, -1 / SCALE, ORIGIN[1]], [0, 0, 1]])
EYES = ('camera_ego_left', 'camera_ego_right')
WRISTS = ('camera_wrist_left', 'camera_wrist_right')


@dataclass
class Detection:
    xy: np.ndarray
    confidence: float
    view: str
    kind: str = "bag"


def _rectify(image, pos, R, focal, height=TOP_Z):
    """Undo camera motion by mapping the belt plane into a common top view."""
    K = np.array([[focal, 0, CENTRE[0]], [0, focal, CENTRE[1]], [0, 0, 1]])
    plane = np.eye(3)
    plane[:, 2] = [0, 0, height] - pos
    H = K @ R.T @ plane @ _GRID
    if H[2] @ [WIDTH / 2, HEIGHT / 2, 1] < .03:
        return None
    return cv2.warpPerspective(image, H, (WIDTH, HEIGHT),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _candidates(top, view):
    """Find shipping labels or light bags. Exclude cardboard even with a white label."""
    if top is None:
        return []
    r, g, b = cv2.split(top)
    mask = cv2.inRange(top, (141, 137, 133), (255, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for contour in contours:
        area = cv2.contourArea(contour) / SCALE ** 2
        if not .0028 < area < .152:
            continue
        (x, y), (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < 15 or max(w, h) > 193 or min(w, h) < .23 * max(w, h):
            continue
        xy = ORIGIN + np.array([x, -y]) / SCALE
        if not (.12 < xy[0] < 1.56 and .494 < xy[1] < .903):
            continue
        fill = area * SCALE ** 2 / (w*h)
        if fill < .39:
            continue
        i, j = round(x), round(y)
        roi = np.s_[max(0, j-56):j+56, max(0, i-68):i+68]
        red, green, blue = (ch[roi].astype(np.int16) for ch in (r, g, b))
        brown = (red > green + 19) & (green > blue + 10) & (red > 85)
        pink = (red > green + 40) & (blue > green + 24)
        if brown.mean() > .085:
            kind = "box"
        else:
            kind = "bag"
        # Labels are printed off-centre, typically on the upstream half.
        wide = max(w, h) / SCALE > .215 or area > .030
        if not wide:
            if h > w:
                angle -= 90
            tilt = np.deg2rad((angle + 90) % 180 - 90)
            if abs(tilt) > .9:
                tilt = 0
            xy -= [.048 * np.cos(tilt), .024 - .048 * np.sin(tilt)]
        # Cardboard and the arm may also have bright patches. Verify the
        # local appearance and (for head views) parallax before trusting one.
        conf = .48 + .28 * fill + .10 * (area > .009) + .08 * (pink.mean() > .06)
        if np.mean(red > 237) > .11 or np.mean(blue > green + 22) > .32:
            conf *= .55
        results.append(Detection(xy, float(conf), view, kind))
    return results


def _parallax(q, xy, pair):
    """Check that label texture matches across eyes at the expected belt height."""
    pt = [*xy, TOP_Z]
    x, y = np.rint(project(q, pt)).astype(int)
    right_x = int(round(project(q, pt, True)[0]))
    if not (40 < x < 600 and 24 < y < 336 and 40 < right_x < 600):
        return .55
    left, right = pair
    template = left[y-19:y+20, x-28:x+29]
    search = right[y-19:y+20, right_x-32:right_x+33]
    if template.std() < 6:
        return .45
    costs = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)[0]
    return float(np.max(costs[2:7]))


def detect(images, q):
    """Use wrist views for occlusion recovery and never double-count a stereo pair."""
    p, R = head(q)
    pair = [cv2.cvtColor(images[key], cv2.COLOR_RGB2GRAY) for key in EYES]
    candidates = []
    for side, view in enumerate(EYES):
        origin = p + side * BASELINE * R[:, 0]
        top = _rectify(images[view], origin, R, FOCAL)
        for det in _candidates(top, view):
            score = _parallax(q, det.xy, pair)
            if score > .21:
                det.confidence *= np.clip(score + .10, .15, 1.)
                candidates.append(det)
    for side, view in enumerate(WRISTS):
        p, R = palm(q, side)
        if p[2] < TOP_Z + .07:
            continue
        top = _rectify(images[view], p, R, PALM_FOCAL)
        for det in _candidates(top, view):
            ray = (np.r_[det.xy, TOP_Z] - p) @ R
            if ray[2] < .12 or ray[1] / ray[2] < -.22:
                continue
            det.confidence *= .66
            candidates.append(det)
    merged = []
    for d in sorted(candidates, key=lambda d: -d.confidence):
        if d.confidence < .36:
            continue
        other = next((e for e in merged if np.linalg.norm(e.xy - d.xy) < .14), None)
        if other is None:
            merged.append(d)
        elif other.kind == d.kind and d.view != other.view:
            if np.linalg.norm(other.xy - d.xy) < .06 and d.view in EYES:
                other.xy = (other.xy + d.xy) / 2
            other.confidence = min(1., other.confidence + .075)
    return merged


@dataclass
class Track:
    ident: int
    kind: str
    moving: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=8))
    velocity: np.ndarray = field(default_factory=lambda: np.array([BELT_PRIOR, 0.]))

    @property
    def last(self):
        return self.history[-1][0]

    def at(self, seconds):
        points = [d.xy + self.velocity * (seconds - t) for t, d in self.history]
        return np.median(points, axis=0)

    def add(self, t, detection):
        self.history.append((t, detection))
        speeds, head_speeds = [], []
        for (ta, a), (tb, b) in combinations(self.history, 2):
            if tb - ta < .3:
                continue
            v = (b.xy - a.xy) / (tb - ta)
            if -.37 < v[0] < -.075 and abs(v[1]) < .12:
                speeds.append(v)
                if a.view in EYES and b.view in EYES:
                    head_speeds.append(v)
        if speeds:
            self.moving = True
            v = np.median(head_speeds or speeds, axis=0)
            # The belt moves along -X. Suppress sideways jitter from occlusions.
            self.velocity = np.array([v[0], np.clip(v[1] * .15, -.008, .008)])


class Tracker:
    def __init__(self):
        self.tracks = {}
        self.serial = 0

    def update(self, t, detections):
        for k, tr in list(self.tracks.items()):
            if t - tr.last > 3.2 or tr.at(t)[0] < -.05:
                del self.tracks[k]
        available = list(self.tracks.values())
        for d in detections:
            pairs = [(np.linalg.norm(tr.at(t) - d.xy), tr) for tr in available if tr.kind == d.kind]
            dist, tr = min(pairs, key=lambda p: p[0], default=(np.inf, None))
            if dist < .14:
                available.remove(tr)
            elif d.confidence >= .48:
                self.serial += 1
                tr = self.tracks[self.serial] = Track(self.serial, d.kind)
            else:
                continue
            tr.add(t, d)

    def incoming(self, t):
        valid = [tr for tr in self.tracks.values() if tr.kind == "bag" and t - tr.last < 1.6
                 and tr.moving and tr.at(t)[0] > .15]
        # One parcel may produce two candidates (the white label and
        # packaging). Keep the most reliable track in a local group.
        ordered = sorted(valid, key=lambda tr: (-len(tr.history), -tr.history[-1][1].confidence))
        distinct = []
        for tr in ordered:
            if all(np.linalg.norm(tr.at(t) - old.at(t)) > .24 for old in distinct):
                distinct.append(tr)
        return sorted(distinct, key=lambda tr: tr.at(t)[0])

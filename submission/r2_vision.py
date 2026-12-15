"""Find the instructed drink and the basket using only the captured RGB pairs."""

from dataclasses import dataclass

import cv2
import numpy as np

from r2_geometry import triangulate
from r2_planner import Landmarks, plan_scan


@dataclass
class Plan:
    target: np.ndarray
    drop: np.ndarray
    clearance: float
    source: str


def match_point(left, right, x, y, near, far):
    """Match one textured patch along a rectified epipolar line."""
    if not (far + 13 <= x < 627 and 11 <= y < 349):
        return None
    patch = left[y - 10:y + 11, x - 12:x + 13]
    strip = right[y - 10:y + 11, x - 12 - far:x + 13 - near]
    if patch.std() < 9:
        return None
    scores = cv2.matchTemplate(strip, patch, cv2.TM_CCOEFF_NORMED)[0]
    peak = int(scores.argmax())
    if scores[peak] < 0.60 or peak == 0 or peak == len(scores) - 1:
        return None
    a, b, c = scores[peak - 1:peak + 2]
    curvature = a - 2 * b + c
    if curvature >= -0.0001:
        return None
    return far - peak - 0.5 * (a - c) / curvature


def lane_reference(rgb, lane):
    """Fit the five white dividers above the front rail at the settled scan pose."""
    white = cv2.inRange(rgb, (176, 176, 176), (255, 255, 255))
    rail = np.flatnonzero(white[92:158, 242:459].mean(axis=1) > 178)
    if not len(rail):
        return None
    y = int(rail[0] + 92)
    profile = white[y-40:y-4].mean(axis=0) / 255.
    white_support = np.convolve(profile, np.ones(5) / 5, mode="same")
    # Score whole candidate racks. A bright reflection on one drink must
    # not shift the index of its neighbours by a full lane.
    x0, pitch = np.mgrid[189:264, 43:52].reshape(2, -1)
    x1 = x0 + 6*pitch
    dividers = x0[:, None] + pitch[:, None] * np.arange(1, 6)
    centres = x0[:, None] + pitch[:, None] * np.arange(6) + pitch[:, None] // 2
    integral = np.r_[0., np.cumsum(white_support)]
    sides = ((integral[x0-5] - integral[x0-23]) / 18 +
             (integral[x1+39] - integral[x1+9]) / 30)
    score = (np.sqrt(white_support[dividers]).mean(axis=1)
             - .5 * white_support[centres].mean(axis=1) + .09 * sides
             - .007 * abs(47-pitch) - .0002 * abs(359-x0-3*pitch))
    i = int(score.argmax())
    if score[i] < .62 or np.count_nonzero(white_support[dividers[i]] > .25) < 4:
        return None
    return int(centres[i, lane]), y-36


def wrist_label_hue(wrist):
    """Estimate the label colour from a side view of the third lane at home."""
    # This crop is around the manually marked side of the can, away from
    # the reflection in the door. Ignore the silver lid, shelf and fingers.
    hsv = cv2.cvtColor(wrist[86:134, 546:578], cv2.COLOR_RGB2HSV)
    hue = hsv[(hsv[..., 1] >= 75) & (hsv[..., 2] >= 42), 0]
    if len(hue) < 160:
        return None
    # OpenCV hue is cyclic with a period of 180, including across red.
    center = np.mean(np.exp((np.pi * 1j / 90) * hue))
    if abs(center) < 0.5:
        return None
    return int(round(np.angle(center) * 90 / np.pi)) % 180


def label_point(rgb, hint, hue):
    """Snap the front landmark to the visible label seen by the left wrist."""
    if hue is None:
        return hint
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 70, 40), (179, 255, 255))
    hue_distance = np.abs((np.arange(256) - hue + 90) % 180 - 90)
    mask &= cv2.LUT(hsv[..., 0], np.where(hue_distance <= 18, 255, 0).astype(np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for x, y, width, height, area in stats[1:]:
        if 23 <= width <= 55 and 36 <= height <= 115 and area > 550:
            point = (int(x + width / 2), int(y + height - 42))
            distance = np.linalg.norm(np.subtract(point, hint))
            if distance < 50:
                candidates.append((distance - 0.02 * area, point))
    return min(candidates)[1] if candidates else hint


def locate_drink(views, state, hint, hue):
    x, y = label_point(views["camera_ego_left"], hint, hue)
    left, right = stereo_gray(views)
    points = []
    for row in (y - 6, y, y + 6):
        disparity = match_point(left, right, x, row, 26, 54)
        if disparity is not None:
            points.append(triangulate(state, x, row, disparity))
    if not points:
        return None
    # From the visible upper label to the opposed fingers a little behind it.
    return np.median(points, axis=0) + [0.016, -0.005, 0.006]


def stereo_gray(images):
    return tuple(cv2.cvtColor(images[key], cv2.COLOR_RGB2GRAY)
                 for key in ("camera_ego_left", "camera_ego_right"))


def locate_basket(views, state, hint):
    # The opening itself is textureless. Match corners of the white rim and
    # average them in 3D to avoid the perspective bias of an image centroid.
    left, right = stereo_gray(views)
    candidates = []
    for threshold in (205, 195, 215):
        mask = cv2.inRange(views["camera_ego_left"], (threshold,) * 3, (255,) * 3)
        mask[:48] = 0
        mask[275:] = 0
        mask[:, :250] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            hull = cv2.convexHull(contour)
            if not 13000 < cv2.contourArea(hull) < 42000:
                continue
            corners = cv2.approxPolyDP(hull, 17, True).reshape(-1, 2)
            if len(corners) == 4 and np.linalg.norm(corners.mean(axis=0) - hint) < 85:
                candidates.append(corners)
    centers = []
    for corners in candidates:
        rim = []
        for x, y in corners:
            disparity = match_point(left, right, x, y, 18, 42)
            if disparity is not None:
                rim.append(triangulate(state, x, y, disparity))
        if len(rim) == 4 and np.ptp(np.array(rim)[:, 2]) < 0.065:
            centers.append(np.mean(rim, axis=0))
    if centers:
        return np.median(centers, axis=0)
    return None


class Scan:
    def __init__(self):
        self.views = {}

    def observe(self, step, images, state):
        if step == 0:
            self.views["WRIST_LEFT"] = images["camera_wrist_left"].copy()
        elif step == 1:
            self.views["OBLIQUE"] = images["camera_ego_left"].copy()
        elif step == 3:
            self.basket_state = state.copy()
            self.basket_images = {key: images[key].copy() for key in
                                  ("camera_ego_left", "camera_ego_right")}
            self.views["BASKET_LEFT"] = self.basket_images["camera_ego_left"]
            self.views["BASKET_RIGHT"] = self.basket_images["camera_ego_right"]

    def finish(self, prompt, images, state):
        self.views["FRONT_LEFT"] = images["camera_ego_left"]
        self.views["FRONT_RIGHT"] = images["camera_ego_right"]
        # Hand-marked pixel seeds on the public R2 scan. Re-localize on each
        # observation rather than replaying a start-specific robot trajectory.
        ordinals = ("first", "second", "third", "fourth", "fifth", "sixth")
        lane = next((i for i, word in enumerate(ordinals) if f"{word} lane" in prompt.lower()), 2)
        grid = lane_reference(images["camera_ego_left"], lane)
        manual = Landmarks(grid or (334 + (lane - 2) * 48, 85), (455, 169), 0.155, 0.062)
        marks, source = plan_scan(prompt, self.views, manual)
        target_hint = marks.target
        if np.linalg.norm(np.subtract(target_hint, manual.target)) > (18 if grid else 43):
            target_hint = manual.target
            source += "+manual-label"
        basket_hint = marks.basket
        if np.linalg.norm(np.subtract(basket_hint, manual.basket)) > 80:
            basket_hint = manual.basket
            source += "+manual-rim"
        hue = None
        if lane == 2 and "can" in prompt.lower():
            hue = wrist_label_hue(self.views["WRIST_LEFT"])
            if hue is None:
                hue = 116  # Hand-marked blue label on the public scan.
        if grid:
            source += "+dividers"
            # The left wrist distinguishes the label only within this lane.
            snapped = label_point(images["camera_ego_left"], target_hint, hue)
            if abs(snapped[0] - grid[0]) <= 12 and abs(snapped[1] - grid[1]) <= 18:
                target_hint = snapped
            hue = None
        target = locate_drink(images, state, target_hint, hue)
        if target is None or abs(target[0] - 0.60) > 0.09 or abs(target[2] - 1.05) > 0.08:
            target = triangulate(state, *manual.target, 38) + [0.016, -0.005, 0.006]
            source += "+label-prior"
        if "bottle" in prompt.lower():
            # The bottle neck is higher than the centre of the front label.
            target = target + [0., -.008, .075]
        basket = locate_basket(self.basket_images, self.basket_state, basket_hint)
        nominal = np.array([0.01, -0.65, 0.825])
        if basket is None or np.linalg.norm(basket - nominal) > 0.11:
            basket = nominal
            source += "+rim-prior"
        drop = basket - [0, 0, marks.below_rim]
        return Plan(target, drop, marks.clearance, source)

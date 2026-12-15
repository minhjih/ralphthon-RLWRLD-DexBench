# SPDX-License-Identifier: Apache-2.0
"""Phase and time management for the moving kit box."""
import os
from collections import deque
from http.client import HTTPException

import numpy as np

from m5_motion import (FINGERS, MAX_FOLLOW, THUMB, Grasp, carry, drop_point,
                       follow_loaded_thumb, over_cell, release, scan, staging,
                       unloaded, withdraw)
from m5_planner import View, local_plan, start_plan
from m5_vision import WRISTS, KitTracker, bolt_offset, hanging_bolt, measure
from rby1 import DT, EXEC, HIGH, HORIZON, LOW, grip, wam_chunk


# 파지가 감지된 뒤 손가락을 동결하기까지 기다리는 호출 수. 1 호출 = DT = 0.533 초.
# 0 이면 원래 동작(감지 즉시 동결)이다.
GRASP_DELAY = int(os.environ.get("DEXBENCH_M5_GRASP_DELAY", "4"))


def is_m5(prompt):
    words = prompt.lower()
    return "kit box" in words and ("parts bin" in words or "empty compartment" in words)


class Kitting:
    def __init__(self, base, prompt, q):
        self.base, self.prompt, self.home = base, prompt, q.copy()
        self.index = self.calls = self.errors = self.slips = 0
        self.monitor = Grasp()
        self.tracker = KitTracker()
        self.views = deque(maxlen=6)
        self.pending = self.planner_result = None
        self.hanging = None
        self.clear_thumb = False
        self.follow_steps = 0
        self.hold_since = None
        self.plan = self.prev = self.locked = self.bias = self.retreat = None
        self.phase = "SCAN"

    def reset_seen(self, prompt, q):
        return prompt != self.prompt or (self.index > 1 and
            np.max(abs(q-self.home)) < .015 and np.max(abs(self.prev-q)) > .08)

    def _observe(self, images, state, t):
        if self.pending is not None and self.pending.done():
            candidate = self.pending.result()
            self.pending = None
            self.planner_result = candidate.source
            if (candidate.source == "openai" and self.phase not in ("LOWER", "ABOVE")
                    and (candidate.slot == self.plan.slot or
                         (self.locked is None and self.tracker.margin < .1))):
                candidate.height = self.plan.height
                self.plan = candidate
        sample = measure(images, state, t)
        if not self.tracker.update(sample):
            return
        if self.plan is None:
            self.views.append(View(t, state.copy(), images))
            # Wait until the upstream view is large enough to tell steel
            # hardware from the blue dividers. Use only one network call.
            if len(self.views) >= 3 and sample.center[1] < 1.08:
                self._plan()
        elif (self.locked is None and self.tracker.margin > .16
              and self.tracker.slot != self.plan.slot):
            self.plan = local_plan(self.tracker)
            self.plan.source = "rgb-refined"

    def _plan(self):
        self.calls += 1
        self.plan = local_plan(self.tracker)
        self.pending = start_plan(self.prompt, self.views, self.tracker)
        self.views.clear()

    def _pick(self, images, state):
        try:
            action = wam_chunk(self.base, images, state, self.prompt)
        except (OSError, HTTPException, RuntimeError, ValueError, KeyError, TypeError):
            self.errors += 1
            action = np.tile(state if self.prev is None else self.prev, (HORIZON, 1))
        self.phase = "SCAN" if self.index < 4 else "PICK"
        return scan(action, state, self.index)

    def _step(self, images, state, t):
        if self.phase == "DONE":
            return self.retreat
        if self.phase == "OPEN":
            hanging = self.hanging is not None
            if state[37:41].mean() > .27 and self.follow_steps < MAX_FOLLOW:
                self.follow_steps += 1
                return release(state, grip(state), self.tracker.vy, self.prev,
                               hanging, self.clear_thumb)
            if hanging:
                extra = follow_loaded_thumb(state, self.prev, self.tracker.vy, self.follow_steps)
                if extra is not None:
                    self.follow_steps += 1
                    return extra
            out = withdraw(state, self.tracker.vy if hanging else None,
                           self.prev[THUMB] if hanging else None)
            self.retreat = np.tile(out[EXEC-1], (HORIZON, 1))
            self.phase = "DONE"
            return out
        self._observe(images, state, t)
        if self.locked is not None and unloaded(state, self.locked):
            self.slips += 1
            self.locked = self.bias = self.hanging = None
            if self.plan is not None:
                self.plan.height = local_plan(self.tracker, self.plan.slot).height
            self.monitor = Grasp()
        if self.locked is None:
            tip = None
            if state[37:41].mean() > .38 and grip(state)[2] > .855:
                tip = hanging_bolt(images[WRISTS[0]])
            if not self.monitor.holding(state, self.prev, t, tip is not None):
                self.hold_since = None
                return self._pick(images, state)
            # 파지가 감지됐다고 바로 동결하지 않는다. GRASP_DELAY 호출 동안 계속
            # 집게 두어 손가락이 볼트를 더 감싸게 한 뒤 동결한다. 덜 감싼 채로
            # 굳으면 운반 중에 미끄러진다.
            if self.hold_since is None:
                self.hold_since = self.index
            if self.index - self.hold_since < GRASP_DELAY:
                return self._pick(images, state)
            self.locked = self.prev[FINGERS].copy()
            self.hanging = tip
            if tip is not None:
                # A shaft pinched between adjacent fingers can slide under
                # gravity. Preserve a little extra preload once, then freeze.
                error = self.locked-state[FINGERS]
                self.locked[1:5] += np.clip(.85*error[1:5], -.032, .032)
                self.locked = np.clip(self.locked, LOW[FINGERS], HIGH[FINGERS])
        if self.plan is None:
            if self.tracker.history and self.tracker.at(t)[1] < .83:
                self._plan()
            else:
                self.phase = "LIFT"
                return staging(state, self.locked)
        # The bolt can swing while crossing the belt. Track the visible end,
        # retaining the last estimate when it disappears behind the rim.
        at_tray = self.phase in ("ABOVE", "LOWER")
        if self.phase in ("LIFT", "WAIT", "CROSS", "ABOVE") or (at_tray and self.hanging is not None):
            tip = hanging_bolt(images[WRISTS[0]])
            if tip is not None and (self.hanging is None or np.linalg.norm(tip-self.hanging) < 83):
                self.hanging = tip
        self.bias = bolt_offset(self.plan.slot, self.hanging, state if at_tray else None)
        if self.hanging is not None:
            # Clear the divider even when the shaft swings back up.
            self.plan.height = max(self.plan.height, .939 if self.hanging[0] > 365 else .912)
        point = drop_point(self.plan, self.tracker, t, self.bias)
        if self.phase == "LOWER" and over_cell(state, point):
            self.phase = "OPEN"
            hanging = self.hanging is not None
            # A wide, loaded thumb already points down. Only peel a narrow
            # pinch, and only at the higher suspended-bolt clearance.
            self.clear_thumb = hanging and state[26] > -.40 and grip(state)[2] >= .89
            return release(state, point, self.tracker.vy, self.prev, hanging, self.clear_thumb)
        action, self.phase = carry(state, self.locked, self.plan, self.tracker, t, self.bias)
        return action

    def predict(self, images, state):
        out = np.clip(self._step(images, state, self.index * DT), LOW, HIGH)
        self.prev = out[EXEC-1].copy()
        self.index += 1
        return out

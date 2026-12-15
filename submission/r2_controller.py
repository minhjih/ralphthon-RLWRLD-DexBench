# SPDX-License-Identifier: Apache-2.0
"""Ralphthon R2. One scan, a WAM grasp and a joint-controlled transfer."""

import os
from http.client import HTTPException

import numpy as np

from rby1 import LEFT, RIGHT, wam_chunk
from wrist_view import WristView, grasp_prompt
from r2_geometry import PINCH, hand_frame
from r2_motion import (EXECUTE, GraspMonitor, guide_approach, scan_action,
                       transfer, transfer_chunk)
from r2_vision import Scan


def trace(*args):
    if os.getenv("R2_TRACE") == "1":
        print("[R2]", *args, flush=True)


def is_r2(prompt):
    text = prompt.lower()
    return ("refrigerator" in text or "fridge" in text) and "basket" in text


class Retrieval:
    def __init__(self, base, prompt, state):
        self.base = base
        self.home = state.copy()
        self.prompt = prompt
        self.wam_prompt = prompt
        self.observer = WristView(state, LEFT)
        self.scan = Scan()
        self.step = 0
        self.plan = None
        self.previous = None
        self.path = None
        self.cursor = 0

    def reset_seen(self, prompt, state):
        # The server supplies no episode id. Public resets return the robot
        # to its open-handed home pose, including all 40 finger joints.
        return (prompt != self.prompt or
                (self.previous is not None and np.max(np.abs(state - self.home)) < 0.001))

    def predict(self, images, state):
        base = self.base
        if self.plan is None:
            self.scan.observe(self.step, images, state)
            settled = np.max(np.abs(state[:16] - self.home[:16])) < 0.012
            if self.step < 6 or (not settled and self.step < 11):
                actions = scan_action(self.home, state, self.step, base.horizon)
                self.step += 1
                return actions
            self.plan = self.scan.finish(self.prompt, images, state)
            self.scan = None
            self.monitor = GraspMonitor(self.plan.target)
            trace("scan", self.step, self.plan)

        if self.path is None:
            if self.previous is not None and self.monitor.holding(state, self.previous):
                self.path = transfer(state, self.previous, self.plan, self.monitor.shelf_up)
                trace("grasp confirmed, carrying")
            else:
                # Lane selection was more reliable with the original view and
                # wording. Change them only after an empty withdrawal.
                if (self.observer.goal is None and self.monitor.reached
                        and hand_frame(state, PINCH)[0][0] < self.plan.target[0] - .22):
                    self.observer.aim(state, self.plan.target)
                    self.wam_prompt = grasp_prompt(self.prompt, RIGHT)
                try:
                    actions = wam_chunk(base, images, state, self.wam_prompt)
                except (RuntimeError, OSError, HTTPException, TypeError, KeyError, ValueError) as exc:
                    trace("WAM unavailable", type(exc).__name__)
                    hold = self.previous if self.previous is not None else state
                    return np.tile(hold, (base.horizon, 1))
                actions = guide_approach(actions, self.plan)
                if self.observer.goal is not None:
                    self.observer.apply(actions, state)
                self.previous = actions[EXECUTE - 1].copy()
                return actions

        actions, self.cursor = transfer_chunk(
            self.path, self.cursor, state, self.plan.drop, base.horizon,
        )
        return actions

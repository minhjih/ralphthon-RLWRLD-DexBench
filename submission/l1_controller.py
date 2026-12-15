# SPDX-License-Identifier: Apache-2.0
"""Episode-local L1 controller. The only runtime inputs are RGB, joints and text."""
from collections import deque
from http.client import HTTPException
import os

import numpy as np

from l1_motion import (approach, between, curled, opened, over_tote, recover,
                       release, scan, transport, unloaded)
from l1_planner import Frame, Planner
from rby1 import (ARMS, DT, EXEC, GRIP, HANDS, HORIZON, HIGH, LEFT, LOW, OFFSETS,
                  RIGHT, grip, reach, wam_chunk, wrist)
from l1_vision import TOP_Z, TOTE_RIM, Tracker, detect
from wrist_view import WristView, grasp_prompt


def is_l1(prompt):
    s = prompt.lower()
    return "bag" in s and ("conveyor" in s or "tote" in s)


def copy_hand(output, source, side):
    """Copy exactly one arm and its 20 interleaved fingers, never the torso."""
    for joints in (ARMS[side], HANDS[side]):
        output[:, joints] = source[..., joints]


class Conveyor:
    def __init__(self, base, prompt, q, planner=None, alternate=None):
        self.base = base
        self.prompt = prompt
        self.alternate = (os.getenv("L1_ALTERNATE") == "1") if alternate is None else alternate
        self.picker = LEFT
        self.carrier = None
        self.wam_hand = None
        self.ready = q.copy()
        self.free_attempts = 0
        self.fallback = False
        self.observer = WristView(q, RIGHT)
        self.observer.aim(q, np.array([.68, .69, TOP_Z]))
        self.initial = q.copy()
        self.planner = planner if planner is not None else Planner()
        self.frames = deque(maxlen=5)
        self.tracker = Tracker()
        self.tote_frame = None
        self.phase = "SCAN"
        self.index = self.released = self.retries = 0
        self.plan = self.locked = self.path = self.prev = None
        self.drop = TOTE_RIM + [.06, .055, .16]
        self.low_t = -100.
        self.wam_errors = self.slips = 0

    def reset_seen(self, prompt, q):
        if prompt != self.prompt:
            return True
        if self.prev is None:
            return False
        # No episode id is sent. Detect a return to the fully open reset
        # posture, including the head, even for identical consecutive prompts.
        at_start = (np.max(abs(q[:16] - self.initial[:16])) < .045 and
                    np.max(abs(q[16:56] - self.initial[16:56])) < .03 and
                    np.max(abs(q[56:] - self.initial[56:])) < .04)
        return at_start and (self.index > 2 or np.max(abs(self.prev[:16] - q[:16])) > .18)

    def _observe(self, images, q, t):
        frame = Frame(t, q.copy(), images)
        if self.phase == "CARRY":
            return
        if self.phase in ("DROP", "OPEN"):
            # The other wrist can already see upstream while the head is
            # facing the tote. Do not track the bag about to be released.
            self.tote_frame = frame
            self.frames.append(frame)
            self.tracker.update(t, [item for item in detect(images, q) if item.xy[0] > .65])
            return
        self.frames.append(frame)
        self.tracker.update(t, detect(images, q))
        if self.phase == "RETURN":
            return
        if self.plan is not None:
            track = self.tracker.tracks.get(self.plan.track)
            if track is not None:
                self.plan.refine(track, t)
            if self.plan.at(t)[0] > .065:
                return
            self.plan = None
        if len(self.frames) >= 3:
            candidates = self.tracker.incoming(t)
            if candidates:
                self.plan = self.planner.plan(self.prompt, list(self.frames), candidates,
                                              self.released, self.tote_frame)
                if self.plan is not None:
                    self.drop = self.plan.drop.copy()

    def _next_chunk(self, on_done):
        chunk = self.path[:HORIZON]
        self.path = self.path[EXEC:]
        if not len(self.path):
            self.phase = on_done
        if len(chunk) < HORIZON:
            chunk = np.concatenate((chunk, np.repeat(chunk[-1:], HORIZON-len(chunk), axis=0)))
        return chunk

    def _wam(self, images, q):
        if self.wam_hand is not None:
            raise RuntimeError("Only one WAM request is allowed per observation")
        self.wam_hand = self.picker
        # Preserve the trained instruction for the usual left pick.
        text = grasp_prompt(self.prompt, self.picker) if self.picker == RIGHT else self.prompt
        try:
            return wam_chunk(self.base, images, q, text)
        except (OSError, HTTPException, RuntimeError, ValueError, KeyError, TypeError):
            self.wam_errors += 1
            return np.tile(q, (HORIZON, 1))

    def _right_out_of_reach(self, q, t):
        """Allow the torso to turn after a release, but do not lose the next bag."""
        if self.picker != RIGHT or not self.free_attempts:
            return False
        if self.plan is None:
            return self.free_attempts >= 3
        if self.plan.contact_time - t > 2.5:
            return False
        shoulder = wrist(q, RIGHT)[2][0]
        radius = np.linalg.norm(OFFSETS[3:5], axis=1).sum() + np.linalg.norm(GRIP[RIGHT])
        return np.linalg.norm(self.plan.contact - shoulder) > radius + .025

    def _pick(self, images, q, t):
        if self._right_out_of_reach(q, t):
            self.fallback = True
            self.alternate = False
            self.picker = LEFT
            self.low_t = -100.
        side = self.picker
        palm = grip(q, side)
        if palm[2] < .965 and .44 < palm[1] < .93:
            self.low_t = t
        if self.index >= 2 and curled(q, side) and t - self.low_t < 1.1 and palm[1] > .22:
            # Lock the last executed closing targets to preserve contact pressure.
            self.locked = self.prev[HANDS[side]].copy()
            self.path = transport(q, self.locked, self.drop, side)
            self.carrier = side
            self.picker = 1 - side if self.alternate else LEFT
            self.free_attempts = 0
            self.low_t = -100.
            self.tracker = Tracker()
            self.frames.clear()
            self.plan = None
            self.phase = "CARRY"
            return self._next_chunk("DROP")

        wam = self._wam(images, q)
        self.free_attempts += 1
        if self.alternate:
            copy_hand(wam, self.ready, 1 - side)
        if self.index < 2:
            if self.index == 1:
                self.phase = "PICK"
            return scan(q, wam, self.index)
        return approach(q, wam, self.plan, t, side)

    def _step(self, images, q, t):
        self._observe(images, q, t)
        side = self.carrier
        if self.phase == "CARRY":
            if unloaded(q, self.locked, side):
                # An empty hand is not a successful placement. Let WAM retry
                # while the missed bag may still be in the reachable belt area.
                self.phase = "PICK"
                self.slips += 1
                self.picker = side
                self.carrier = None
                self.ready = q.copy()
                self.low_t = -100.
                self.locked = self.path = None
                self.frames.clear()
                self.tracker = Tracker()
                self.plan = None
                return self._pick(images, q, t)
            return self._next_chunk("DROP")
        if self.phase == "DROP":
            if not over_tote(q, self.drop, side):
                goal = reach(q, self.drop, side, limit=.4, angular_weight=.006)
                correction = between(q, goal)
                correction[:, HANDS[side]] = self.locked
                return correction
            self.phase = "OPEN"
            return release(q, self.drop, side)
        if self.phase == "OPEN":
            if not opened(q, side) or not over_tote(q, self.drop, side):
                self.retries += 1
                return release(q, self.drop, side)
            self.released += 1
            self.phase = "RETURN"
            self.path = recover(q, side)
            self.ready = self.path[-1].copy()
            self.low_t = -100.
            self.plan = self.locked = None
            self.tote_frame = Frame(t, q.copy(), images)
        if self.phase == "RETURN":
            result = self._next_chunk("PICK")
            if self.phase == "PICK":
                self.carrier = None
            return result
        return self._pick(images, q, t)

    def predict(self, images, q):
        # Simulator time only advances by the executed part of each chunk.
        self.wam_hand = None
        result = self._step(images, q, self.index * DT)
        if self.alternate:
            if self.wam_hand is None:
                # The carrying hand owns the head and torso through recovery.
                # Start the other WAM arm on the very first rule-based frame.
                copy_hand(result, self._wam(images, q), self.picker)
        else:
            self.observer.apply(result, q)
        result = np.clip(result, LOW, HIGH)
        self.prev = result[EXEC - 1].copy()
        self.index += 1
        return result

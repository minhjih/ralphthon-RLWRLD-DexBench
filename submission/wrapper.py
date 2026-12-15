# SPDX-License-Identifier: Apache-2.0
"""hhmmkk7 의 과제별 컨트롤러 + soyeon 의 파지 유지 후처리.

두 방법은 층이 다르다.
  hhmmkk7  행동을 만든다 — 과제별 전용 컨트롤러 (L1 Conveyor / M5 Kitting / R2 Retrieval)
  soyeon   만들어진 행동을 다듬는다 — 손가락 굴곡을 앞당겨 닫고, 쥔 손이 잠깐
           풀리는 것을 억제한다 (의도적 릴리즈일 때는 페이드아웃)

겹치지 않으므로 직렬로 합친다: 컨트롤러가 (32, 62) 를 내면 그 위에 파지 후처리를 건다.
컨트롤러가 못 잡는 과제는 OpenWAM 원본에 후처리만 적용한다.
"""

import collections
import os

import cv2
import numpy as np
from base_client import CAMERAS, JOINT_NAMES, BaseClient
from dexbench_policy_server import ServedPolicy

from l1_controller import Conveyor, is_l1
from m5_controller import Kitting, is_m5
from r2_controller import Retrieval, is_r2

# soyeon 후처리가 건드리는 관절: 좌우 손가락의 굴곡 / 중간마디 / 말단마디
GRIP_JOINTS = {
    side: [i for i, name in enumerate(JOINT_NAMES)
           if name.startswith(side) and name.endswith(("_flex", "_pip", "_dip"))]
    for side in ("left_", "right_")
}


def hold_grip(actions, state):
    """soyeon-v1-15 의 파지 유지 후처리. 원본 로직을 그대로 옮긴다.

    1) lead closure — 모델 자신의 궤적 안에서 닫힘을 앞당긴다
    2) 쥔 손이 잠깐 풀리는 것을 억제한다. 다음 몇 스텝이 의도적 릴리즈를 가리키면
       개입을 서서히 거둔다.
    """
    actions = np.asarray(actions, dtype=np.float64)
    state = np.asarray(state, dtype=np.float64)
    for joints in GRIP_JOINTS.values():
        if not joints:
            continue
        flex = actions[:, joints]
        flex[:-2] += np.clip(flex[2:] - flex[:-2], 0.0, 0.08)

        curl = flex.mean(axis=1)
        ahead = np.minimum(np.arange(len(flex)) + 5, len(flex) - 1)
        hold = np.clip((np.minimum(curl, curl[ahead]) - 0.30) / 0.25, 0.0, 1.0)
        recent = np.vstack((state[joints], flex))
        peak = np.maximum.reduce([recent[np.maximum(np.arange(len(flex)) - lag, 0)]
                                  for lag in range(4)])
        actions[:, joints] = flex + hold[:, None] * np.clip(peak - flex, 0.0, 0.05)
    return actions


class Wrapper(ServedPolicy):
    # 명령된 손가락 목표를 통째로 늦추는 외부 지연. 기본은 전부 꺼져 있다.
    # M5 의 파지 지연은 m5_controller.GRASP_DELAY 로 컨트롤러 안에서 처리하므로
    # 여기서 또 늦추면 어느 쪽 효과인지 가릴 수 없다.
    # R2 / L1 컨트롤러는 **측정된** 손가락 값으로 국면을 판정하는데, 명령만 늦추면
    # 그 피드백 루프가 어긋난다. 검증 전에는 켜지 말 것.
    GRIP_DELAY = {
        "m5": int(os.environ.get("DEXBENCH_M5_GRIP_DELAY", "0")),
        "r2": int(os.environ.get("DEXBENCH_R2_GRIP_DELAY", "0")),
        "l1": int(os.environ.get("DEXBENCH_L1_GRIP_DELAY", "0")),
    }
    RESET_RAD = 1.5          # 이 이상 관절이 튀면 새 에피소드로 본다

    def load(self, checkpoint, options):
        cv2.setNumThreads(1)
        self.base = BaseClient(timeout_s=10.)
        self.episode = None
        self._prev_q = None
        self._calls = 0
        self._grip_log = collections.deque()

    def info(self):
        return {
            "model_family": "openwam",
            "joint_names": JOINT_NAMES,
            "frame_hw": [360, 640],
            "camera_set": CAMERAS,
            "action_horizon": self.base.horizon,
            "action_representation": {"type": "absolute"},
        }

    def predict(self, images, state, prompt):
        q = np.asarray(state, dtype=np.float64)

        # 에피소드 경계: teleop_home 리셋은 큰 불연속으로 나타난다.
        # 클라이언트가 에피소드 id 를 주지 않으므로 이 휴리스틱 외에 방법이 없다.
        if self._prev_q is None or float(np.abs(q - self._prev_q).max()) > self.RESET_RAD:
            self._calls = 0
            self._grip_log.clear()
        self._prev_q = q
        self._calls += 1

        if is_l1(prompt):
            policy, task = Conveyor, "l1"
        elif is_m5(prompt):
            policy, task = Kitting, "m5"
        elif is_r2(prompt):
            policy, task = Retrieval, "r2"
        else:
            self.episode = None
            return self._shape(self.base.predict(images, state, prompt), q)

        if not isinstance(self.episode, policy) or self.episode.reset_seen(prompt, q):
            self.episode = policy(self.base, prompt, q)
        return self._lag_grip(self._shape(self.episode.predict(images, q), q), q, task)

    def _lag_grip(self, actions, state, task):
        """손가락 목표값만 ``delay`` 호출 뒤처지게 한다. 팔 궤적은 건드리지 않는다.

        모델이 "지금 쥐어라" 라고 해도 그 명령을 delay 호출만큼 묵혔다 내보낸다.
        그 동안 손가락은 **측정된 현재 자세**를 유지하므로 펴진 채로 남는다.
        결과적으로 접근 궤적은 그대로이고 오므리는 시점만 뒤로 밀린다.
        """
        delay = self.GRIP_DELAY.get(task, 0)
        if delay <= 0:
            return actions
        joints = [i for columns in GRIP_JOINTS.values() for i in columns]
        if not joints:
            return actions
        try:
            self._grip_log.append(actions[:, joints].copy())
            while len(self._grip_log) > delay + 1:
                self._grip_log.popleft()
            out = actions.copy()
            if len(self._grip_log) > delay:
                out[:, joints] = self._grip_log[0]      # delay 호출 전의 손가락 명령
            else:
                out[:, joints] = np.asarray(state, dtype=np.float64)[joints]
            if out.shape != actions.shape or not np.isfinite(out).all():
                return actions
            return out
        except Exception:
            return actions

    def _shape(self, actions, state):
        """후처리. 실패해도 에피소드를 죽이지 않도록 원본으로 되돌린다."""
        actions = np.asarray(actions, dtype=np.float64)
        try:
            shaped = hold_grip(actions.copy(), state)
        except Exception:
            return actions
        if shaped.shape != actions.shape or not np.isfinite(shaped).all():
            return actions
        return shaped

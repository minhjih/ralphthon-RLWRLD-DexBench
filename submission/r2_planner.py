# SPDX-License-Identifier: Apache-2.0
"""One multi-view planning request per R2 episode."""
from dataclasses import dataclass
import os

from multiview import PLAN_ERRORS, image_input, request_plan


@dataclass(frozen=True)
class Landmarks:
    target: tuple[int, int]
    basket: tuple[int, int]
    clearance: float
    below_rim: float


def _landmarks(prompt, views, key):
    fields = ("target_x", "target_y", "basket_x", "basket_y", "clearance_mm", "release_mm")
    instructions = (
        "Plan a robot pick-and-place. All views are 640x360 RGB. Use pixel coordinates "
        "with origin at the top left. In FRONT_LEFT give a distinctive point on the "
        "front label just below the lid of the requested drink. Count lanes from "
        "the left, excluding reflections. Use the oblique and left wrist views to "
        "disambiguate. In BASKET_LEFT give the center of the opening of the white "
        "shopping basket. Specify -1,-1 for an occluded point. OpenWAM performs the "
        "grasp. For the subsequent carry and release, choose clearance_mm (120-210 "
        "mm of vertical approach above the release point) and release_mm (40-80 "
        "mm below the basket rim for the upper grip point). Output integer values."
    )
    content = [{"type": "input_text", "text": prompt}]
    for label, rgb in views.items():
        content.append({"type": "input_text", "text": label})
        content.append(image_input(rgb))
    specs = {name: {"type": "integer"} for name in fields}
    data = request_plan(key, "r2", instructions, content, specs)
    for point in ("target", "basket"):
        x, y = data[f"{point}_x"], data[f"{point}_y"]
        if (x, y) != (-1, -1) and not (0 <= x < 640 and 0 <= y < 360):
            raise ValueError("Landmark outside image")
    return Landmarks(
        (data["target_x"], data["target_y"]),
        (data["basket_x"], data["basket_y"]),
        min(210, max(120, data["clearance_mm"])) / 1000,
        min(80, max(40, data["release_mm"])) / 1000,
    )


def plan_scan(prompt, views, manual):
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return manual, "manual"
    try:
        return _landmarks(prompt, views, key), "openai"
    except PLAN_ERRORS as exc:
        return manual, f"manual after {type(exc).__name__}"

# SPDX-License-Identifier: Apache-2.0
"""Shared Responses API transport. Request one typed plan from a batch of RGB views."""
import base64
from http.client import HTTPException
import json
import os
import urllib.request

import cv2

ENDPOINT = "https://api.openai.com/v1/responses"
PLAN_ERRORS = (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError,
               OverflowError, IndexError, cv2.error)


def image_input(rgb):
    ok, image = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                             [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Cannot encode RGB frame")
    url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
    return {"type": "input_image", "image_url": url, "detail": "high"}


def request_plan(key, task, instructions, content, fields):
    """Use only the fixed endpoint. Never log the request or raw server exceptions."""
    schema = {"type": "object", "properties": fields, "required": list(fields),
              "additionalProperties": False}
    default = "gpt-6.2-sol" if task == "m5" else "gpt-4.1-mini"
    payload = {
        "model": os.getenv(f"{task.upper()}_OPENAI_MODEL", default),
        "store": False,
        "instructions": instructions,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": 400,
        "text": {"format": {"type": "json_schema", "name": f"{task}_plan",
                            "strict": True, "schema": schema}},
    }
    if payload["model"].endswith("-sol"):
        payload["reasoning"] = {"effort": "low"}
        if task == "m5":
            payload["max_output_tokens"] = 1400
    req = urllib.request.Request(ENDPOINT, data=json.dumps(payload).encode(),
                                 headers={"Authorization": "Bearer " + key,
                                          "Content-Type": "application/json"})
    # M5 planning is off the control path. Do not stall a WAM action.
    with urllib.request.urlopen(req, timeout=22. if task == "m5" else 6.) as response:
        data = json.load(response)
    if data.get("status", "completed") != "completed":
        raise ValueError("Incomplete response")
    for item in data["output"]:
        if item.get("type", "message") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                result = json.loads(part["text"])
                if not isinstance(result, dict) or result.keys() != fields.keys():
                    raise ValueError("Unexpected response fields")
                for name, spec in fields.items():
                    kinds = (int,) if spec["type"] == "integer" else (float, int)
                    if type(result[name]) not in kinds:
                        raise ValueError("Expected numeric coordinates")
                return result
    raise ValueError("Missing plan")

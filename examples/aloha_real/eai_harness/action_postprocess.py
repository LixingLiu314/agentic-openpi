"""Versioned parity with the active 8003 EAI-only right-gripper adapter."""

import numpy as np

VERSION = "eai_right_open_20261127_v1"


def postprocess(actions, prompt, action_config):
    raw = np.asarray(actions)
    result = np.array(raw, copy=True)
    enabled = ('Construct the letters "EAI" using sticks' in prompt
               and action_config == "pi05_aloha_eai_all_cot_dropout")
    if enabled:
        values = raw[:, 13].astype(np.float64)
        slope = (0.070 - 0.024) / (0.050 - 0.024)
        result[:, 13] = np.where(values <= 0.024, values,
                                np.where(values < 0.050, 0.024 + slope * (values - 0.024),
                                         np.maximum(values, 0.070))).astype(raw.dtype)
    return result, {"version": VERSION, "applied": enabled, "scope": "EAI_only_right_gripper_dim13"}

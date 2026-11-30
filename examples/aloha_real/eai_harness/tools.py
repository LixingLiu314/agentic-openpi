"""Native EAI conditioning and independent inspection of candidate hints."""

import re
import numpy as np

from .action_postprocess import postprocess

MODES = ("subtask", "traj", "subgoal")
LABELS = {"construct letter 'E'", "construct letter 'A'", "construct letter 'I'"}
PAIR = re.compile(r"<loc(\d{4})><loc(\d{4})>")
ARMS = re.compile(r"Left: Go along (.+?)\. Right: Go along (.+?)\.")


def rgb(image):
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3:
        raise ValueError("Expected uint8 RGB")
    if image.shape[-1] != 3 and image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] != 3 or min(image.shape[:2]) < 2:
        raise ValueError("Expected RGB camera image")
    return image


def validate_hint(kind, value):
    if kind == "subtask":
        if value not in LABELS:
            raise ValueError("Unknown EAI semantic hint")
    elif kind == "traj":
        arms = ARMS.fullmatch(value) if isinstance(value, str) else None
        if not arms:
            raise ValueError("Expected Left: ... Right: ... in cam_high coordinates")
        for side in arms.groups():
            points = 0
            for token in side.split(", "):
                if token in ("open gripper", "close gripper"):
                    continue
                pair = PAIR.fullmatch(token)
                if pair is None or max(map(int, pair.groups())) > 1023:
                    raise ValueError("Invalid native loc pair or gripper event")
                points += 1
            if not points:
                raise ValueError("Each arm needs at least one location")
    elif kind == "subgoal":
        rgb(value)
    else:
        raise ValueError(f"Unknown modality {kind}")


def condition_payload(obs, hints):
    if not hints:
        raise ValueError("The EAI training recipe requires a nonempty subset")
    payload = {k: obs[k] for k in ("prompt", "images", "state")}
    for key, value in hints.items():
        validate_hint(key, value)
        if key == "subgoal":
            payload["subgoal_images"] = {"cam_high": rgb(value)}
        else:
            payload["subtask" if key == "subtask" else "traj_cot"] = value
    return payload


class NativeTools:
    """Use the loaded providers/action head of AgileX AutomaticEAIPolicy separately."""

    def __init__(self, native):
        self.native = native

    def generate(self, kind, obs):
        if kind == "subgoal":
            from websockets.exceptions import ConnectionClosed

            client = self.native.foreact
            try:
                image = client.predict_subgoal(rgb(obs["foreact_image"]), obs["prompt"])
            except (ConnectionClosed, OSError) as exc:
                client.close()
                raise RuntimeError("ForeAct disconnected; a new generate call will reconnect") from exc
            if image is None:
                raise RuntimeError("ForeAct returned no image")
            return rgb(image)
        from openpi.policies.thinking_pipeline import tensor_observation

        model, transform = self.native.providers[kind]
        observation, _ = tensor_observation(
            transform, {k: obs[k] for k in ("images", "state", "prompt")}, self.native.device
        )
        result = model.generate(observation, obs["prompt"])
        if result["status"] != "ok":
            raise ValueError(f"{kind} generator returned {result['status']}")
        return result["text"]

    def predict(self, obs, hints):
        result = dict(self.native.action.infer(condition_payload(obs, hints)))
        actions = np.asarray(result["actions"])
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise ValueError("Invalid native EAI action chunk")
        identity = getattr(self.native.action, "eai_identity", {})
        result["raw_actions"] = actions.copy()
        result["actions"], result["action_postprocess"] = postprocess(actions, obs["prompt"], identity.get("config", ""))
        return result

import threading
from typing import Any
from typing import Dict

import numpy as np
import tree
from typing_extensions import override

from openpi_client import base_policy as _base_policy


class StalePolicyResultError(RuntimeError):
    """Raised when an inference result arrives after its chunk was cancelled."""


class ActionChunkBroker(_base_policy.BasePolicy):
    """Wraps a policy to return action chunks one-at-a-time.

    Assumes that the first dimension of each configured action field is the
    chunk size. Other arrays (for example a Flow-SDE denoising trace) are
    returned intact as chunk metadata and are never sliced as actions.

    A new inference call to the inner policy is only made when the current
    list of chunks is exhausted.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        action_horizon: int,
        *,
        action_fields: tuple[str, ...] = ("actions",),
    ):
        if action_horizon <= 0:
            raise ValueError(f"action_horizon must be positive, got {action_horizon}")
        if not action_fields:
            raise ValueError("at least one action field is required")
        self._policy = policy
        self._action_horizon = action_horizon
        self._action_fields = action_fields
        self._cur_step: int = 0
        self._generation: int = 0
        self._chunk_id: int = -1
        self._lock = threading.Lock()
        self._last_results: Dict[str, Any] | None = None

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def _validate_chunk(self, results: Dict[str, Any]) -> None:
        for field in self._action_fields:
            if field not in results:
                raise KeyError(f"policy result is missing configured action field {field!r}")
            value = results[field]
            if not isinstance(value, np.ndarray):
                raise TypeError(f"policy result {field!r} must be a numpy array, got {type(value).__name__}")
            if value.ndim == 0 or value.shape[0] < self._action_horizon:
                raise ValueError(
                    f"policy result {field!r} has {value.shape[0] if value.ndim else 0} steps, "
                    f"expected at least {self._action_horizon}"
                )

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        with self._lock:
            needs_inference = self._last_results is None
            inference_generation = self._generation

        if needs_inference:
            fresh_results = self._policy.infer(obs)
            self._validate_chunk(fresh_results)
            with self._lock:
                if inference_generation != self._generation:
                    raise StalePolicyResultError(
                        "policy result was produced for a cancelled action generation; it must not be executed"
                    )
                self._last_results = fresh_results
                self._cur_step = 0
                self._chunk_id += 1

        with self._lock:
            if self._last_results is None:
                raise StalePolicyResultError("action chunk was cancelled before command selection")
            chunk_index = self._cur_step
            results = dict(self._last_results)
            for field in self._action_fields:
                results[field] = tree.map_structure(
                    lambda value: value[chunk_index, ...] if isinstance(value, np.ndarray) else value,
                    self._last_results[field],
                )
            results["action_chunk_broker"] = {
                "chunk_id": self._chunk_id,
                "chunk_index": chunk_index,
                "generation": self._generation,
            }
            self._cur_step += 1
            if self._cur_step >= self._action_horizon:
                self._last_results = None
            return results

    @override
    def reset(self) -> None:
        """Cancel cached and in-flight results, then reset the inner policy."""

        self.cancel_pending()
        self._policy.reset()

    def cancel_pending(self) -> int:
        """Invalidate cached/in-flight chunks without touching the inner policy.

        This non-blocking operation is safe for a control-switch request thread.
        The control worker can reset the underlying policy connection after any
        in-flight call returns. The new generation is returned for event logs.
        """

        with self._lock:
            self._generation += 1
            self._last_results = None
            self._cur_step = 0
            return self._generation

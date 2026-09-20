import threading

import numpy as np
import pytest

from openpi_client import action_chunk_broker as _broker


class _Policy:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reset_count = 0

    def infer(self, obs: dict) -> dict:
        self.calls.append(obs)
        offset = 10 * len(self.calls)
        return {
            "actions": np.arange(offset, offset + 6).reshape(3, 2),
            "trace": np.arange(12).reshape(3, 4),
            "policy_version": "v1",
        }

    def reset(self) -> None:
        self.reset_count += 1


def test_slices_only_action_fields_and_preserves_trace() -> None:
    policy = _Policy()
    broker = _broker.ActionChunkBroker(policy, action_horizon=2)

    first = broker.infer({"observation": 1})
    second = broker.infer({"observation": 2})
    third = broker.infer({"observation": 3})

    np.testing.assert_array_equal(first["actions"], np.array([10, 11]))
    np.testing.assert_array_equal(second["actions"], np.array([12, 13]))
    np.testing.assert_array_equal(first["trace"], np.arange(12).reshape(3, 4))
    assert first["action_chunk_broker"] == {"chunk_id": 0, "chunk_index": 0, "generation": 0}
    assert second["action_chunk_broker"]["chunk_index"] == 1
    assert third["action_chunk_broker"]["chunk_id"] == 1
    assert policy.calls == [{"observation": 1}, {"observation": 3}]


def test_preserves_nested_tailrl_wire_metadata_for_every_action_in_chunk() -> None:
    tailrl_metadata = {
        "decision_id": "round-0/decision-0",
        "policy_version": "sft50",
        "flow_sde_trace": {
            "predicted_action_chunk": [[float(row), float(column)] for row, column in zip(range(50), range(50))],
            "backend_record": {"chain_states": [[[1.0, 2.0]]]},
        },
    }

    class _TailRLPolicy(_Policy):
        def infer(self, obs: dict) -> dict:
            del obs
            return {
                "actions": np.arange(42).reshape(3, 14),
                "tailrl": tailrl_metadata,
            }

    broker = _broker.ActionChunkBroker(_TailRLPolicy(), action_horizon=2)
    first = broker.infer({})
    second = broker.infer({})

    assert first["tailrl"] == tailrl_metadata
    assert second["tailrl"] == tailrl_metadata
    assert len(first["tailrl"]["flow_sde_trace"]["predicted_action_chunk"]) == 50
    np.testing.assert_array_equal(first["actions"], np.arange(14))
    np.testing.assert_array_equal(second["actions"], np.arange(14, 28))


def test_reset_cancels_cached_chunk_and_forces_new_observation() -> None:
    policy = _Policy()
    broker = _broker.ActionChunkBroker(policy, action_horizon=3)
    broker.infer({"observation": "before"})

    broker.reset()
    result = broker.infer({"observation": "after"})

    assert policy.reset_count == 1
    assert policy.calls[-1] == {"observation": "after"}
    assert result["action_chunk_broker"]["generation"] == 1
    np.testing.assert_array_equal(result["actions"], np.array([20, 21]))


def test_result_returning_after_cancel_is_rejected_as_stale() -> None:
    entered = threading.Event()
    release = threading.Event()

    class _BlockingPolicy(_Policy):
        def infer(self, obs: dict) -> dict:
            entered.set()
            assert release.wait(timeout=2)
            return super().infer(obs)

    policy = _BlockingPolicy()
    broker = _broker.ActionChunkBroker(policy, action_horizon=2)
    errors: list[BaseException] = []

    def run_inference() -> None:
        try:
            broker.infer({"observation": "stale"})
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    worker = threading.Thread(target=run_inference)
    worker.start()
    assert entered.wait(timeout=2)
    generation = broker.cancel_pending()
    release.set()
    worker.join(timeout=2)

    assert generation == 1
    assert policy.reset_count == 0
    assert len(errors) == 1
    assert isinstance(errors[0], _broker.StalePolicyResultError)
    fresh = broker.infer({"observation": "fresh"})
    assert fresh["action_chunk_broker"]["generation"] == 1
    assert policy.calls[-1] == {"observation": "fresh"}


def test_rejects_short_action_chunk() -> None:
    class _ShortPolicy(_Policy):
        def infer(self, obs: dict) -> dict:
            return {"actions": np.zeros((1, 2))}

    broker = _broker.ActionChunkBroker(_ShortPolicy(), action_horizon=2)
    with pytest.raises(ValueError, match="expected at least 2"):
        broker.infer({})

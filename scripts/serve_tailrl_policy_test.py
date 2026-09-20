import pathlib
from types import SimpleNamespace

import pytest

from openpi.policies import policy as _policy

from . import serve_tailrl_policy


def test_missing_sft_checkpoint_never_falls_back_to_base(tmp_path: pathlib.Path) -> None:
    missing = tmp_path / "not-trained-yet"

    with pytest.raises(FileNotFoundError, match="will not fall back"):
        serve_tailrl_policy.require_sft_checkpoint(missing)


def test_create_policy_passes_exact_sft_checkpoint_and_tailrl_config(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "2500"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"test-placeholder")
    train_config = SimpleNamespace(model=SimpleNamespace(pi05=True))
    sentinel_policy = object()
    captured: dict = {}

    monkeypatch.setattr(serve_tailrl_policy._config, "get_config", lambda name: train_config)  # noqa: SLF001

    def fake_create(config, checkpoint_dir, **kwargs):
        captured.update(config=config, checkpoint_dir=checkpoint_dir, kwargs=kwargs)
        return sentinel_policy

    monkeypatch.setattr(
        serve_tailrl_policy._policy_config,  # noqa: SLF001
        "create_trained_policy",
        fake_create,
    )
    args = serve_tailrl_policy.Args(
        checkpoint_dir=str(checkpoint),
        policy_version="round-0-sft50",
        num_steps=4,
        noise_level=0.3,
        executed_action_horizon=17,
    )

    result = serve_tailrl_policy.create_policy(args)

    assert result is sentinel_policy
    assert captured["config"] is train_config
    assert captured["checkpoint_dir"] == checkpoint.resolve()
    inference = captured["kwargs"]["tailrl_inference_config"]
    assert isinstance(inference, _policy.TailRLInferenceConfig)
    assert inference.policy_version == "round-0-sft50"
    assert inference.executed_action_horizon == 17
    assert inference.flow_sde_config.num_steps == 4
    assert inference.flow_sde_config.noise_level == 0.3
    assert inference.flow_sde_config.ignore_last_step is True
    assert captured["kwargs"]["pytorch_device"] is None

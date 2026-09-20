from types import SimpleNamespace

import pytest
import torch
from torch import nn

from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.pi0_pytorch import prepare_flow_matching_inputs


def test_explicit_action_mask_zeros_padding_without_treating_real_zeros_as_padding() -> None:
    actions = torch.tensor(
        [
            [[0.0, 2.0, 9.0], [3.0, 4.0, 8.0], [7.0, 7.0, 7.0]],
            [[0.0, 5.0, 6.0], [8.0, 8.0, 8.0], [8.0, 8.0, 8.0]],
        ]
    )
    noise = torch.arange(actions.numel(), dtype=torch.float32).reshape_as(actions)
    mask = torch.tensor(
        [
            [[True, True, False], [True, True, False], [False, False, False]],
            [[True, True, True], [False, False, False], [False, False, False]],
        ]
    )

    masked_actions, masked_noise, token_mask = prepare_flow_matching_inputs(actions, noise, mask)

    assert masked_actions[0, 0, 0] == 0  # A genuine zero remains supervised.
    assert masked_actions[0, 0, 2] == 0
    assert masked_noise[0, 0, 2] == 0
    assert torch.equal(token_mask, torch.tensor([[True, True, False], [True, False, False]]))


def test_no_mask_preserves_existing_sft_inputs_by_identity() -> None:
    actions = torch.randn(2, 3, 4)
    noise = torch.randn_like(actions)
    returned_actions, returned_noise, token_mask = prepare_flow_matching_inputs(actions, noise, None)
    assert returned_actions is actions
    assert returned_noise is noise
    assert token_mask is None


def test_invalid_action_masks_fail_explicitly() -> None:
    actions = torch.ones(2, 3, 4)
    noise = torch.ones_like(actions)
    with pytest.raises(ValueError, match="same.*shape"):
        prepare_flow_matching_inputs(actions, noise, torch.ones(2, 3, 2, dtype=torch.bool))
    empty = torch.ones_like(actions, dtype=torch.bool)
    empty[1] = False
    with pytest.raises(ValueError, match="at least one"):
        prepare_flow_matching_inputs(actions, noise, empty)
    with pytest.raises(ValueError, match="noise shape"):
        prepare_flow_matching_inputs(actions, noise[:, :2], None)


def _minimal_pi05() -> PI0Pytorch:
    # Avoid constructing the multi-billion-parameter transformer: embed_suffix
    # only needs these small action/time modules for its mask contract.
    model = PI0Pytorch.__new__(PI0Pytorch)
    nn.Module.__init__(model)
    model.pi05 = True
    model.config = SimpleNamespace(action_horizon=3)
    model.action_in_proj = nn.Linear(4, 8)
    model.time_mlp_in = nn.Linear(8, 8)
    model.time_mlp_out = nn.Linear(8, 8)
    model.gradient_checkpointing_enabled = False
    return model


def test_embed_suffix_excludes_padded_time_tokens_from_attention() -> None:
    model = _minimal_pi05()
    state = torch.zeros(2, 4)
    noisy_actions = torch.randn(2, 3, 4)
    time = torch.tensor([0.5, 0.75])
    token_mask = torch.tensor([[True, True, False], [True, False, False]])

    _, padding_mask, _, _ = model.embed_suffix(
        state,
        noisy_actions,
        time,
        action_token_mask=token_mask,
    )

    assert torch.equal(padding_mask, token_mask)


def test_embed_suffix_rejects_wrong_token_mask() -> None:
    model = _minimal_pi05()
    with pytest.raises(ValueError, match="action_token_mask"):
        model.embed_suffix(
            torch.zeros(1, 4),
            torch.zeros(1, 3, 4),
            torch.tensor([0.5]),
            action_token_mask=torch.ones(1, 2, dtype=torch.bool),
        )

from openpi.training import config as _config


def test_building_block_config_is_checkout_relative_and_resets_to_dataset_zero_pose() -> None:
    config = _config.get_config("pi05_aloha_building_block_baseline")

    assert config.data.base_config.local_root == "./Datasets/building_block-2_lerobot"
    assert config.policy_metadata["reset_pose"] == [0.0] * 6

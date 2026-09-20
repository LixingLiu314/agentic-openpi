"""Fixed-size identity ledger for one synchronous TailRL rollout round."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from typing import Any

TAILRL_GROUP_SIZE = 8
TAILRL_GROUPS_PER_ROUND = 4


def _identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _json_metadata(value: Any, path: str = "metadata") -> Any:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} cannot contain NaN or Inf")
        return value
    if isinstance(value, list | tuple):
        return [_json_metadata(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            result[key] = _json_metadata(item, f"{path}.{key}")
        return result
    raise TypeError(f"{path} is not strict JSON: {type(value).__name__}")


@dataclass(frozen=True)
class AttemptIdentity:
    round_id: str
    policy_version: str
    group_id: str
    episode_id: str
    initial_config_id: str
    member_index: int
    initial_config_metadata: dict[str, Any]

    def log_context(self) -> dict[str, Any]:
        return {
            "round_id": self.round_id,
            "policy_version": self.policy_version,
            "group_id": self.group_id,
            "episode_id": self.episode_id,
            "initial_config_id": self.initial_config_id,
            "member_index": self.member_index,
        }


@dataclass(frozen=True)
class GroupProgress:
    group_id: str
    initial_config_id: str
    reserved_members: int
    group_size: int


class RoundCollectionLedger:
    """Reserve exactly four groups of up to eight attempts for one policy."""

    def __init__(
        self,
        *,
        round_id: str,
        policy_version: str,
        group_size: int = TAILRL_GROUP_SIZE,
        groups_per_round: int = TAILRL_GROUPS_PER_ROUND,
    ) -> None:
        self.round_id = _identifier(round_id, "round_id")
        self.policy_version = _identifier(policy_version, "policy_version")
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
            raise ValueError("group_size must be an integer of at least 2")
        if isinstance(groups_per_round, bool) or not isinstance(groups_per_round, int) or groups_per_round <= 0:
            raise ValueError("groups_per_round must be a positive integer")
        self.group_size = group_size
        self.groups_per_round = groups_per_round
        self._group_order: list[str] = []
        self._group_config: dict[str, tuple[str, str, dict[str, Any]]] = {}
        self._members: dict[str, list[AttemptIdentity]] = {}
        self._reservation_count = 0

    @property
    def groups_used(self) -> int:
        return len(self._group_order)

    @property
    def total_reserved(self) -> int:
        return self._reservation_count

    @property
    def identities(self) -> tuple[AttemptIdentity, ...]:
        return tuple(identity for group_id in self._group_order for identity in self._members[group_id])

    def group_progress(self, group_id: str) -> GroupProgress | None:
        group_id = _identifier(group_id, "group_id")
        config = self._group_config.get(group_id)
        if config is None:
            return None
        return GroupProgress(
            group_id=group_id,
            initial_config_id=config[0],
            reserved_members=len(self._members[group_id]),
            group_size=self.group_size,
        )

    def reserve(
        self,
        *,
        group_id: str,
        initial_config_id: str,
        initial_config_metadata: Mapping[str, Any] | None = None,
    ) -> AttemptIdentity:
        group_id = _identifier(group_id, "group_id")
        initial_config_id = _identifier(initial_config_id, "initial_config_id")
        metadata = _json_metadata(dict(initial_config_metadata or {}), "initial_config_metadata")
        canonical = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)

        if group_id not in self._group_config:
            if len(self._group_order) >= self.groups_per_round:
                raise RuntimeError(f"round {self.round_id!r} already has {self.groups_per_round} groups")
            reused_by = next(
                (
                    existing_group_id
                    for existing_group_id, config in self._group_config.items()
                    if config[0] == initial_config_id
                ),
                None,
            )
            if reused_by is not None:
                raise ValueError(
                    f"initial_config_id {initial_config_id!r} is already assigned to group "
                    f"{reused_by!r}; every group in a round requires a distinct initial configuration"
                )
            self._group_order.append(group_id)
            self._group_config[group_id] = (initial_config_id, canonical, metadata)
            self._members[group_id] = []
        else:
            expected_id, expected_canonical, _ = self._group_config[group_id]
            if initial_config_id != expected_id or canonical != expected_canonical:
                raise ValueError(f"group {group_id!r} must reuse initial_config_id and metadata from its first member")

        members = self._members[group_id]
        if len(members) >= self.group_size:
            raise RuntimeError(f"group {group_id!r} already has {self.group_size} reserved members")
        member_index = len(members)
        episode_id = f"{self.round_id}/episode-{self._reservation_count:04d}"
        identity = AttemptIdentity(
            round_id=self.round_id,
            policy_version=self.policy_version,
            group_id=group_id,
            episode_id=episode_id,
            initial_config_id=initial_config_id,
            member_index=member_index,
            initial_config_metadata=metadata,
        )
        members.append(identity)
        self._reservation_count += 1
        return identity


__all__ = [
    "TAILRL_GROUPS_PER_ROUND",
    "TAILRL_GROUP_SIZE",
    "AttemptIdentity",
    "GroupProgress",
    "RoundCollectionLedger",
]

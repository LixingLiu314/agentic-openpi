#!/usr/bin/env python3
"""Resolve the four TailRL Piper CAN interfaces without changing host state.

The kernel CAN names are not stable across USB reconnects.  The USB adapter
serial numbers are stable, so this helper walks ``/sys/class/net`` and asks
``udevadm`` for each interface's ``ID_SERIAL_SHORT`` property.  It never calls
``ip``, ``sudo``, or any command that can configure an interface.

This module intentionally remains compatible with the robot's Python 3.8.
"""

from __future__ import annotations

# The robot-side ROS Noetic environment uses Python 3.8.
# ruff: noqa: UP006, UP007, UP035
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable, Dict, Mapping, Optional, Sequence

SERIAL_BY_ROLE = {
    "master_left": "0038002A5631511920313857",
    "master_right": "0022002F5443571620393433",
    "puppet_left": "001A00245631511920313857",
    "puppet_right": "002200325443571620393433",
}
_INTERFACE_NAME = re.compile(r"^[A-Za-z0-9_.:-]{1,15}$")


class MappingError(RuntimeError):
    """The immutable serial-to-interface contract could not be satisfied."""


def _serial_from_properties(properties: str) -> Optional[str]:
    for line in properties.splitlines():
        key, separator, value = line.partition("=")
        if separator and key == "ID_SERIAL_SHORT":
            serial = value.strip()
            return serial or None
    return None


def discover_mapping(
    sys_class_net: Path = Path("/sys/class/net"),
    udevadm: str = "udevadm",
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Dict[str, str]:
    """Return ``role -> current kernel interface`` using read-only queries."""

    if not sys_class_net.is_dir():
        raise MappingError(f"network sysfs directory does not exist: {sys_class_net}")

    role_by_serial = {serial: role for role, serial in SERIAL_BY_ROLE.items()}
    interface_by_role: Dict[str, str] = {}
    try:
        entries = sorted(sys_class_net.iterdir(), key=lambda entry: entry.name)
    except OSError as exc:
        raise MappingError(f"cannot list network sysfs directory {sys_class_net}: {exc}") from exc

    for entry in entries:
        interface = entry.name
        try:
            result = run(
                [udevadm, "info", "--query=property", f"--path={entry}"],
                check=False,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise MappingError(f"udevadm failed while inspecting {entry}: {exc}") from exc
        if result.returncode != 0:
            # Virtual interfaces commonly have no useful udev record.
            continue
        serial = _serial_from_properties(result.stdout)
        role = role_by_serial.get(serial or "")
        if role is None:
            continue
        if not _INTERFACE_NAME.fullmatch(interface):
            raise MappingError(f"unsafe Piper CAN interface name from sysfs: {interface!r}")
        previous = interface_by_role.get(role)
        if previous is not None:
            raise MappingError(
                f"duplicate USB serial {SERIAL_BY_ROLE[role]} for {role}: interfaces {previous} and {interface}"
            )
        interface_by_role[role] = interface

    missing = [role for role in SERIAL_BY_ROLE if role not in interface_by_role]
    if missing:
        details = ", ".join(f"{role}={SERIAL_BY_ROLE[role]}" for role in missing)
        raise MappingError(f"missing required Piper CAN adapter(s): {details}")
    return interface_by_role


def _table(mapping: Mapping[str, str]) -> str:
    lines = ["TailRL Piper CAN mapping (read-only):"]
    for role, serial in SERIAL_BY_ROLE.items():
        lines.append(f"  {role:<12} serial={serial} interface={mapping[role]}")
    lines.append("Read-only check complete; no CAN interface was changed.")
    return "\n".join(lines)


def _tsv(mapping: Mapping[str, str]) -> str:
    return "\n".join(f"{role}\t{mapping[role]}\t{serial}" for role, serial in SERIAL_BY_ROLE.items())


def _json(mapping: Mapping[str, str]) -> str:
    payload = {role: {"interface": mapping[role], "serial": serial} for role, serial in SERIAL_BY_ROLE.items()}
    return json.dumps(payload, indent=2, sort_keys=True)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Resolve TailRL Piper CAN names from immutable USB serials. "
            "This is always read-only and never configures CAN."
        )
    )
    parser.add_argument(
        "--format",
        choices=("table", "tsv", "json"),
        default="table",
        help="Output format; TSV is intended for the repository launcher.",
    )
    parser.add_argument(
        "--sys-class-net",
        type=Path,
        default=Path("/sys/class/net"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--udevadm", default="udevadm", help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argument_parser().parse_args(argv)
    try:
        mapping = discover_mapping(args.sys_class_net, args.udevadm)
    except MappingError as exc:
        print(f"CAN mapping check failed: {exc}", file=sys.stderr)
        return 3

    if args.format == "tsv":
        output = _tsv(mapping)
    elif args.format == "json":
        output = _json(mapping)
    else:
        output = _table(mapping)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

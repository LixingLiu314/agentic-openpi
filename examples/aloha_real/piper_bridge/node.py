"""Portable entry point for the standalone TailRL Piper bridge.

Run this module in the ROS Noetic / Piper SDK Python environment, separately
from the openpi evaluation process.  Parsing and validating the configuration
is intentionally safe: no ROS object, CAN connection, or publisher is created
unless ``--execute`` is present.

The puppet command topics are exclusively for this repository's supervised
``puppet_driver.py`` MoveJ position/velocity driver (0x00).  Never run the
legacy slave or MIT-mode ``start_ms_piper.launch`` (0xAD) alongside this bridge.
"""

from __future__ import annotations

# This process must run in the robot's Python 3.8 environment.
# ruff: noqa: UP006, UP007, UP035, UP038
import argparse
import contextlib
from dataclasses import dataclass
import fcntl
import json
import math
import os
import signal
import stat
import sys
from types import FrameType
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from .core import BridgeConfig
from .core import BridgeCore
from .hardware import HardwareBackend
from .hardware import HardwareBackendProtocol
from .hardware import HardwareConfig
from .service import BridgeService
from .service import ClientTransport
from .service import JsonLineSocketTransport
from .service import ServiceConfig
from .service import SocketConfig

ORDINARY_SLAVE_TOPOLOGY = (
    "Each /master/joint_* command topic must have exactly one repository-owned "
    "tailrl_puppet_* supervised MoveJ position/velocity (0x00) subscriber. "
    "Do not run a legacy slave or start_ms_piper.launch / MIT mode (0xAD)."
)

_MASTER_SERIAL_BY_SIDE = {
    "left": "0038002A5631511920313857",
    "right": "0022002F5443571620393433",
}


@dataclass(frozen=True)
class NodeConfig:
    """Fully validated, hardware-independent node configuration."""

    execute: bool
    bridge: BridgeConfig
    hardware: HardwareConfig
    socket: SocketConfig
    service: ServiceConfig
    master_init_timeout_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.execute, bool):
            raise ValueError("execute must be bool")
        if self.bridge.allow_policy_return:
            raise ValueError("HUMAN-to-POLICY return is not validated and must remain disabled")
        if self.bridge.active_sides != self.hardware.active_sides:
            raise ValueError("bridge and hardware active_sides must match")
        bridge_topics = (
            self.bridge.policy_target_left,
            self.bridge.policy_target_right,
            self.bridge.reset_target_left,
            self.bridge.reset_target_right,
            self.bridge.reset_applied,
            self.bridge.puppet_command_left,
            self.bridge.puppet_command_right,
        )
        hardware_topics = (
            self.hardware.policy_target_left,
            self.hardware.policy_target_right,
            self.hardware.reset_target_left,
            self.hardware.reset_target_right,
            self.hardware.reset_applied,
            self.hardware.puppet_command_left,
            self.hardware.puppet_command_right,
        )
        if bridge_topics != hardware_topics:
            raise ValueError("bridge and hardware topic contracts must match")
        expected_puppet_nodes = {
            "left": "tailrl_puppet_left",
            "right": "tailrl_puppet_right",
        }
        for side, expected in expected_puppet_nodes.items():
            actual = getattr(self.hardware, f"puppet_slave_node_prefix_{side}")
            if actual != expected:
                raise ValueError(
                    f"{side} puppet node prefix must be {expected!r}; legacy or renamed drivers are not allowed"
                )
        timeout = self.master_init_timeout_seconds
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("master_init_timeout_seconds must be finite and positive")

    def summary(self) -> Dict[str, Any]:
        """Return a JSON-safe summary without touching ROS or CAN."""

        return {
            "execute": self.execute,
            "active_sides": list(self.bridge.active_sides),
            "master_can_names": {side: self.hardware.master_can_names[side] for side in self.hardware.active_sides},
            "host": self.socket.host,
            "port": self.socket.port,
            "servo_rate_hz": self.bridge.servo_rate_hz,
            "speed_percent": self.hardware.speed_percent,
            "allow_policy_return": self.bridge.allow_policy_return,
            "topics": {
                "policy_target_left": self.bridge.policy_target_left,
                "policy_target_right": self.bridge.policy_target_right,
                "reset_target_left": self.bridge.reset_target_left,
                "reset_target_right": self.bridge.reset_target_right,
                "reset_applied": self.bridge.reset_applied,
                "puppet_feedback_left": self.hardware.puppet_feedback_left,
                "puppet_feedback_right": self.hardware.puppet_feedback_right,
                "puppet_command_left": self.bridge.puppet_command_left,
                "puppet_command_right": self.bridge.puppet_command_right,
            },
        }


class _StopSignalError(RuntimeError):
    def __init__(self, signum: int) -> None:
        super().__init__(f"received signal {signum} before service startup")
        self.signum = int(signum)


class _SignalRelay:
    """Translate SIGINT/SIGTERM into a service stop and safe cleanup."""

    def __init__(self, signal_module: Any = signal) -> None:
        self._signal = signal_module
        self._service: Optional[Any] = None
        self._previous: Dict[int, Any] = {}
        self.received_signal: Optional[int] = None

    def install(self) -> None:
        for signum in (self._signal.SIGINT, self._signal.SIGTERM):
            self._previous[signum] = self._signal.signal(signum, self._handle)

    def attach(self, service: Any) -> None:
        self._service = service

    def restore(self) -> None:
        for signum, previous in self._previous.items():
            self._signal.signal(signum, previous)
        self._previous.clear()

    def _handle(self, signum: int, _frame: Optional[FrameType]) -> None:
        self.received_signal = int(signum)
        if self._service is None:
            # Raising from a Python signal handler interrupts blocking accept()
            # so the outer finally block can fail closed and disconnect CAN.
            raise _StopSignalError(signum)
        self._service.request_stop()


class _MasterRoleLocks:
    """Own the bridge topology and active master roles before opening CAN.

    Every bridge publishes both puppet command topics, even when only one
    master side is active.  A single topology lock therefore has to precede
    the per-master locks; otherwise a right-only and a left-only process could
    each own a different master while racing as dual publishers to both
    puppets.
    """

    def __init__(self, active_sides: Sequence[str]) -> None:
        # This path is part of the immutable physical-role identity.  Do not
        # accept an environment-selected directory: two processes could pick
        # different roots (and ports) and both open the same master CAN.
        lock_root = "/tmp"
        if not os.path.isdir(lock_root):
            raise RuntimeError(f"Piper bridge lock directory does not exist: {lock_root}")
        self._handles: list[Any] = []
        try:
            self._acquire(
                os.path.join(lock_root, "openpi_tailrl_piper_bridge_topology.lock"),
                owner="bridge puppet-command topology",
                contents=f"pid={os.getpid()} topology=puppet_command_left_right\n",
            )
            for side in active_sides:
                serial = _MASTER_SERIAL_BY_SIDE[side]
                path = os.path.join(lock_root, f"openpi_tailrl_piper_master_{serial}.lock")
                self._acquire(
                    path,
                    owner=f"master {side} ({serial})",
                    contents=f"pid={os.getpid()} side={side} serial={serial}\n",
                )
        except Exception:
            self.close()
            raise

    def _acquire(self, path: str, *, owner: str, contents: str) -> None:
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(path, flags, 0o600)
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o022:
            os.close(descriptor)
            raise RuntimeError(f"unsafe immutable Piper bridge lock file: {path}")
        handle = os.fdopen(descriptor, "r+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError) as exc:
            handle.close()
            raise RuntimeError(f"{owner} is already owned by another TailRL bridge") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(contents)
        handle.flush()
        self._handles.append(handle)

    def close(self) -> None:
        while self._handles:
            handle = self._handles.pop()
            with contextlib.suppress(Exception):
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            with contextlib.suppress(Exception):
                handle.close()


def _verify_master_can_mapping(config: HardwareConfig) -> None:
    """Re-resolve immutable USB identities before any lock, socket, or CAN open."""

    # Import lazily so validation-only mode remains usable without touching
    # sysfs/udev and the robot process keeps its Python 3.8 compatibility.
    from scripts.resolve_tailrl_piper_can import discover_mapping

    mapping = discover_mapping()
    for side in config.active_sides:
        expected = mapping[f"master_{side}"]
        configured = config.master_can_names[side]
        if configured != expected:
            raise RuntimeError(
                f"master {side} CAN identity mismatch: configured {configured!r}, "
                f"immutable USB serial currently resolves to {expected!r}"
            )


@dataclass(frozen=True)
class RuntimeDependencies:
    """Injectable production constructors used by CPU-only node tests."""

    hardware_factory: Callable[[HardwareConfig], HardwareBackendProtocol] = HardwareBackend
    accept_client: Callable[[SocketConfig], ClientTransport] = JsonLineSocketTransport.accept_one
    core_factory: Callable[[BridgeConfig], BridgeCore] = BridgeCore
    service_factory: Callable[..., BridgeService] = BridgeService
    signal_relay_factory: Callable[[], _SignalRelay] = _SignalRelay
    master_role_lock_factory: Callable[[Sequence[str]], Any] = _MasterRoleLocks
    verify_master_can_mapping: Callable[[HardwareConfig], None] = _verify_master_can_mapping


def _env(name: str, fallback: str) -> str:
    return os.environ.get(name, fallback)


def _active_sides(value: str) -> Tuple[str, ...]:
    sides = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    if not sides or len(sides) != len(set(sides)) or not set(sides).issubset({"left", "right"}):
        raise argparse.ArgumentTypeError("active sides must be 'right', 'left', or 'left,right'")
    return tuple(side for side in ("left", "right") if side in sides)


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI without importing ROS or opening a Piper interface."""

    parser = argparse.ArgumentParser(
        description=(
            "Validate or run the 100 Hz standalone TailRL Piper bridge. "
            "Without --execute this command only validates and prints configuration."
        ),
        epilog=ORDINARY_SLAVE_TOPOLOGY,
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly allow ROS publishers, master CAN connections, and robot commands.",
    )
    parser.add_argument(
        "--active-sides",
        type=_active_sides,
        default=_env("PIPER_BRIDGE_ACTIVE_SIDES", "right"),
        metavar="SIDES",
        help="Comma-separated intervention sides (default: right only).",
    )
    parser.add_argument(
        "--master-left-can",
        default=_env("PIPER_MASTER_LEFT_CAN", "can_master_left"),
        help="Left master CAN interface; env PIPER_MASTER_LEFT_CAN.",
    )
    parser.add_argument(
        "--master-right-can",
        default=_env("PIPER_MASTER_RIGHT_CAN", "can_master_right"),
        help="Right master CAN interface; env PIPER_MASTER_RIGHT_CAN.",
    )
    parser.add_argument("--host", default=_env("PIPER_BRIDGE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=_env("PIPER_BRIDGE_PORT", "8765"))
    parser.add_argument(
        "--accept-timeout-seconds",
        type=float,
        default=_env("PIPER_BRIDGE_ACCEPT_TIMEOUT_SECONDS", "30"),
    )
    parser.add_argument(
        "--master-init-timeout-seconds",
        type=float,
        default=_env("PIPER_MASTER_INIT_TIMEOUT_SECONDS", "2"),
    )
    parser.add_argument(
        "--hardware-ready-timeout-seconds",
        type=float,
        default=_env("PIPER_HARDWARE_READY_TIMEOUT_SECONDS", "5"),
    )
    parser.add_argument(
        "--feedback-timeout-seconds",
        type=float,
        default=_env("PIPER_FEEDBACK_TIMEOUT_SECONDS", "0.1"),
    )
    parser.add_argument(
        "--policy-timeout-seconds",
        type=float,
        default=_env("PIPER_POLICY_TIMEOUT_SECONDS", "5"),
        help="Maximum pause between 30 Hz policy targets, including VLA inference latency.",
    )
    parser.add_argument(
        "--policy-pair-max-skew-seconds",
        type=float,
        default=_env("PIPER_POLICY_PAIR_MAX_SKEW_SECONDS", "0.03"),
    )
    parser.add_argument(
        "--topic-graph-check-period-seconds",
        type=float,
        default=_env("PIPER_TOPIC_GRAPH_CHECK_PERIOD_SECONDS", "1"),
    )
    parser.add_argument(
        "--minimum-feedback-hz",
        type=float,
        default=_env("PIPER_MINIMUM_FEEDBACK_HZ", "60"),
        help="Observed feedback must be strictly faster than this threshold.",
    )
    parser.add_argument(
        "--speed-percent",
        type=int,
        default=_env("PIPER_SPEED_PERCENT", "100"),
        help="Piper MoveJ speed percentage in [1, 100].",
    )
    parser.add_argument(
        "--policy-target-left",
        default=_env("PIPER_POLICY_TARGET_LEFT", "/tailrl/policy_target_left"),
    )
    parser.add_argument(
        "--policy-target-right",
        default=_env("PIPER_POLICY_TARGET_RIGHT", "/tailrl/policy_target_right"),
    )
    parser.add_argument(
        "--reset-target-left",
        default=_env("PIPER_RESET_TARGET_LEFT", "/tailrl/reset_target_left"),
    )
    parser.add_argument(
        "--reset-target-right",
        default=_env("PIPER_RESET_TARGET_RIGHT", "/tailrl/reset_target_right"),
    )
    parser.add_argument(
        "--reset-applied",
        default=_env("PIPER_RESET_APPLIED", "/tailrl/reset_applied"),
    )
    parser.add_argument(
        "--puppet-feedback-left",
        default=_env("PIPER_PUPPET_FEEDBACK_LEFT", "/puppet/joint_left"),
    )
    parser.add_argument(
        "--puppet-feedback-right",
        default=_env("PIPER_PUPPET_FEEDBACK_RIGHT", "/puppet/joint_right"),
    )
    parser.add_argument(
        "--puppet-command-left",
        default=_env("PIPER_PUPPET_COMMAND_LEFT", "/master/joint_left"),
    )
    parser.add_argument(
        "--puppet-command-right",
        default=_env("PIPER_PUPPET_COMMAND_RIGHT", "/master/joint_right"),
    )
    parser.add_argument(
        "--puppet-slave-node-prefix-left",
        default=_env("PIPER_PUPPET_SLAVE_NODE_PREFIX_LEFT", "tailrl_puppet_left"),
    )
    parser.add_argument(
        "--puppet-slave-node-prefix-right",
        default=_env("PIPER_PUPPET_SLAVE_NODE_PREFIX_RIGHT", "tailrl_puppet_right"),
    )
    return parser


def config_from_args(args: argparse.Namespace) -> NodeConfig:
    """Map parsed CLI values to shared bridge/hardware contracts."""

    active_sides = args.active_sides
    if isinstance(active_sides, str):
        active_sides = _active_sides(active_sides)
    master_names = {
        "left": str(args.master_left_can),
        "right": str(args.master_right_can),
    }
    common_topics = {
        "policy_target_left": str(args.policy_target_left),
        "policy_target_right": str(args.policy_target_right),
        "reset_target_left": str(args.reset_target_left),
        "reset_target_right": str(args.reset_target_right),
        "reset_applied": str(args.reset_applied),
        "puppet_command_left": str(args.puppet_command_left),
        "puppet_command_right": str(args.puppet_command_right),
    }
    bridge = BridgeConfig(
        active_sides=active_sides,
        servo_rate_hz=100.0,
        minimum_feedback_hz=args.minimum_feedback_hz,
        feedback_timeout_seconds=args.feedback_timeout_seconds,
        allow_policy_return=False,
        **common_topics,
    )
    hardware = HardwareConfig(
        active_sides=active_sides,
        master_can_names={side: master_names[side] for side in active_sides},
        puppet_feedback_left=str(args.puppet_feedback_left),
        puppet_feedback_right=str(args.puppet_feedback_right),
        puppet_slave_node_prefix_left=str(args.puppet_slave_node_prefix_left),
        puppet_slave_node_prefix_right=str(args.puppet_slave_node_prefix_right),
        speed_percent=args.speed_percent,
        servo_rate_hz=100.0,
        minimum_feedback_hz=args.minimum_feedback_hz,
        feedback_timeout_seconds=args.feedback_timeout_seconds,
        policy_timeout_seconds=args.policy_timeout_seconds,
        policy_pair_max_skew_seconds=args.policy_pair_max_skew_seconds,
        topic_graph_check_period_seconds=args.topic_graph_check_period_seconds,
        **common_topics,
    )
    return NodeConfig(
        execute=bool(args.execute),
        bridge=bridge,
        hardware=hardware,
        socket=SocketConfig(
            host=str(args.host),
            port=args.port,
            accept_timeout_seconds=args.accept_timeout_seconds,
        ),
        service=ServiceConfig(
            minimum_loop_rate_hz=args.minimum_feedback_hz,
            hardware_ready_timeout_seconds=args.hardware_ready_timeout_seconds,
        ),
        master_init_timeout_seconds=args.master_init_timeout_seconds,
    )


def parse_config(argv: Optional[Sequence[str]] = None) -> NodeConfig:
    return config_from_args(build_argument_parser().parse_args(argv))


def run_node(config: NodeConfig, dependencies: Optional[RuntimeDependencies] = None) -> int:
    """Run one bridge client session and fail closed on every exit path."""

    if not config.execute:
        return 0
    deps = RuntimeDependencies() if dependencies is None else dependencies
    relay = deps.signal_relay_factory()
    hardware: Optional[HardwareBackendProtocol] = None
    client: Optional[ClientTransport] = None
    service: Optional[BridgeService] = None
    role_locks: Optional[Any] = None
    try:
        relay.install()
        # The shell launcher resolves immutable USB serials, but the process
        # repeats that read-only check so direct module invocation cannot map
        # a master role to a puppet or stale kernel CAN name.
        deps.verify_master_can_mapping(config.hardware)
        # Lock immutable master roles and bind/accept the singleton socket
        # before constructing HardwareBackend. A duplicate process therefore
        # fails with zero CAN opens and zero robot writes.
        role_locks = deps.master_role_lock_factory(config.hardware.active_sides)
        client = deps.accept_client(config.socket)
        # ``accept_one`` may wait for minutes.  Re-resolve the immutable USB
        # identities immediately before HardwareBackend opens CAN so a USB
        # unplug/replug during that wait cannot make a stale canN name target
        # a different arm.
        deps.verify_master_can_mapping(config.hardware)
        # Construction is deliberately below the --execute gate.  It opens
        # ROS and only the active masters' CAN interfaces.
        hardware = deps.hardware_factory(config.hardware)
        # No master control frame is permitted until both repository-owned
        # puppet drivers have unique topic ownership plus fresh, healthy
        # real-CAN feedback.  This preflight deliberately does not require the
        # policy GUI publisher to exist yet.
        hardware.preflight_puppets(config.service.hardware_ready_timeout_seconds)
        # Explicit initialization latches each master's current six joints,
        # enters normal MoveJ policy mode. The first validated POLICY/RESET
        # target then controls both its six joints and gripper.
        hardware.initialize_policy_masters(config.master_init_timeout_seconds)
        core = deps.core_factory(config.bridge)
        service = deps.service_factory(core, hardware, client, config=config.service)
        relay.attach(service)
        service.run()
        if relay.received_signal is not None:
            return 128 + relay.received_signal
        return 0
    except _StopSignalError as exc:
        return 128 + exc.signum
    except KeyboardInterrupt:
        return 130
    except Exception:
        if hardware is not None:
            with contextlib.suppress(Exception):
                hardware.fail_closed("standalone Piper bridge aborted")
        raise
    finally:
        with contextlib.suppress(Exception):
            relay.restore()
        if service is not None:
            service.close()
        else:
            if client is not None:
                with contextlib.suppress(Exception):
                    client.close()
            if hardware is not None:
                try:
                    hardware.fail_closed("standalone Piper bridge stopped before service startup")
                finally:
                    hardware.close()
        if role_locks is not None:
            role_locks.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point; configuration-only mode is the default."""

    try:
        config = parse_config(argv)
        print(json.dumps(config.summary(), sort_keys=True))
        print(ORDINARY_SLAVE_TOPOLOGY)
        if not config.execute:
            print("Configuration validated only; no ROS, CAN, or robot endpoint was opened.")
            return 0
        return run_node(config)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Piper bridge failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover - exercised by the shell launcher
    raise SystemExit(main())

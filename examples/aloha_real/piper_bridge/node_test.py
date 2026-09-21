"""CPU-only tests for the standalone Piper bridge entry point."""

# ruff: noqa: PLR2004, SLF001

import os
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace

import pytest

from examples.aloha_real.piper_bridge import node


class _Relay:
    def __init__(self, events):
        self.events = events
        self.received_signal = None
        self.service = None

    def install(self):
        self.events.append("signals.install")

    def attach(self, service):
        self.events.append("signals.attach")
        self.service = service

    def restore(self):
        self.events.append("signals.restore")


class _Hardware:
    def __init__(self, events, *, init_error=None, preflight_error=None):
        self.events = events
        self.init_error = init_error
        self.preflight_error = preflight_error

    def preflight_puppets(self, timeout_seconds=2.0):
        self.events.append(("hardware.preflight", timeout_seconds))
        if self.preflight_error is not None:
            raise self.preflight_error

    def initialize_policy_masters(self, timeout_seconds=2.0):
        self.events.append(("hardware.initialize", timeout_seconds))
        if self.init_error is not None:
            raise self.init_error

    def fail_closed(self, reason=""):
        self.events.append(("hardware.fail_closed", reason))

    def close(self):
        self.events.append("hardware.close")


class _Client:
    def __init__(self, events, *, close_error=None):
        self.events = events
        self.close_error = close_error

    def close(self):
        self.events.append("client.close")
        if self.close_error is not None:
            raise self.close_error


class _Service:
    def __init__(self, events, *, run_error=None, run_hook=None):
        self.events = events
        self.run_error = run_error
        self.run_hook = run_hook

    def run(self):
        self.events.append("service.run")
        if self.run_hook is not None:
            self.run_hook(self)
        if self.run_error is not None:
            raise self.run_error

    def request_stop(self):
        self.events.append("service.request_stop")

    def close(self):
        self.events.append("service.close")


class _RoleLocks:
    def __init__(self, events, sides):
        self.events = events
        self.events.append(("locks.acquire", tuple(sides)))

    def close(self):
        self.events.append("locks.close")


def _dependencies(
    events,
    *,
    init_error=None,
    preflight_error=None,
    run_error=None,
    run_hook=None,
    relay=None,
    client_close_error=None,
):
    hardware = _Hardware(events, init_error=init_error, preflight_error=preflight_error)
    client = _Client(events, close_error=client_close_error)
    relay = _Relay(events) if relay is None else relay

    def hardware_factory(config):
        events.append(("hardware.construct", config.active_sides))
        return hardware

    def accept_client(config):
        events.append(("client.accept", config.host, config.port))
        return client

    def core_factory(config):
        events.append(("core.construct", config.active_sides))
        return SimpleNamespace(config=config)

    def service_factory(core, actual_hardware, actual_client, *, config):
        assert actual_hardware is hardware
        assert actual_client is client
        events.append(("service.construct", config.hardware_ready_timeout_seconds))
        return _Service(events, run_error=run_error, run_hook=run_hook)

    def verify_master_can_mapping(config):
        events.append(("mapping.verify", dict(config.master_can_names)))

    return node.RuntimeDependencies(
        hardware_factory=hardware_factory,
        accept_client=accept_client,
        core_factory=core_factory,
        service_factory=service_factory,
        signal_relay_factory=lambda: relay,
        master_role_lock_factory=lambda sides: _RoleLocks(events, sides),
        verify_master_can_mapping=verify_master_can_mapping,
    )


def test_default_is_validation_only_right_side_and_policy_return_disabled(capsys):
    config = node.parse_config([])

    assert config.execute is False
    assert config.bridge.active_sides == ("right",)
    assert config.hardware.active_sides == ("right",)
    assert config.hardware.master_can_names == {"right": "can_master_right"}
    assert config.hardware.policy_timeout_seconds == pytest.approx(5.0)
    assert config.hardware.puppet_slave_node_prefix_left == "tailrl_puppet_left"
    assert config.hardware.puppet_slave_node_prefix_right == "tailrl_puppet_right"
    assert config.bridge.allow_policy_return is False

    assert node.main([]) == 0
    output = capsys.readouterr().out
    assert "Configuration validated only" in output
    assert "MoveJ position/velocity (0x00)" in output


def test_environment_and_cli_values_build_matching_contracts(monkeypatch):
    monkeypatch.setenv("PIPER_BRIDGE_ACTIVE_SIDES", "left,right")
    monkeypatch.setenv("PIPER_MASTER_LEFT_CAN", "can42")
    monkeypatch.setenv("PIPER_MASTER_RIGHT_CAN", "can43")
    monkeypatch.setenv("PIPER_BRIDGE_PORT", "9876")
    config = node.parse_config(
        [
            "--policy-target-right",
            "/policy/right",
            "--puppet-command-right",
            "/command/right",
            "--speed-percent",
            "80",
        ]
    )

    assert config.bridge.active_sides == ("left", "right")
    assert config.hardware.master_can_names == {"left": "can42", "right": "can43"}
    assert config.socket.port == 9876
    assert config.hardware.speed_percent == 80
    assert config.bridge.policy_target_right == "/policy/right"
    assert config.hardware.puppet_command_right == "/command/right"


def test_non_local_socket_and_bad_active_sides_are_rejected():
    with pytest.raises(ValueError, match="localhost"):
        node.parse_config(["--host", "0.0.0.0"])
    with pytest.raises(SystemExit):
        node.parse_config(["--active-sides", "front"])
    with pytest.raises(ValueError, match="finite and positive"):
        node.parse_config(["--master-init-timeout-seconds", "nan"])
    with pytest.raises(ValueError, match="legacy or renamed drivers are not allowed"):
        node.parse_config(["--puppet-slave-node-prefix-right", "piper_slave_right"])


def test_validation_mode_never_constructs_hardware_or_accepts_client():
    events = []
    config = node.parse_config([])

    assert node.run_node(config, _dependencies(events)) == 0
    assert events == []


def test_process_level_mapping_check_rejects_stale_or_wrong_master_interface(monkeypatch):
    import scripts.resolve_tailrl_piper_can as resolver

    monkeypatch.setattr(
        resolver,
        "discover_mapping",
        lambda: {
            "master_left": "can10",
            "master_right": "can11",
            "puppet_left": "can12",
            "puppet_right": "can13",
        },
    )
    config = node.parse_config(["--execute", "--master-right-can", "can13"])

    with pytest.raises(RuntimeError, match="CAN identity mismatch"):
        node._verify_master_can_mapping(config.hardware)


def test_mapping_failure_precedes_role_lock_socket_and_hardware():
    events = []
    dependencies = _dependencies(events)

    def mapping_failure(config):
        events.append(("mapping.verify", dict(config.master_can_names)))
        raise RuntimeError("immutable mapping mismatch")

    dependencies = node.RuntimeDependencies(
        hardware_factory=dependencies.hardware_factory,
        accept_client=dependencies.accept_client,
        core_factory=dependencies.core_factory,
        service_factory=dependencies.service_factory,
        signal_relay_factory=dependencies.signal_relay_factory,
        master_role_lock_factory=dependencies.master_role_lock_factory,
        verify_master_can_mapping=mapping_failure,
    )

    with pytest.raises(RuntimeError, match="immutable mapping mismatch"):
        node.run_node(node.parse_config(["--execute"]), dependencies)

    assert events == [
        "signals.install",
        ("mapping.verify", {"right": "can_master_right"}),
        "signals.restore",
    ]


def test_master_role_lock_rejects_duplicate_process_before_hardware(monkeypatch, tmp_path):
    # A malicious/stale environment override cannot split the physical-role
    # lock namespace; production always uses the immutable /tmp path.
    monkeypatch.setenv("PIPER_BRIDGE_LOCK_DIR", str(tmp_path))
    first = node._MasterRoleLocks(("right",))
    try:
        with pytest.raises(RuntimeError, match="already owned"):
            node._MasterRoleLocks(("right",))
    finally:
        first.close()

    # Releasing the first process lock permits a later clean restart.
    restarted = node._MasterRoleLocks(("right",))
    restarted.close()
    assert list(tmp_path.iterdir()) == []


def test_master_role_lock_serializes_right_only_and_left_only_topologies():
    right_owner = node._MasterRoleLocks(("right",))
    try:
        with pytest.raises(RuntimeError, match="puppet-command topology.*already owned"):
            node._MasterRoleLocks(("left",))
    finally:
        right_owner.close()


def test_role_lock_failure_opens_neither_socket_nor_hardware():
    events = []
    dependencies = _dependencies(events)

    def lock_failure(sides):
        events.append(("locks.acquire", tuple(sides)))
        raise RuntimeError("role is already owned")

    dependencies = node.RuntimeDependencies(
        hardware_factory=dependencies.hardware_factory,
        accept_client=dependencies.accept_client,
        core_factory=dependencies.core_factory,
        service_factory=dependencies.service_factory,
        signal_relay_factory=dependencies.signal_relay_factory,
        master_role_lock_factory=lock_failure,
        verify_master_can_mapping=dependencies.verify_master_can_mapping,
    )

    with pytest.raises(RuntimeError, match="already owned"):
        node.run_node(node.parse_config(["--execute"]), dependencies)

    assert events == [
        "signals.install",
        ("mapping.verify", {"right": "can_master_right"}),
        ("locks.acquire", ("right",)),
        "signals.restore",
    ]


def test_execute_locks_and_accepts_before_opening_hardware():
    events = []
    config = node.parse_config(["--execute", "--master-init-timeout-seconds", "3.5"])

    assert node.run_node(config, _dependencies(events)) == 0

    assert events[:12] == [
        "signals.install",
        ("mapping.verify", {"right": "can_master_right"}),
        ("locks.acquire", ("right",)),
        ("client.accept", "127.0.0.1", 8765),
        ("mapping.verify", {"right": "can_master_right"}),
        ("hardware.construct", ("right",)),
        ("hardware.preflight", 5.0),
        ("hardware.initialize", 3.5),
        ("core.construct", ("right",)),
        ("service.construct", 5.0),
        "signals.attach",
        "service.run",
    ]
    assert events[12:] == ["signals.restore", "service.close", "locks.close"]


def test_mapping_is_reverified_after_accept_and_before_hardware_open():
    events = []
    dependencies = _dependencies(events)
    calls = 0

    def mapping_changes_while_waiting(config):
        nonlocal calls
        calls += 1
        events.append(("mapping.verify", calls, dict(config.master_can_names)))
        if calls == 2:
            raise RuntimeError("master USB mapping changed while waiting for the GUI")

    dependencies = node.RuntimeDependencies(
        hardware_factory=dependencies.hardware_factory,
        accept_client=dependencies.accept_client,
        core_factory=dependencies.core_factory,
        service_factory=dependencies.service_factory,
        signal_relay_factory=dependencies.signal_relay_factory,
        master_role_lock_factory=dependencies.master_role_lock_factory,
        verify_master_can_mapping=mapping_changes_while_waiting,
    )

    with pytest.raises(RuntimeError, match="mapping changed"):
        node.run_node(node.parse_config(["--execute"]), dependencies)

    assert ("client.accept", "127.0.0.1", 8765) in events
    assert not any(isinstance(event, tuple) and event[0] == "hardware.construct" for event in events)
    assert events[-3:] == ["signals.restore", "client.close", "locks.close"]


def test_puppet_preflight_failure_prevents_master_initialization() -> None:
    events = []
    config = node.parse_config(["--execute"])

    with pytest.raises(RuntimeError, match="puppet missing"):
        node.run_node(config, _dependencies(events, preflight_error=RuntimeError("puppet missing")))

    assert ("hardware.preflight", 5.0) in events
    assert not any(isinstance(event, tuple) and event[0] == "hardware.initialize" for event in events)


def test_initialization_failure_is_failed_closed_and_closed():
    events = []
    config = node.parse_config(["--execute"])

    with pytest.raises(RuntimeError, match="initialization failed"):
        node.run_node(config, _dependencies(events, init_error=RuntimeError("initialization failed")))

    assert ("client.accept", "127.0.0.1", 8765) in events
    assert "client.close" in events
    assert any(isinstance(event, tuple) and event[0] == "hardware.fail_closed" for event in events)
    assert events[-2:] == ["hardware.close", "locks.close"]


def test_service_exception_is_failed_closed_and_service_closed():
    events = []
    config = node.parse_config(["--execute"])

    with pytest.raises(RuntimeError, match="cycle failed"):
        node.run_node(config, _dependencies(events, run_error=RuntimeError("cycle failed")))

    assert any(isinstance(event, tuple) and event[0] == "hardware.fail_closed" for event in events)
    assert events[-3:] == ["signals.restore", "service.close", "locks.close"]


def test_client_close_failure_cannot_skip_hardware_close_before_service():
    events = []
    config = node.parse_config(["--execute"])

    def fail_during_core(_config):
        raise RuntimeError("core failed")

    dependencies = _dependencies(events, client_close_error=RuntimeError("close failed"))
    dependencies = node.RuntimeDependencies(
        hardware_factory=dependencies.hardware_factory,
        accept_client=dependencies.accept_client,
        core_factory=fail_during_core,
        service_factory=dependencies.service_factory,
        signal_relay_factory=dependencies.signal_relay_factory,
        master_role_lock_factory=dependencies.master_role_lock_factory,
        verify_master_can_mapping=dependencies.verify_master_can_mapping,
    )

    with pytest.raises(RuntimeError, match="core failed"):
        node.run_node(config, dependencies)

    assert "client.close" in events
    assert events[-2:] == ["hardware.close", "locks.close"]


def test_signal_relay_requests_service_stop_after_attachment():
    events = []
    relay = node._SignalRelay(signal_module=SimpleNamespace(SIGINT=2, SIGTERM=15))
    service = _Service(events)
    relay.attach(service)

    relay._handle(15, None)

    assert relay.received_signal == 15
    assert events == ["service.request_stop"]


def test_signal_before_service_interrupts_blocking_startup():
    relay = node._SignalRelay(signal_module=SimpleNamespace(SIGINT=2, SIGTERM=15))

    with pytest.raises(node._StopSignalError) as error:
        relay._handle(2, None)

    assert error.value.signum == 2


def test_running_signal_returns_signal_exit_code_and_closes():
    events = []
    relay = _Relay(events)

    def run_hook(service):
        relay.received_signal = signal.SIGTERM
        service.request_stop()

    config = node.parse_config(["--execute"])
    result = node.run_node(config, _dependencies(events, run_hook=run_hook, relay=relay))

    assert result == 128 + signal.SIGTERM
    assert "service.request_stop" in events
    assert events[-3:] == ["signals.restore", "service.close", "locks.close"]


def test_launcher_is_checkout_relative_and_has_no_robot_home_path():
    launcher = Path(__file__).parents[3] / "scripts" / "start_tailrl_piper_bridge.sh"
    text = launcher.read_text(encoding="utf-8")

    assert "BASH_SOURCE[0]" in text
    assert "PIPER_BRIDGE_PYTHON" in text
    assert "resolve_tailrl_piper_can.py" in text
    assert "PIPER_MASTER_RIGHT_CAN" in text
    assert "/home/" not in text
    assert "start_ms_piper.launch" in text


def test_execute_launcher_uses_serial_mapping_over_stale_environment(tmp_path):
    launcher = Path(__file__).parents[3] / "scripts" / "start_tailrl_piper_bridge.sh"
    fake_python = tmp_path / "fake-python"
    fake_python.write_text(
        """#!/usr/bin/env bash
if [[ "${1:-}" == *resolve_tailrl_piper_can.py ]]; then
  cat <<'EOF'
master_left\tcan_serial_left\t0038002A5631511920313857
master_right\tcan_serial_right\t0022002F5443571620393433
puppet_left\tcan_puppet_left\t001A00245631511920313857
puppet_right\tcan_puppet_right\t002200325443571620393433
EOF
  exit 0
fi
printf '%s|%s|%s\n' "$PIPER_MASTER_LEFT_CAN" "$PIPER_MASTER_RIGHT_CAN" "$*"
"""
    )
    fake_python.chmod(0o755)
    environment = {
        **os.environ,
        "PIPER_BRIDGE_PYTHON": str(fake_python),
        "PIPER_MASTER_LEFT_CAN": "can_stale_puppet_left",
        "PIPER_MASTER_RIGHT_CAN": "can_stale_puppet_right",
    }

    result = subprocess.run(
        ["bash", str(launcher), "--execute", "--active-sides", "right"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("can_serial_left|can_serial_right|")
    assert "-m examples.aloha_real.piper_bridge.node --execute --active-sides right" in result.stdout


@pytest.mark.parametrize(
    "arguments",
    [
        ["--execute", "--master-right-can", "can9"],
        ["--master-left-can=can8", "--execute"],
    ],
)
def test_execute_launcher_rejects_manual_master_can_arguments(tmp_path, arguments):
    launcher = Path(__file__).parents[3] / "scripts" / "start_tailrl_piper_bridge.sh"
    fake_python = tmp_path / "must-not-run"
    fake_python.write_text("#!/usr/bin/env bash\nexit 99\n")
    fake_python.chmod(0o755)

    result = subprocess.run(
        ["bash", str(launcher), *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
        env={**os.environ, "PIPER_BRIDGE_PYTHON": str(fake_python)},
    )

    assert result.returncode == 2
    assert "immutable USB serial mapping is authoritative" in result.stderr


def test_execute_launcher_rejects_external_can_owner_before_resolving(tmp_path):
    launcher = Path(__file__).parents[3] / "scripts" / "start_tailrl_piper_bridge.sh"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_ps = fake_bin / "ps"
    fake_ps.write_text("#!/usr/bin/env bash\nprintf '%s\\n' '4242 python piper_tailrl_right_pair_takeover_test.py'\n")
    fake_ps.chmod(0o755)
    fake_python = tmp_path / "must-not-run"
    fake_python.write_text("#!/usr/bin/env bash\nexit 99\n")
    fake_python.chmod(0o755)

    result = subprocess.run(
        ["bash", str(launcher), "--execute"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
        env={
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "PIPER_BRIDGE_PYTHON": str(fake_python),
        },
    )

    assert result.returncode == 4
    assert "interactive takeover test owns master and puppet CAN" in result.stderr

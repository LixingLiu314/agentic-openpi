"""CPU-only tests for the portable TailRL Piper deployment files."""

# ruff: noqa: PLR2004
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from scripts import resolve_tailrl_piper_can as resolver


def _fake_sysfs(tmp_path: Path, interfaces):
    root = tmp_path / "sys" / "class" / "net"
    root.mkdir(parents=True)
    for interface in interfaces:
        (root / interface).mkdir()
    return root


def _udev_runner(serial_by_interface, calls):
    def run(command, **kwargs):
        calls.append((command, kwargs))
        interface = Path(command[-1].split("=", 1)[1]).name
        serial = serial_by_interface.get(interface)
        if serial is None:
            return SimpleNamespace(returncode=1, stdout="", stderr="no udev record")
        return SimpleNamespace(
            returncode=0,
            stdout=f"DEVPATH=/devices/fake/{interface}\nID_SERIAL_SHORT={serial}\n",
            stderr="",
        )

    return run


def _make_executable(path: Path, contents: str):
    path.write_text(contents)
    path.chmod(0o755)


def _fake_deployment_environment(tmp_path: Path):
    workspace = tmp_path / "portable-piper-workspace"
    piper_package = workspace / "src" / "piper"
    (workspace / "devel").mkdir(parents=True)
    (piper_package / "scripts").mkdir(parents=True)
    (workspace / "devel" / "setup.bash").write_text("")
    (piper_package / "scripts" / "piper_start_slave_node.py").write_text("")
    ros_setup = tmp_path / "ros-noetic-setup.bash"
    ros_setup.write_text("")

    marker = tmp_path / "mutation-marker"
    _make_executable(
        workspace / "can_config_tailrl_four_arm.sh",
        '#!/usr/bin/env bash\nprintf "CAN CONFIG RAN\\n" >>"${FAKE_MUTATION_MARKER}"\n',
    )

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    _make_executable(
        fake_bin / "fake-python",
        """#!/usr/bin/env bash
if [[ "${1:-}" == "-c" ]]; then
  [[ "${FAKE_PYTHON_IMPORTS_OK:-1}" == "1" ]]
  exit
fi
if [[ "${1:-}" == *"hold_tailrl_piper_stack_lock.py" ]]; then
  if [[ "${FAKE_STACK_LOCK_BUSY:-0}" == "1" ]]; then
    printf "LOCK_BUSY test owner already holds stack lock\n"
    exit 4
  fi
  printf "LOCKED\n"
  cat >/dev/null
  exit 0
fi
if [[ "${1:-}" == *"puppet_driver.py" ]]; then
  printf "DRIVER %s\\n" "$*" >>"${FAKE_MUTATION_MARKER}"
  sleep "${FAKE_DRIVER_SLEEP:-0.05}"
  exit "${FAKE_DRIVER_STATUS:-0}"
fi
cat <<'EOF'
master_left\tcan7\t0038002A5631511920313857
master_right\tcan2\t0022002F5443571620393433
puppet_left\tcan10\t001A00245631511920313857
puppet_right\tcan5\t002200325443571620393433
EOF
""",
    )
    _make_executable(fake_bin / "ps", "#!/usr/bin/env bash\nexit 0\n")

    environment = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "PIPER_ROS_WORKSPACE": str(workspace),
        "ROS_NOETIC_SETUP": str(ros_setup),
        "PIPER_DEPLOY_PYTHON": "fake-python",
        "FAKE_PIPER_PACKAGE": str(piper_package),
        "FAKE_MUTATION_MARKER": str(marker),
    }
    return environment, fake_bin, marker


def test_discover_mapping_uses_only_read_only_udevadm_queries(tmp_path):
    interfaces = ["lo", "can7", "can2", "can10", "can5"]
    sysfs = _fake_sysfs(tmp_path, interfaces)
    serial_by_interface = {
        "can7": resolver.SERIAL_BY_ROLE["master_left"],
        "can2": resolver.SERIAL_BY_ROLE["master_right"],
        "can10": resolver.SERIAL_BY_ROLE["puppet_left"],
        "can5": resolver.SERIAL_BY_ROLE["puppet_right"],
    }
    calls = []

    mapping = resolver.discover_mapping(sysfs, "fake-udevadm", _udev_runner(serial_by_interface, calls))

    assert mapping == {
        "master_left": "can7",
        "master_right": "can2",
        "puppet_left": "can10",
        "puppet_right": "can5",
    }
    assert len(calls) == len(interfaces)
    for command, kwargs in calls:
        assert command[:3] == ["fake-udevadm", "info", "--query=property"]
        assert command[3].startswith("--path=")
        assert kwargs == {"check": False, "capture_output": True, "text": True}


def test_missing_or_duplicate_immutable_serial_fails_closed(tmp_path):
    sysfs = _fake_sysfs(tmp_path, ["can0", "can1", "can2", "can3", "can4"])
    incomplete = {
        "can0": resolver.SERIAL_BY_ROLE["master_left"],
        "can1": resolver.SERIAL_BY_ROLE["master_right"],
        "can2": resolver.SERIAL_BY_ROLE["puppet_left"],
    }
    with pytest.raises(resolver.MappingError, match="missing required.*puppet_right"):
        resolver.discover_mapping(sysfs, run=_udev_runner(incomplete, []))

    duplicate = {
        **incomplete,
        "can3": resolver.SERIAL_BY_ROLE["puppet_right"],
        "can4": resolver.SERIAL_BY_ROLE["puppet_right"],
    }
    with pytest.raises(resolver.MappingError, match="duplicate USB serial.*puppet_right"):
        resolver.discover_mapping(sysfs, run=_udev_runner(duplicate, []))


def test_cli_formats_are_machine_readable_and_explicitly_read_only(monkeypatch, capsys):
    mapping = {role: f"can{index}" for index, role in enumerate(resolver.SERIAL_BY_ROLE)}
    monkeypatch.setattr(resolver, "discover_mapping", lambda *_args, **_kwargs: mapping)

    assert resolver.main([]) == 0
    table = capsys.readouterr().out
    assert "TailRL Piper CAN mapping (read-only)" in table
    assert "no CAN interface was changed" in table

    assert resolver.main(["--format", "tsv"]) == 0
    tsv = capsys.readouterr().out
    assert tsv.splitlines()[0] == (f"master_left\tcan0\t{resolver.SERIAL_BY_ROLE['master_left']}")

    assert resolver.main(["--format", "json"]) == 0
    output = capsys.readouterr().out
    assert '"puppet_right"' in output
    assert '"interface": "can3"' in output


def test_legacy_launch_file_is_inert_and_points_to_transactional_launcher():
    repo_root = Path(__file__).resolve().parents[1]
    launch_path = repo_root / "examples/aloha_real/piper_bridge/launch/tailrl_puppet_slaves.launch"
    root = ET.parse(launch_path).getroot()

    assert root.tag == "launch"
    assert root.findall("node") == []
    launch_text = launch_path.read_text()
    assert "start_tailrl_puppet_stack.sh [execute flag]" in launch_text
    assert "Intentionally inert" in launch_text


def test_launcher_is_portable_dry_run_by_default_and_has_one_mutating_boundary():
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts/start_tailrl_puppet_stack.sh"
    contents = script.read_text()

    assert "/home/" not in contents
    assert "BASH_SOURCE[0]" in contents
    assert "PIPER_ROS_WORKSPACE" in contents
    assert 'bash "${can_config}" --apply --up' in contents
    assert contents.count("--apply --up") == 2  # one help line and one invocation
    assert "start_ms_piper.launch" in contents
    assert "start_tailrl_four_arm_readonly.launch" in contents
    assert "start_slave_aloha.launch" in contents
    assert "piper_tailrl_readonly_node.py" in contents
    assert "piper_bridge/puppet_driver.py" in contents
    assert "trap cleanup_all EXIT" in contents
    assert "hold_tailrl_piper_stack_lock.py" in contents
    assert "O_NOFOLLOW" in contents
    assert 'wait -n "${child_pids[@]}"' in contents
    assert "--health-topic" in contents
    assert "--ack-topic" in contents
    assert "if ! ${execute}; then" in contents

    result = subprocess.run(
        ["bash", str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0
    assert "Without --execute" in result.stdout
    assert "starts no master" in result.stdout


def test_launcher_default_path_validates_without_can_or_ros_mutation(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts/start_tailrl_puppet_stack.sh"
    environment, _fake_bin, marker = _fake_deployment_environment(tmp_path)

    result = subprocess.run(
        ["bash", str(script)],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
        env=environment,
    )

    assert result.returncode == 0, result.stderr
    assert "Read-only validation complete" in result.stdout
    assert "puppet_left:         can10" in result.stdout
    assert "puppet_right:        can5" in result.stdout
    assert "no ROS node started" in result.stdout
    assert not marker.exists()


def test_launcher_rejects_python_without_sdk_before_can_mutation(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts/start_tailrl_puppet_stack.sh"
    environment, _fake_bin, marker = _fake_deployment_environment(tmp_path)
    environment["FAKE_PYTHON_IMPORTS_OK"] = "0"

    result = subprocess.run(
        ["bash", str(script), "--execute"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
        env=environment,
    )

    assert result.returncode == 2
    assert "must import piper_sdk, rospy, sensor_msgs, and std_msgs" in result.stderr
    assert not marker.exists()


def test_execute_starts_two_repo_drivers_with_exact_python_and_can_names(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts/start_tailrl_puppet_stack.sh"
    environment, fake_bin, marker = _fake_deployment_environment(tmp_path)

    result = subprocess.run(
        ["bash", str(script), "--execute"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
        env=environment,
    )

    # Both fake required drivers exit immediately with status 0.  A production
    # required child doing so is an error and transactionally stops its peer.
    assert result.returncode == 5, result.stderr
    marker_lines = marker.read_text().splitlines()
    assert marker_lines[0] == "CAN CONFIG RAN"
    driver_lines = marker_lines[1:]
    assert len(driver_lines) == 2
    left_line = next(line for line in driver_lines if "--side left" in line)
    right_line = next(line for line in driver_lines if "--side right" in line)
    assert str(fake_bin / "fake-python") == environment["PATH"].split(":", 1)[0] + "/fake-python"
    assert "--can-name can10" in left_line
    assert "--node-name tailrl_puppet_left" in left_line
    assert "--can-name can5" in right_line
    assert "--node-name tailrl_puppet_right" in right_line
    assert "--health-topic /tailrl/puppet_health_left" in left_line
    assert "--ack-topic /tailrl/puppet_ack_right" in right_line


def test_execute_stack_lock_failure_causes_zero_can_mutation_and_zero_driver_start(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts/start_tailrl_puppet_stack.sh"
    environment, _fake_bin, marker = _fake_deployment_environment(tmp_path)
    environment["FAKE_STACK_LOCK_BUSY"] = "1"

    result = subprocess.run(
        ["bash", str(script), "--execute"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
        env=environment,
    )

    assert result.returncode == 2
    assert "whole-stack role lock refused startup" in result.stderr
    assert not marker.exists()


def test_whole_stack_lock_is_nonblocking_and_released_with_holder(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    helper = repo_root / "scripts/hold_tailrl_piper_stack_lock.py"
    lock_path = tmp_path / "stack.lock"
    first = subprocess.Popen(
        [sys.executable, str(helper), "--lock-path", str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert first.stdout.readline().strip() == "LOCKED"
    second = subprocess.run(
        [sys.executable, str(helper), "--lock-path", str(lock_path)],
        input="",
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert second.returncode == 4
    assert second.stdout.startswith("LOCK_BUSY")
    first.stdin.close()
    assert first.wait(timeout=5) == 0

    third = subprocess.run(
        [sys.executable, str(helper), "--lock-path", str(lock_path)],
        input="",
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert third.returncode == 0
    assert third.stdout.startswith("LOCKED")


def test_launcher_rejects_mit_or_duplicate_stack_before_mapping_or_mutation(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts/start_tailrl_puppet_stack.sh"
    environment, fake_bin, marker = _fake_deployment_environment(tmp_path)
    _make_executable(
        fake_bin / "ps",
        "#!/usr/bin/env bash\nprintf '%s\\n' '4242 /usr/bin/roslaunch piper start_ms_piper.launch'\n",
    )

    result = subprocess.run(
        ["bash", str(script)],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
        env=environment,
    )

    assert result.returncode == 4
    assert "MIT-mode Piper stack (0xAD)" in result.stderr
    assert not marker.exists()

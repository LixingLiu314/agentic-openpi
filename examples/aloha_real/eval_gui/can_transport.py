"""Read-only CAN transmit checks for EAI execution; faults stay latched."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import time


FOLLOWER_SERIALS = {
    "left": "001A00245631511920313857",
    "right": "002200325443571620393433",
}


class CANTransportError(RuntimeError):
    pass


class QueueProgress:
    """Detect fresh packet loss and queued traffic with no transmit progress."""

    def __init__(self, stall_seconds=0.5):
        self.stall_seconds = float(stall_seconds)
        self.last = {}
        self.observed = {}
        self.progress_at = {}
        self.failure = None

    def fail(self, reason):
        if self.failure is None:
            self.failure = str(reason)
        raise CANTransportError(self.failure + "；双臂停止发送，请先恢复通信并重新连接。")

    def observe(self, samples, now):
        if self.failure is not None:
            self.fail(self.failure)
        if set(samples) != set(FOLLOWER_SERIALS):
            self.fail("没有收到完整的双臂 CAN 发送状态")
        self.observed = copy.deepcopy(samples)
        for side, sample in samples.items():
            if not sample["up"] or sample["state"] != "ERROR-ACTIVE":
                self.fail(f"{side} CAN 接口状态异常：{sample['state']}")
            if sample["bitrate"] != 1000000:
                self.fail(f"{side} CAN 波特率与 1 Mbps 配置不一致")
            previous = self.last.get(side)
            if previous is not None:
                if (sample["iface"], sample["ifindex"]) != (previous["iface"], previous["ifindex"]):
                    self.fail(f"{side} CAN 接口已发生变化")
                if sample["drops"] > previous["drops"]:
                    self.fail(f"{side} CAN 新增发送丢帧：{previous['drops']} → {sample['drops']}")
                if sample["drops"] < previous["drops"] or sample["packets"] < previous["packets"]:
                    self.fail(f"{side} CAN 计数器被重置，需重新连接")
                if (sample["qlen"] == 0 or previous["qlen"] == 0
                        or sample["packets"] > previous["packets"]):
                    self.progress_at[side] = now
                elif now - self.progress_at[side] >= self.stall_seconds:
                    self.fail(f"{side} CAN 发送队列阻塞：积压 {sample['qlen']} 帧，"
                              f"超过 {self.stall_seconds:.1f} 秒未发送")
            else:
                self.progress_at[side] = now
            self.last[side] = dict(sample)


class KernelQueues:
    """Only reads serial identities, link state and qdisc counters."""

    def __init__(self):
        self.bindings = None

    @staticmethod
    def command(args):
        result = subprocess.run(args, capture_output=True, text=True, timeout=0.5, check=True)
        return json.loads(result.stdout)

    def discover(self):
        found = {}
        for interface in Path("/sys/class/net").glob("can*"):
            try:
                serial = (interface / "device/../serial").resolve().read_text().strip()
            except OSError:
                continue
            for side, expected in FOLLOWER_SERIALS.items():
                if serial == expected:
                    if side in found:
                        raise CANTransportError(f"{side} CAN 序列号对应多个接口")
                    found[side] = interface.name
        if set(found) != set(FOLLOWER_SERIALS):
            raise CANTransportError("未找到序列号匹配的双臂 CAN 接口")
        return found

    def __call__(self):
        if self.bindings is None:
            self.bindings = self.discover()
        links = {item["ifname"]: item for item in
                 self.command(["ip", "-j", "-details", "link", "show", "type", "can"])}
        samples = {}
        for side, interface in self.bindings.items():
            actual_serial = (Path("/sys/class/net") / interface / "device/../serial").resolve().read_text().strip()
            if actual_serial != FOLLOWER_SERIALS[side]:
                raise CANTransportError(f"{side} CAN 序列号发生变化")
            link = links[interface]
            info = link["linkinfo"]["info_data"]
            queues = self.command(["tc", "-j", "-s", "qdisc", "show", "dev", interface])
            queue = next(item for item in queues if item.get("root"))
            samples[side] = {
                "iface": interface, "ifindex": int(link["ifindex"]),
                "up": "UP" in link["flags"], "state": info["state"],
                "bitrate": int(info["bittiming"]["bitrate"]),
                "packets": int(queue["packets"]), "drops": int(queue["drops"]),
                "qlen": int(queue["qlen"]),
            }
        return samples


class CANTransportGuard:
    """No CAN transmissions, interface resets, motor commands or automatic recovery."""

    def __init__(self, reader=None, clock=time.monotonic, sleep=time.sleep,
                 interval=0.1, stall_seconds=0.5):
        self.reader = reader if reader is not None else KernelQueues()
        self.clock, self.sleep = clock, sleep
        self.interval = float(interval)
        self.watch = QueueProgress(stall_seconds)
        self.armed = False
        self.last_check = float("-inf")

    @property
    def snapshot(self):
        return {"failure": self.watch.failure, "interfaces": copy.deepcopy(self.watch.observed),
                "poll_seconds": self.interval, "stall_seconds": self.watch.stall_seconds}

    def read(self):
        try:
            samples = self.reader()
            now = self.clock()
            self.watch.observe(samples, now)
            self.last_check = now
            return samples
        except CANTransportError as error:
            if self.watch.failure is None:
                self.watch.fail(str(error))
            raise
        except Exception as error:
            self.watch.fail(f"无法读取 CAN 发送状态：{error}")

    def preflight(self):
        deadline = self.clock() + self.watch.stall_seconds
        while True:
            samples = self.read()
            if all(sample["qlen"] == 0 for sample in samples.values()):
                self.armed = True
                return
            if self.clock() >= deadline:
                self.watch.fail("开始执行前 CAN 发送队列未清空")
            self.sleep(0.02)

    def check(self):
        if self.watch.failure is not None:
            self.watch.fail(self.watch.failure)
        if not self.armed:
            self.preflight()
        elif self.clock() - self.last_check >= self.interval:
            self.read()

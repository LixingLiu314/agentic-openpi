"""Native model/GUI service for RPent; starts no planner and publishes no robot commands."""

import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

from openpi_client import msgpack_numpy
from websockets.asyncio.server import serve

from .protocol import PROTOCOL, RPENT_BRIDGE_PROTOCOL
from .memory import Memory
from .rpent_bridge import RpentBridge
from .serving import load_native
from .tools import NativeTools


def rpc_server(bridge, host="127.0.0.1", port=8005):
    """Expose only the bridge command protocol over local MessagePack HTTP."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path != "/healthz":
                self.send_error(404)
                return
            self._send(dict(protocol=RPENT_BRIDGE_PROTOCOL, decision_owner="native_rpent"))

        def _send(self, result):
            body = msgpack_numpy.Packer().pack(result)
            self.send_response(200)
            self.send_header("Content-Type", "application/msgpack")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/call":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 16 * 1024 * 1024:
                self.send_error(413)
                return
            try:
                request = msgpack_numpy.unpackb(self.rfile.read(length))
                planner = request.get("planner")
                if not isinstance(planner, str) or len(planner) != 32:
                    raise ValueError("Each RPent planner must provide its run identity")
                result = bridge.call(
                    request["method"], request.get("params", {}), request.get("session"), planner
                )
            except Exception as exc:
                result = dict(error=str(exc), error_type=type(exc).__name__)
            self._send(result)

    return ThreadingHTTPServer((host, port), Handler)


class GuiEndpoint:
    """Keep the existing Python 3.8 GUI protocol and native14 action payload."""

    def __init__(self, bridge):
        self.bridge = bridge
        self.active = False

    async def connection(self, socket):
        if self.active:
            await socket.close(code=1013, reason="Robot session already connected")
            return
        self.active = True
        key = None
        pack = msgpack_numpy.Packer().pack
        try:
            await socket.send(
                pack(
                    dict(
                        inference_pipeline=PROTOCOL,
                        action_horizon=50,
                        action_dim=14,
                        reset_pose=None,
                        decision_owner="native_rpent",
                        assessment_policy="main_visual_chunk_checkpoints",
                        budgets=self.bridge.settings,
                    )
                )
            )
            async for raw in socket:
                payload = msgpack_numpy.unpackb(raw)
                if payload.pop("protocol", None) != PROTOCOL:
                    raise ValueError("Use the matching EAI harness GUI protocol")
                key, sequence, mode = (
                    payload.pop("session"),
                    payload.pop("sequence"),
                    payload.pop("execution_mode"),
                )
                if (
                    not isinstance(key, str)
                    or len(key) != 32
                    or type(sequence) is not int
                    or mode not in ("live", "shadow")
                    or set(payload)
                    != {"images", "state", "prompt", "foreact_image", "execution_evidence"}
                ):
                    raise ValueError("Invalid GUI observation envelope")
                # Periodically detect a disconnected GUI while infer waits for RPent.
                pending = asyncio.create_task(
                    asyncio.to_thread(
                        self.bridge.infer, payload, session=key, sequence=sequence, mode=mode
                    )
                )
                while not pending.done():
                    await asyncio.wait({pending}, timeout=0.2)
                    if socket.state.name == "CLOSED":
                        self.bridge.disconnect(key)
                result = await pending
                if socket.state.name == "CLOSED":
                    return
                await socket.send(
                    pack(dict(result, protocol=PROTOCOL, session=key, sequence=sequence))
                )
        finally:
            if key is not None:
                self.bridge.disconnect(key)
            self.active = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--rpc-port", type=int, default=8005)
    parser.add_argument("--foreact-host", default="10.2.152.17")
    parser.add_argument("--foreact-port", type=int, default=5118)
    parser.add_argument("--check-every", "--verify-every", dest="check_every", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=64)
    parser.add_argument("--max-total-chunks", type=int, default=192)
    parser.add_argument("--fixed-modes", nargs="+", choices=("subtask", "traj", "subgoal"))
    parser.add_argument(
        "--experience-profile",
        default="default",
        help="Separate experiments/controllers sharing checkpoint paths",
    )
    args = parser.parse_args()
    if not 1 <= args.check_every <= args.max_chunks <= args.max_total_chunks:
        parser.error("Require 1 <= check-every <= max-chunks <= max-total-chunks")
    checkpoints = args.model_root / "checkpoints"
    native = load_native(
        args,
        checkpoints / "pi05_aloha_eai_all_cot_dropout/eai_all_cot_dropout_seed42_20261118/5000",
        checkpoints / "eai_pali/eai_pali_subtask_seed42_20261118/step_005000",
        checkpoints / "eai_pali/eai_pali_traj_seed42_20261118/step_005000",
    )
    bridge = RpentBridge(
        NativeTools(native),
        Memory(args.memory),
        check_every=args.check_every,
        max_chunks=args.max_chunks,
        max_total_chunks=args.max_total_chunks,
        fixed_modes=args.fixed_modes,
        experience_profile=args.experience_profile,
    )
    http = rpc_server(bridge, port=args.rpc_port)
    worker = threading.Thread(target=http.serve_forever, daemon=True)
    worker.start()

    async def run():
        async with serve(
            GuiEndpoint(bridge).connection,
            "127.0.0.1",
            args.port,
            compression=None,
            max_size=16 * 1024 * 1024,
        ):
            await asyncio.Future()

    try:
        asyncio.run(run())
    finally:
        with bridge.cv:
            bridge._stop("RPent bridge server stopped")
        http.shutdown()
        http.server_close()


if __name__ == "__main__":
    main()

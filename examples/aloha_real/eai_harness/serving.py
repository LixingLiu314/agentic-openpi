"""Opt-in WebSocket endpoint for the native AgileX GUI. Never opens a robot connection."""

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import threading
from types import SimpleNamespace

from openpi_client import msgpack_numpy
from websockets.asyncio.server import serve

from .agent import configured_agent
from .harness import Harness, SessionEnded
from .memory import Memory
from .tools import NativeTools
from .scene import SceneConfig, SceneObserver
from .action_postprocess import VERSION as ACTION_POSTPROCESS_VERSION

PROTOCOL = "eai_harness_v2"


class Endpoint:
    def __init__(
        self, tools, agent, memory, *, mode="live", verify_every=4, max_chunks=64, max_total_chunks=192,
        trial_skill=None, fixed_modes=None, scene_config=None
    ):
        self.tools, self.agent, self.memory = tools, agent, memory
        self.scene_config = scene_config or SceneConfig()
        self.settings = dict(
            mode=mode,
            verify_every=verify_every,
            max_chunks=max_chunks,
            max_total_chunks=max_total_chunks,
            trial_skill=trial_skill,
            fixed_modes=fixed_modes,
        )
        self.lock = threading.Lock()
        self.active = False

    async def connection(self, socket):
        if self.active:
            await socket.close(code=1013, reason="Robot session already connected")
            return
        self.active = True
        try:
            await self._serve_client(socket)
        finally:
            self.active = False

    async def _serve_client(self, socket):
        pack = msgpack_numpy.Packer().pack
        await socket.send(
            pack({"inference_pipeline": PROTOCOL, "action_horizon": 50, "action_dim": 14, "reset_pose": None,
                  "decision_owner": "main", "action_postprocess_version": ACTION_POSTPROCESS_VERSION,
                  "scene_config": asdict(self.scene_config), "budgets": self.settings})
        )
        session = None
        session_id = None
        previous_sequence = 0
        try:
            async for raw in socket:
                obs = msgpack_numpy.unpackb(raw)
                if obs.pop("protocol", None) != PROTOCOL:
                    raise ValueError("Use the EAI harness GUI mode")
                key = obs.pop("session")
                seq = obs.pop("sequence")
                execution_mode = obs.pop("execution_mode")
                if execution_mode not in ("live", "shadow"):
                    raise ValueError("Missing GUI execution mode")
                if not isinstance(key, str) or len(key) != 32:
                    raise ValueError("Invalid session key")
                if set(obs) != {"images", "state", "prompt", "foreact_image", "execution_evidence"}:
                    raise ValueError("Require current observations, task and v2 execution evidence")
                if not isinstance(obs["execution_evidence"], dict):
                    raise ValueError("Execution evidence must be an object")
                if key != session_id:
                    if seq != 1:
                        raise ValueError("Restart the GUI attempt after reconnect")
                    if session and not session.finished:
                        session.stop("Client started a new session")
                    session = Harness(self.agent, self.tools, self.memory, observer=SceneObserver(self.scene_config),
                                      **{**self.settings, "mode": execution_mode})
                    native = getattr(self.tools, "native", None)
                    session.log(
                        "identity",
                        dict(
                            models=native.metadata if native else {},
                            agent=getattr(self.agent, "model", None),
                            fixed_modes=session.fixed_modes,
                            scene_config=asdict(self.scene_config), action_postprocess=ACTION_POSTPROCESS_VERSION,
                        ),
                    )
                    session_id, previous_sequence = key, 0
                if execution_mode != session.mode:
                    raise ValueError("Execution mode changed in the current session")
                if seq != previous_sequence + 1:
                    raise ValueError("Out-of-order request")
                previous_sequence = seq

                def predict():
                    with self.lock:
                        return session.infer(obs)

                try:
                    result = await asyncio.to_thread(predict)
                except SessionEnded as exc:
                    await socket.send(
                        pack(
                            dict(
                                protocol=PROTOCOL,
                                session=key,
                                sequence=seq,
                                stop=str(exc),
                                finished=session.planner_finished,
                            )
                        )
                    )
                    continue
                except Exception as exc:
                    reason = f"Harness inference failed ({type(exc).__name__})"
                    session.stop(reason)
                    await socket.send(pack(dict(protocol=PROTOCOL, session=key, sequence=seq, stop=reason)))
                    raise
                if result.get("resample"):
                    await socket.send(pack(dict(protocol=PROTOCOL, session=key, sequence=seq,
                                                resample=True, reason=result.get("reason"), wait_seconds=result.get("wait_seconds", 0))))
                    continue
                condition = dict(
                    subtask=session.hints.get("subtask", ""),
                    traj_cot=session.hints.get("traj", ""),
                    subgoal_images={"cam_high": session.hints["subgoal"]} if "subgoal" in session.hints else {},
                )
                await socket.send(
                    pack(
                        dict(
                            actions=result["actions"],
                            protocol=PROTOCOL,
                            session=key,
                            sequence=seq,
                            attempt=session.attempt,
                            selected=session.selected,
                            conditioning=condition,
                            hint_revision=session.hint_revision,
                            events=session.event_history[-8:],
                            task_state=session.ledger,
                            action_postprocess=result.get("action_postprocess", {}),
                        )
                    )
                )
        finally:
            if session and not session.finished:
                session.stop("Client disconnected")

    async def run(self, host, port):
        async with serve(self.connection, host, port, compression=None, max_size=16 * 1024 * 1024):
            await asyncio.Future()


def load_native(args, action, subtask, traj):
    if args.device == "cuda:0":
        from serve_eai_automatic import create_policy

        native, _ = create_policy(
            SimpleNamespace(
                device=args.device,
                action_checkpoint=action,
                subtask_checkpoint=subtask,
                traj_checkpoint=traj,
                allow_intermediate_traj=False,
                foreact_host=args.foreact_host,
                foreact_port=args.foreact_port,
            )
        )
        return native

    import torch
    from openpi.policies.eai_automatic_policy import AutomaticEAIPolicy, load_action, load_eai_provider
    from serve_eai_automatic import foreact_client

    torch.set_num_threads(4)
    policy = load_action(action, "cpu")
    providers, identities = {}, {}
    for name, target, checkpoint in (("subtask", "subtask", subtask), ("traj", "traj_cot", traj)):
        model, transform, identities[name] = load_eai_provider(checkpoint, target, "cpu")
        providers[name] = model, transform
    identities["subgoal"] = {"service": f"ws://{args.foreact_host}:{args.foreact_port}", "model": "ForeAct"}
    return AutomaticEAIPolicy(
        policy, providers, foreact_client(args.foreact_host, args.foreact_port), identities, "cpu"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--memory", type=Path, required=True)
    p.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    p.add_argument("--port", type=int, default=8004)
    p.add_argument("--foreact-host", default="10.2.152.17")
    p.add_argument("--foreact-port", type=int, default=5118)
    p.add_argument("--verify-every", type=int, default=4, help="Initial interval and fallback in action chunks")
    p.add_argument("--max-chunks", type=int, default=64)
    p.add_argument("--max-total-chunks", type=int, default=192)
    p.add_argument("--scene-config", type=Path, help="JSON fields for SceneConfig; calibrate/review the tabletop ROI")
    p.add_argument(
        "--fixed-modes", nargs="+", choices=("subtask", "traj", "subgoal"), help="Matched fixed-subset control"
    )
    p.add_argument("--trial-skill", type=int, help="Make this candidate available for a validation rollout")
    args = p.parse_args()
    agent = configured_agent()
    ckpt = args.model_root / "checkpoints"
    native = load_native(
        args,
        ckpt / "pi05_aloha_eai_all_cot_dropout/eai_all_cot_dropout_seed42_20261118/5000",
        ckpt / "eai_pali/eai_pali_subtask_seed42_20261118/step_005000",
        ckpt / "eai_pali/eai_pali_traj_seed42_20261118/step_005000",
    )
    endpoint = Endpoint(
        NativeTools(native),
        agent,
        Memory(args.memory),
        verify_every=args.verify_every,
        max_chunks=args.max_chunks,
        max_total_chunks=args.max_total_chunks,
        trial_skill=args.trial_skill,
        fixed_modes=args.fixed_modes,
        scene_config=SceneConfig(**json.loads(args.scene_config.read_text())) if args.scene_config else None,
    )
    asyncio.run(endpoint.run("127.0.0.1", args.port))


if __name__ == "__main__":
    main()

import asyncio
from itertools import combinations
from types import SimpleNamespace
import threading

import numpy as np
import pytest
from openpi_client import msgpack_numpy
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from .agent import CHECK, VERIFY
from .gui_mode import HarnessMode
from .harness import Harness, SessionEnded
from .memory import Memory
from .serving import Endpoint
from .tools import MODES, condition_payload, validate_hint


def observation():
    frame = np.zeros((24, 32, 3), np.uint8)
    return dict(
        prompt='Construct the letters "EAI" using sticks',
        state=np.zeros(14),
        images={k: np.moveaxis(frame, -1, 0) for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
        foreact_image=frame,
    )


class Providers:
    def __init__(self):
        self.calls = []
        self.payloads = []

    def generate(self, key, obs):
        self.calls.append(key)
        return {
            "subtask": "construct letter 'E'",
            "traj": "Left: Go along <loc0001><loc0020>. Right: Go along <loc0010><loc0022>.",
            "subgoal": obs["foreact_image"].copy(),
        }[key]

    def predict(self, obs, hints):
        self.payloads.append(condition_payload(obs, hints))
        return {"actions": np.full((50, 14), 0.2, np.float32)}


class Agent:
    def __init__(self, choices, verdict="uncertain"):
        self.choices = iter(choices)
        self.verdict = verdict
        self.checks = 0
        self.inputs = []
        self.images = []

    def ask(self, prompt, evidence, images):
        self.inputs.append((prompt, evidence))
        self.images.append(images)
        if prompt == CHECK:
            self.checks += 1
            return dict(status="compatible", evidence="Both point to the same stick.")
        if prompt == VERIFY:
            return dict(status=self.verdict, evidence="Current top camera shows the arrangement.")
        choice = next(self.choices)
        return choice(evidence) if callable(choice) else choice


def steps(keys, check=False):
    choices = [
        dict(action="start", goal="construct letter E", modes=keys),
        dict(action="generate", arguments={"modes": keys}),
    ]
    if check:
        choices.append(dict(action="check"))
    choices.append(dict(action="execute"))
    return choices


@pytest.mark.parametrize("selected", [list(keys) for n in (1, 2, 3) for keys in combinations(MODES, n)])
def test_seven_subsets(tmp_path, selected):
    agent = Agent(steps(selected, check=True))
    tools = Providers()
    h = Harness(agent, tools, Memory(tmp_path), mode="replay")
    assert h.infer(observation())["actions"].shape == (50, 14)
    assert agent.checks == 0 and tools.calls == selected
    assert h.memory.db.execute("SELECT COUNT(*) FROM events WHERE kind='check'").fetchone()[0] == 1
    assert set(tools.payloads[0]) - {"prompt", "state", "images"} == {
        {"subtask": "subtask", "traj": "traj_cot", "subgoal": "subgoal_images"}[k] for k in selected
    }


@pytest.mark.parametrize("mode", ["live", "shadow"])
def test_locked_hints_execute_on_original_observation_without_resampling(tmp_path, mode):
    selected = ["subtask"]
    agent = Agent(steps(selected)[:-1] + [dict(action="refresh", modes=["traj"]), dict(action="execute")])
    model = Providers()
    h = Harness(agent, model, Memory(tmp_path), mode=mode)
    obs = observation()
    if mode == "live":
        from .execution import SENSOR_KEYS
        obs["execution_evidence"] = {"telemetry": {"sensors": {
            k: {"receive_age_s": 0.01, "source_age_s": 0.01} for k in SENSOR_KEYS}}}
    assert h.infer(obs)["actions"].shape == (50, 14)
    assert model.calls == selected and len(model.payloads) == 1
    assert model.payloads[0]["state"] is obs["state"]
    assert h.observations == 1


def test_flat_query_state_alone_is_not_a_hardware_fault_or_success(tmp_path):
    h = Harness(Agent(steps(["traj"])), Providers(), Memory(tmp_path), mode="replay", verify_every=8)
    for _ in range(3):
        assert h.infer(observation())["actions"].shape == (50, 14)
    assert not h.finished
    assert h.memory.db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0] == 0
    h.stop("test done")

def test_memory_isolation_and_skill_validation(tmp_path):
    mem = Memory(tmp_path)
    mem.outcome("r1", "a1", "EAI", "E", "replay", ["traj"], "succeeded", "evidence")
    sid = mem.propose("a1", "Inspect the chosen waypoint", ["check"])
    assert mem.recall("EAI", "E", "live", "r2") == []
    assert mem.recall("EAI", "E", "replay", "r1") == []
    assert not mem.skills("EAI", "E")
    with pytest.raises(ValueError):
        mem.validate(sid, "a1")
    mem.outcome("r2", "a2", "EAI", "E", "live", ["traj"], "succeeded", "reviewed camera")
    with pytest.raises(ValueError):
        mem.validate(sid, "a2")
    mem.event("r2", "a2", "skill_trial", {"id": sid})
    mem.validate(sid, "a2")
    assert mem.skills("EAI", "E")[0]["id"] == sid


def test_gui_transport_and_session_reset(tmp_path):
    async def trial():
        provider = Providers()
        endpoint = Endpoint(provider, Agent(steps(["subtask"])), Memory(tmp_path))
        handler = HarnessMode()
        obs = observation()
        raw = dict(qpos=obs["state"], images={k: np.moveaxis(v, 0, -1) for k, v in obs["images"].items()})
        runtime = SimpleNamespace(_lock=threading.Lock(), task=obs["prompt"])
        async with serve(endpoint.connection, "127.0.0.1", 0, compression=None) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as sock:
                metadata = msgpack_numpy.unpackb(await sock.recv())
                assert metadata["inference_pipeline"] == "eai_harness_v2"
                assert metadata["assessment_policy"] == "main_visual_chunk_checkpoints"
                assert metadata["budgets"]["verify_every"] == 4
                assert "scene_config" not in metadata

                async def exchange():
                    payload = handler.build_obs(raw, runtime)
                    await sock.send(msgpack_numpy.Packer().pack(payload))
                    return payload, msgpack_numpy.unpackb(await sock.recv())

                payload, result = await exchange()
                assert "resample" not in result and len(provider.payloads) == 1
                handler.apply_result(result, payload, runtime)
                assert runtime.last_subtask_label == "construct letter 'E'"
                handler.reset()
                with pytest.raises(RuntimeError):
                    handler.apply_result(result, payload, runtime)

    asyncio.run(trial())


def test_invalid_trajectory():
    with pytest.raises(ValueError):
        validate_hint("traj", "Left: <loc9999><loc0000> Right: <loc0000><loc0000>")


def test_live_transport_fault_stops_without_main_agent_or_policy_retry(tmp_path):
    h = Harness(Agent([]), Providers(), Memory(tmp_path), mode="live", verify_every=8)
    obs = observation()
    obs["execution_evidence"] = {"telemetry": {"transport": {"failure": "CAN transmit stopped"}}}
    with pytest.raises(SessionEnded, match="TRANSPORT_FAULT"):
        h.infer(obs)
    assert h.finished and not h.tools.payloads and not h.agent.inputs
    assert h.memory.db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0] == 0

def test_two_goal_wordings_recall_same_letter(tmp_path):
    mem = Memory(tmp_path)
    h = Harness(Agent([]), Providers(), mem, mode="replay")
    obs = observation()
    h.task = obs["prompt"]
    h.start("Assemble a capital E on the left", ["traj"], obs, letter="E")
    h.close_attempt("succeeded", "visible arrangement")
    assert mem.recall(h.task, "letter E", "replay", "different")[0]["goal"] == "letter E"


def test_unconfirmed_task_completion_returns_to_planner(tmp_path):
    agent = Agent([dict(action="finish", outcome="succeeded"), *steps(["subtask"])], verdict="uncertain")
    h = Harness(agent, Providers(), Memory(tmp_path), mode="replay")
    assert h.infer(observation())["actions"].shape == (50, 14)
    assert not h.finished
    assert h.memory.db.execute("SELECT COUNT(*) FROM events WHERE kind='task_outcome'").fetchone()[0] == 0


def test_foreact_disconnect_allows_next_generate_to_reconnect():
    from unittest.mock import Mock
    from .tools import NativeTools

    client = Mock()
    frame = observation()["foreact_image"]
    client.predict_subgoal.side_effect = [ConnectionResetError(), frame]
    tools = NativeTools(SimpleNamespace(foreact=client))
    with pytest.raises(RuntimeError, match="reconnect"):
        tools.generate("subgoal", observation())
    client.close.assert_called_once()
    assert np.array_equal(tools.generate("subgoal", observation()), frame)


def test_workstation_bridge_accepts_each_role_and_only_its_model():
    from .agent import PLANNER, REVIEW
    from .astra_bridge import unpack

    for role in (PLANNER, VERIFY, CHECK, REVIEW):
        body = {
            "model": "astra",
            "messages": [
                {"role": "system", "content": role + " Return a single JSON object."},
                {"role": "user", "content": [{"type": "text", "text": "{}"}]},
            ],
        }
        assert unpack(body, "astra") == (role, {}, {})
        with pytest.raises(ValueError):
            unpack(body, "other")


def test_matched_control_locks_subset_and_uses_same_tools(tmp_path):
    tools = Providers()
    agent = Agent([dict(action="start", letter="E", goal="E", modes=["subgoal"]), *steps(["traj"])])
    h = Harness(agent, tools, Memory(tmp_path), mode="replay", fixed_modes=["traj"])
    assert h.infer(observation())["actions"].shape == (50, 14)
    assert tools.calls == ["traj"]
    assert h.selected == ["traj"]


@pytest.mark.parametrize("keys", [["subtask", "traj"], list(MODES)])
def test_multiple_modalities_do_not_force_check(tmp_path, keys):
    agent = Agent(steps(keys))
    h = Harness(agent, Providers(), Memory(tmp_path), mode="replay")
    assert h.infer(observation())["actions"].shape == (50, 14)
    assert not agent.checks


def test_condition_inspection_is_evidence_for_main_not_another_model_call(tmp_path):
    from .agent import PLANNER
    agent = Agent(steps(["subgoal"], check=True))
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow")
    h.infer(observation())
    import json
    result = json.loads(h.memory.db.execute("SELECT data FROM events WHERE kind='check'").fetchone()[0])
    assert result["status"] == "requires_main_assessment" and result["formats_valid"]
    assert agent.checks == 0
    assert all(prompt == PLANNER for prompt, _ in agent.inputs)

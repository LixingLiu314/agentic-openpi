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

    def ask(self, prompt, evidence, images):
        if prompt == CHECK:
            self.checks += 1
            return dict(status="compatible", evidence="Both point to the same stick.")
        if prompt == VERIFY:
            return dict(status=self.verdict, evidence="Current top camera shows the arrangement.")
        return next(self.choices)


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
    assert agent.checks == 1 and tools.calls == selected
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
    assert h.infer(obs)["actions"].shape == (50, 14)
    assert model.calls == selected and len(model.payloads) == 1
    assert model.payloads[0]["state"] is obs["state"]
    assert h.observations == 1


def test_flat_feedback_suspicion_is_not_success(tmp_path):
    h = Harness(
        Agent(steps(["traj"]) + [dict(action="finish")]), Providers(), Memory(tmp_path), mode="replay", verify_every=8
    )
    obs = observation()
    h.infer(obs)
    h.infer(obs)
    with pytest.raises(SessionEnded):
        h.infer(obs)
    assert h.memory.db.execute("SELECT COUNT(*) FROM events WHERE kind='monitor'").fetchone()[0] == 1
    assert h.memory.db.execute("SELECT status FROM outcomes").fetchone()[0] == "interrupted"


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
                assert metadata["inference_pipeline"] == "eai_harness_v1"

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


def test_live_transport_suspicion_stops_without_policy_retry(tmp_path):
    h = Harness(Agent(steps(["subtask"])), Providers(), Memory(tmp_path), mode="live", verify_every=8)
    obs = observation()
    h.infer(obs)
    h.infer(obs)
    with pytest.raises(SessionEnded, match="transport"):
        h.infer(obs)
    assert h.finished
    assert h.memory.db.execute("SELECT status FROM outcomes").fetchone()[0] == "interrupted"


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


class ScheduledAgent(Agent):
    def __init__(self, replies):
        super().__init__(steps(["traj"]))
        self.replies = iter(replies)
        self.check_started = threading.Event()
        self.release = threading.Event()
        self.inputs = []

    def ask(self, prompt, evidence, images):
        if prompt != VERIFY:
            return super().ask(prompt, evidence, images)
        self.inputs.append((evidence, images))
        self.check_started.set()
        assert self.release.wait(5)
        return next(self.replies)


def progressing(interval):
    return dict(
        status="progressing",
        evidence="Still carrying the stick.",
        next_check_in_chunks=interval,
        schedule_reason="Prior nearby trials first show a settled stroke later.",
    )


def test_background_schedule_uses_frozen_snapshot_and_history(tmp_path):
    mem = Memory(tmp_path)
    task = observation()["prompt"]
    mem.outcome("prior", "sample", task, "letter E", "shadow", ["traj"], "succeeded", "E settled")
    mem.event("prior", "sample", "verify", dict(status="progressing", next_check_in_chunks=3))
    agent = ScheduledAgent([progressing(3), progressing(2)])
    h = Harness(agent, Providers(), mem, mode="shadow", verify_every=2)
    obs = observation()

    def advance(n):
        obs["state"][:] = n * 0.02
        return h.infer(obs)

    try:
        for n in range(3):
            assert advance(n)["actions"].shape == (50, 14)
        assert agent.check_started.wait(1) and not h.verification.done()
        assert h.chunks == 3  # A further chunk was issued while the worker was blocked.
        obs["foreact_image"][:] = 255
        context, frames = agent.inputs[0]
        assert frames["current cam_high"].max() == 0
        assert context["observed_chunk"] == 2 and context["memory"][0]["checks"][0]["next_check_in_chunks"] == 3
        agent.release.set()
        h.verification.result(timeout=2)
        advance(3)
        assert h.next_check == 5 and h.verification is None
        advance(4)
        assert h.verification is None
        advance(5)
        assert h.verify_chunk == 5
    finally:
        agent.release.set()
        h.stop("done")


def test_late_terminal_does_not_close_changed_scene(tmp_path):
    agent = ScheduledAgent([dict(status="succeeded", evidence="E visible at chunk 1"), progressing(4)])
    agent.release.set()
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow", verify_every=1)
    obs = observation()
    h.infer(obs)
    obs["state"][:] = 0.02
    h.infer(obs)
    h.verification.result(timeout=2)
    attempt = h.attempt
    obs["state"][:] = 0.04
    h.infer(obs)
    assert h.attempt == attempt and h.chunks == 3
    assert [ctx["observed_chunk"] for ctx, _ in agent.inputs] == [1, 2]
    assert h.memory.db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0] == 0
    h.stop("done")


@pytest.mark.parametrize("change", ["stop", "retry", "refresh"])
def test_retired_background_result_cannot_change_attempt_or_write_memory(tmp_path, change):
    agent = ScheduledAgent([dict(status="failed", evidence="obsolete frame")])
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow", verify_every=1)
    obs = observation()
    try:
        h.infer(obs)
        h.infer(obs)
        future = h.verification
        assert agent.check_started.wait(1)
        if change == "stop":
            h.stop("operator stop")
        elif change == "retry":
            h.close_attempt("abandoned", "retry")
            h.start("construct letter A", ["subtask"], obs, letter="A")
        else:
            h.generate(["traj"], obs)
        agent.release.set()
        future.result(timeout=2)
        assert h.verification is None
        assert h.memory.db.execute("SELECT COUNT(*) FROM events WHERE kind='verify'").fetchone()[0] == 0
    finally:
        agent.release.set()
        if not h.finished:
            h.stop("done")


@pytest.mark.parametrize("interval,expected", [(False, 2), (0, 2), (None, 2), (50, 3), (1, 1)])
def test_schedule_bounds_and_missing_history(tmp_path, interval, expected):
    agent = ScheduledAgent([progressing(interval)])
    agent.release.set()
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow", verify_every=2, max_chunks=5)
    obs = observation()
    for n in range(3):
        obs["state"][:] = 0.02 * n
        h.infer(obs)
    h.verification.result(timeout=2)
    verdict = h.take_verification()
    assert verdict["next_check_in_chunks"] == expected
    assert h.next_check == 2 + expected
    h.stop("done")


def test_budget_stops_actions_even_if_verifier_unavailable(tmp_path):
    agent = ScheduledAgent([])  # the worker reports the model exception as uncertain
    agent.release.set()
    agent.choices = iter(steps(["traj"]) + [dict(action="finish", reason="budget spent")])
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow", verify_every=1, max_chunks=1)
    obs = observation()
    h.infer(obs)
    with pytest.raises(SessionEnded):
        h.infer(obs)
    assert len(h.tools.payloads) == 1
    assert h.memory.db.execute("SELECT status FROM outcomes").fetchone()[0] == "timeout"


@pytest.mark.parametrize("keys", [["subtask", "traj"], list(MODES)])
def test_multiple_modalities_do_not_force_check(tmp_path, keys):
    agent = Agent(steps(keys))
    h = Harness(agent, Providers(), Memory(tmp_path), mode="replay")
    assert h.infer(observation())["actions"].shape == (50, 14)
    assert not agent.checks


@pytest.mark.parametrize(
    "quality,expected",
    [
        (dict(next_step="useful", sticks="preserved", strokes="none_visible"), "compatible"),
        (dict(next_step="useful", sticks="unexplained_change", strokes="preserved"), "conflict"),
        (dict(next_step="useful", sticks="preserved", strokes="unexplained_change"), "conflict"),
        (dict(next_step="unhelpful", sticks="preserved", strokes="preserved"), "conflict"),
        (dict(next_step="useful", sticks="uncertain", strokes="preserved"), "uncertain"),
        ({}, "uncertain"),
    ],
)
def test_subgoal_only_quality_is_grounded_and_stored(tmp_path, quality, expected):
    class Checker(Agent):
        def ask(self, prompt, evidence, images):
            if prompt == CHECK:
                assert {"generated visual subgoal", "attempt start cam_high", "current cam_high"} <= images.keys()
                assert "generation cam_high at observation 1" in images
                return dict(status="compatible", evidence="Compared the visible sticks.", subgoal=quality)
            return super().ask(prompt, evidence, images)

    h = Harness(Checker(steps(["subgoal"], check=True)), Providers(), Memory(tmp_path), mode="shadow")
    h.infer(observation())
    import json

    result = json.loads(h.memory.db.execute("SELECT data FROM events WHERE kind='check'").fetchone()[0])
    assert result["status"] == expected and set(result["subgoal"]) == {"next_step", "sticks", "strokes"}

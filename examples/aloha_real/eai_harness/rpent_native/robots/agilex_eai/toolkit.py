"""Native RPent Toolkit: three reasoning generators and one VLA actuator."""

import io
from pathlib import Path
from typing import Literal

from PIL import Image

from rpent.session import EnvState
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import Toolkit

from .client import EaiClient
from examples.aloha_real.eai_harness.rpent_native.experience import ReasoningExperience

Mode = Literal["subtask", "traj", "subgoal"]


class AgilexEaiToolkit(Toolkit):
    def __init__(
        self,
        *,
        client: EaiClient,
        output_dir: Path,
        dashboard_events,
        memory,
        experience_mode="learn",
    ):
        self.client = client
        self.experience = ReasoningExperience(memory.root, mode=experience_mode)
        self._experience_scope = None
        self._delivered_version = None
        self._delivered_review_id = None
        self._closed = False
        super().__init__(
            dashboard_events=dashboard_events, state=EnvState(output_dir), memory=memory
        )
        for declaration in (
            self.observe,
            self.reasoning_history,
            self.start_attempt,
            self.reason_semantic,
            self.reason_spatial,
            self.reason_visual,
            self.review_reasoning,
            self.execute_unified_vla,
            self.retry,
            self.complete_letter,
        ):
            self.add_tool(declaration)
        self.add_tool(self.finish, replace=True)
        # The GUI already owns connection/reset; a state query never moves it.
        self.get_env_state(command={"action": "initial_observation"}, result={}, elapsed_s=0)

    @staticmethod
    def _result(payload):
        data = {
            key: value for key, value in payload.items() if key not in ("images", "recent_outcomes")
        }
        if data.get("reasoning_review") is not None:
            review = dict(data["reasoning_review"])
            review["evidence"] = {key: value[:200] for key, value in review["evidence"].items()}
            review["evidence_truncated"] = any(
                len(value) > 200 for value in data["reasoning_review"]["evidence"].values()
            )
            data["reasoning_review"] = (
                review  # Full evidence remains in the bridge/StepRecord audit.
            )
        evidence = dict(data.get("execution_evidence", {}))
        if "samples" in evidence:
            evidence["samples"] = evidence["samples"][-3:]
        data["execution_evidence"] = evidence
        data["attached_images_in_order"] = list(payload["images"])
        images = []
        for array in payload["images"].values():
            stream = io.BytesIO()
            image = Image.fromarray(array)
            image.thumbnail((640, 480))
            image.save(stream, format="PNG")
            images.append(stream.getvalue())
        return ToolResult(data=data, images=images)

    def _invoke(self, method, **params):
        self.raise_if_cancelled()
        payload = self.client.call(method, **params)
        # RPent captures cameras and the review bundle after each tool. Only a partial
        # visual-generation result needs its own image; complete bundles are captured once.
        payload["images"] = {
            key: value
            for key, value in payload["images"].items()
            if key == "generated visual condition" and payload.get("reasoning_review") is None
        }
        return self._result(payload)

    @tool(uncertain_on_error=False)
    def observe(self) -> ToolResult:
        """Get fresh camera images without sending any robot action."""
        return self._invoke("observe")

    @tool(readonly=True, uncertain_on_error=False)
    def reasoning_history(self) -> ToolResult:
        """Read current scoped combination statistics and prior outcome evidence without motion."""
        report = self.experience.report(self._experience_scope)
        self._delivered_version = report["version"]
        return ToolResult(data={"reasoning_experience": report}, images=[])

    @tool(uncertain_on_error=False)
    def start_attempt(
        self,
        letter: Literal["E", "A", "I"],
        modes: list[Mode],
        goal: str,
        experience_version: str = "",
        selection_reason: str = "",
    ) -> ToolResult:
        """Start a letter-level attempt and lock a nonempty reasoning subset.

        Args:
            letter: Active letter E, A or I.
            modes: Distinct members of subtask, traj and subgoal.
            goal: Visible letter-level objective using the trained hint contracts.
            experience_version: Version from the latest reasoning_experience report; read it before choosing.
            selection_reason: Brief choice basis using current images and the relevant historical evidence or its absence.
        """
        current = self.experience.report(self._experience_scope)["version"]
        if (
            not experience_version
            or experience_version != self._delivered_version
            or experience_version != current
        ):
            return ToolResult(
                data={
                    "error": "Inspect reasoning_experience from observe/reasoning_history, then supply its current experience_version"
                }
            )
        if not selection_reason.strip():
            return ToolResult(
                data={
                    "error": "Provide a brief selection_reason grounded in the current scene and available history"
                }
            )
        return self._invoke(
            "start_attempt",
            letter=letter,
            modes=modes,
            goal=goal,
            experience_version=experience_version,
            selection_reason=selection_reason,
        )

    @tool(uncertain_on_error=False)
    def reason_semantic(self) -> ToolResult:
        """Generate/refresh the semantic PaliGemma condition; return its ID and text."""
        return self._invoke("generate", kind="subtask")

    @tool(uncertain_on_error=False)
    def reason_spatial(self) -> ToolResult:
        """Generate/refresh PaliGemma dual-arm trajectory conditioning; return its ID and text."""
        return self._invoke("generate", kind="traj")

    @tool(uncertain_on_error=False)
    def reason_visual(self) -> ToolResult:
        """Generate/refresh the configured FLUX visual condition; return its ID and image."""
        return self._invoke("generate", kind="subgoal")

    @tool(uncertain_on_error=False)
    def review_reasoning(
        self,
        review_id: str,
        condition_ids: list[str],
        observed_frame: str,
        verdict: Literal["consistent", "conflict", "uncertain"],
        evidence: dict[str, str],
    ) -> ToolResult:
        """Submit your visual consistency assessment of the current selected conditioning.

        Args:
            review_id: ID from the reasoning_review bundle delivered with the last generation or observe.
            condition_ids: Exact complete set of current selected condition IDs.
            observed_frame: Exact observed_frame from that review bundle.
            verdict: consistent allows execution; conflict or uncertain blocks it.
            evidence: Nonempty entries for scene and each selected mode; also cross_modal for multiple modes. Explain visible alignment or conflicts, not merely format validity. At most 1600 characters per entry.
        """
        if review_id != self._delivered_review_id:
            return ToolResult(
                data={
                    "error": "Inspect the current reasoning_review images before supplying its review_id"
                }
            )
        return self._invoke(
            "review_reasoning",
            review_id=review_id,
            condition_ids=condition_ids,
            observed_frame=observed_frame,
            verdict=verdict,
            evidence=evidence,
        )

    @tool
    def execute_unified_vla(
        self, condition_ids: list[str], chunks: int | None = None
    ) -> ToolResult:
        """Execute Unified VLA, observing again between native action chunks.

        Args:
            condition_ids: Current IDs matching the whole locked modality subset, already assessed consistent with review_reasoning.
            chunks: Next inspection interval; omitted uses the initial default of 4, or operator override.
        """
        return self._invoke("execute", condition_ids=condition_ids, chunks=chunks)

    @tool(uncertain_on_error=False)
    def retry(
        self,
        observed_frame: str,
        evidence: str,
        failed: bool = False,
        failure_kind: Literal[
            "unknown",
            "grasp_miss",
            "placement_error",
            "no_progress",
            "wrong_target",
            "other_semantic",
            "condition_conflict",
            "transport",
            "sensor",
            "budget",
        ] = "unknown",
    ) -> ToolResult:
        """Close the current attempt based on real visual evidence, then allow a new subset.

        Args:
            observed_frame: Exact current frame ID.
            evidence: Visible reason to retry; counts or joint movement alone do not prove failure.
            failed: Record an evidenced semantic failure; otherwise abandon the attempt.
            failure_kind: Classify the visible cause. Hardware, budget, unknown and unexecuted attempts receive no combination success/failure credit.
        """
        return self._invoke(
            "retry",
            observed_frame=observed_frame,
            evidence=evidence,
            failed=failed,
            failure_kind=failure_kind,
        )

    @tool(uncertain_on_error=False)
    def complete_letter(
        self, observed_frame: str, evidence: str, confirm: bool = False
    ) -> ToolResult:
        """Visually confirm the active letter on two fresh frames without intervening actions.

        Args:
            observed_frame: Exact current frame ID.
            evidence: Visible letter structure and release evidence.
            confirm: True only after inspecting the newly requested confirmation image.
        """
        return self._invoke(
            "complete_letter", observed_frame=observed_frame, evidence=evidence, confirm=confirm
        )

    @tool(uncertain_on_error=False)
    def finish(
        self,
        status: Literal["success", "failure", "stuck"],
        summary: str,
        observed_frame: str = "",
        evidence: str = "",
        letters: dict[str, str] | None = None,
        confirm: bool = False,
    ) -> ToolResult:
        """End planning; success needs current-frame E/A/I evidence and fresh-frame confirmation.

        Args:
            status: Agent-assessed outcome; not independently measured task success.
            summary: Factual reason to end planning.
            observed_frame: Exact current frame ID for a success claim.
            evidence: Visible overall arrangement and release evidence for success.
            letters: Separate evidence strings for E, A and I for success.
            confirm: True only after inspecting the fresh confirmation image.
        """
        return self._invoke(
            "finish",
            status=status,
            summary=summary,
            observed_frame=observed_frame,
            evidence=evidence,
            letters=letters,
            confirm=confirm,
        )

    def get_env_state(self, *, command, result, elapsed_s):
        payload = self.client.call("snapshot")
        self._experience_scope = self.experience.scope(payload)
        self.experience.ingest(self._experience_scope, payload["recent_outcomes"])
        report = self.experience.report(self._experience_scope)
        metadata = {
            key: value for key, value in payload.items() if key not in ("images", "recent_outcomes")
        }
        metadata["reasoning_experience"] = report
        if command.get("action") != "initial_observation":
            self._delivered_version = report["version"]
        # Agent completion is never fabricated as environment/operator ground truth.
        with self.state.record_step(
            state=metadata, terminated=False, command=command, result=result, elapsed_s=elapsed_s
        ):
            for index, array in enumerate(payload["images"].values()):
                self.state.save(f"camera_{index}.png", array)
        response = self._result(payload)
        response.data["reasoning_experience"] = report
        observation_labels = response.data["attached_images_in_order"]
        response.data.update(result)
        response.data["attached_images_in_order"] = (
            result.get("attached_images_in_order", []) + observation_labels
        )
        review = response.data.get("reasoning_review")
        self._delivered_review_id = review["review_id"] if review is not None else None
        return response

    def cancel_active_and_wait(self):
        try:
            payload = self.client.abort()
            if payload is not None:
                self.experience.ingest(self.experience.scope(payload), payload["recent_outcomes"])
        finally:
            super().cancel_active_and_wait()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            payload = self.client.abort()
            if payload is not None:
                self.experience.ingest(self.experience.scope(payload), payload["recent_outcomes"])
        finally:
            try:
                super().close()
            finally:
                self.experience.close()

"""Image-conditioned Astra requests. Select the actual deployment with environment variables."""

import base64
import io
import json
import os
from urllib.request import Request, urlopen

from PIL import Image
from .tools import rgb


class Astra:
    def __init__(self, url=None, model=None):
        self.url = url or os.environ["ASTRA_CHAT_URL"]
        self.model = model or os.environ["ASTRA_MODEL"]

    def ask(self, instruction, evidence, images):
        content = [{"type": "text", "text": json.dumps(evidence, ensure_ascii=False)}]
        for label, image in images.items():
            buf = io.BytesIO()
            thumb = Image.fromarray(rgb(image))
            thumb.thumbnail((640, 480))
            thumb.save(buf, format="JPEG", quality=88)
            data = base64.b64encode(buf.getvalue()).decode()
            content += [
                {"type": "text", "text": label},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}},
            ]
        body = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": instruction + " Return a single JSON object."},
                {"role": "user", "content": content},
            ],
        )
        headers = {"Content-Type": "application/json"}
        if os.getenv("ASTRA_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["ASTRA_API_KEY"]
        req = Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urlopen(req, timeout=160) as response:
            answer = json.load(response)["choices"][0]["message"]["content"]
        value = json.loads(answer)
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object from Astra")
        return value


PLANNER = """You are the sole main-agent decision owner for the EAI task: plan, assess progress, recover and finish.
Assess progress, completion and the need to retry directly from the current real camera images, the previous main-agent assessment image
and the attempt-start image. No geometric letter detector, SAM, automatic no-progress detector or independent monitor agent is present.
Maintain E's spine/top/middle/bottom, A's two slants/crossbar and I's stem. Protect established strokes while repairing a missing one.
Use the explicit completed_letters, events, execution evidence and recent history. Occlusion and missing telemetry mean unknown.
Recheck previously completed letters visually; completed_letters records past confirmations, not a guarantee that nothing moved.
Opening/closing a gripper, publishing a target, a generated future image and joint motion do not prove grasp, placement or task success.
Do not treat a missing optional modality as an error. Keep the original global prompt and trained native hint formats.
Choose tools to carry out the EAI task using the current observation and recorded evidence.
Use a flat JSON object with action, goal, modes, id or reason as appropriate. start takes letter (E, A or I), goal (an observable letter-level objective)
and modes (one or more of subtask, traj, subgoal). The modes stay fixed for this attempt.
generate and refresh take modes, a subset of the locked modes. check inspects current hints against
the scene and against each other. execute returns a bounded native action chunk when all hints exist.
retry closes this attempt and permits another selection. Only an explicit outcome=failed with current observed_frame and evidence records a semantic failure; otherwise it is abandoned.
complete declares the active letter complete, with evidence and observed_frame exactly equal to current_frame.
finish ends the session; outcome=succeeded needs evidence, observed_frame, and letters={E: visible evidence,A: visible evidence,I: visible evidence}.
Both completion actions first request a new camera observation with no further actions; when completion_pending is present,
reinspect the NEW frame and set confirm=true only if the arrangement still holds. Otherwise observe, retry or execute.
observe requests another observation without issuing an action. Routine assessments occur after executed action chunks, initially every four
(or checkpoint.initial_interval_chunks configured by the operator). Opening/closing a gripper and image changes during ordinary execution
do not automatically request an assessment. At each checkpoint compare the real images and include assessment={status: progressing/stalled/uncertain,
evidence: visible observations} with your continuation/retry decision. No extra checker call is needed.
execute may set next_check_in_chunks to a positive integer for the NEXT assessment; invalid or omitted values use the configured initial
interval, and the runtime caps the interval at the remaining attempt budget. Check sooner when completion or failure needs inspection;
allow more chunks when continued execution is justified. Execution faults stop locally; hint-goal contract conflicts require correction.
check returns source images, hint text and format facts for YOUR assessment; there is no independent checker/verifier agent.
Reconsider hints after object displacement, failed manipulation or goal conflict. Semantic labels must match the chosen E/A/I goal.
skill takes a listed numeric id. You may choose any legal tools. Past successes are evidence for the
chosen combination only. If repeated generation returns identical evidence, decide whether to execute, retry with another subset, or finish. Never infer success from the number of calls or joint motion alone."""
# Legacy offline bridge prompts. Runtime Harness invokes PLANNER only.
CHECK = """Inspect generated conditioning for this attempt. Use the named observation images,
generation frames, generated subgoal and trajectory overlay when available. Check target identity,
freshness relative to the current scene, and compatibility of present modalities. Trajectory points are gripper paths.
Judge the supplied modalities only. An absent optional trajectory or semantic label is expected.
For a generated subgoal, compare the source, attempt start and current top camera to the proposed short-horizon
future. Could it guide the next manipulation step? Look for unexplained missing, added or duplicated black sticks
and established letter strokes erased, moved or deformed without a plausible manipulation. Allow intended moves,
partial letters and plausible gripper occlusion. Mark ambiguous visibility uncertain.
Include a subgoal object with next_step (useful/unhelpful/uncertain), sticks (preserved/unexplained_change/uncertain),
strokes (preserved/none_visible/unexplained_change/uncertain). Describe the specific pictured change or lack of change that supports your next-step judgment. Report overall status
compatible/conflict/uncertain and a short evidence string describing what is visible."""
VERIFY = """Compare the named before and after real observations against the active subtask goal.
Report status progressing/stalled/succeeded/failed/uncertain and a short evidence string.
Success requires visible evidence of the requested letter arrangement. Motion alone cannot prove
progress. Report uncertain when the observation does not distinguish the outcomes.
For scope=subtask, use observed progress, recent checks and the retrieved memory of similar attempts to choose
next_check_in_chunks, a positive integer number of action chunks after the snapshot that you inspected.
Check sooner near release, completion or ambiguity; allow longer intervals during sustained transport if supported.
Include schedule_reason explaining your choice from the evidence. For a final task verdict only status and evidence are needed."""


REVIEW = (
    "Review the observed attempt. Propose a reusable check/refresh recipe only when the "
    "record supports it. Return name, ops (up to three check/refresh steps), reason and limitations, or "
    "ops=[] to abstain. Avoid claims about untried combinations."
)


def configured_agent():
    if os.environ.get("ASTRA_TRANSPORT") == "codex":
        from .astra_cli import CodexAstra

        return CodexAstra(os.environ["ASTRA_MODEL"])
    return Astra()

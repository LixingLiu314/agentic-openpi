# AgileX EAI on native RPent

Native RPent now owns planning, tool schemas, dispatch, tool budgets, transcripts and memory access. The robot extension exports a native `RobotSpec` and `Toolkit`; `rpent_native.entry` adds the external robot package to discovery and calls the unmodified `rpent.cli.main.main`. RPent is pinned to `a8f336fc8b798be28f6216c9d51466dd5a8e6ed8`. The entry point checks the installed VCS revision (or the clean editable checkout) before starting.

The existing ROS/Qt GUI owns robot transport, reset, calibrated gripper units, action horizon and CAN checks. A model-side bridge joins that observation/action handshake to RPent's tools. It loads the existing generators and Unified VLA; it never starts a planner or publishes ROS commands. RPent runs in a separate Python 3.10-3.12 environment, leaving the model environment and Python 3.8 ROS environment separate.

## Tools and execution

The four model tools are:

| Tool | Contract |
| --- | --- |
| `reason_semantic` | PaliGemma generates a native E/A/I subtask string; returns text, condition ID and source frame. |
| `reason_spatial` | PaliGemma generates native paired location tokens and gripper events for both arms; returns text and condition ID. |
| `reason_visual` | The configured visual generator (current deployment: FLUX) returns an RGB target image and condition ID. The retained client/CLI name `foreact` is a legacy transport name. |
| `execute_unified_vla` | The only motion-producing model tool. Takes current condition IDs and optional `chunks`; queries a fresh observation between native VLA predictions and returns images after the GUI completes the requested windows. |

The remaining robot tools are `observe`, `reasoning_history`, `start_attempt`, `review_reasoning`, `retry`, `complete_letter` and guarded `finish`. RPent supplies its standard memory/file tools. The extension registers no `move_to`, `rotate_wrist`, `release`, direct control arrays, SAM or letter geometry tools. External MCP additions and RPent Dashboard controls are disabled for this integration; the existing evaluation GUI remains the operator interface.

The main agent starts an E/A/I attempt and locks a nonempty subset of `subtask`, `traj`, `subgoal`. Generate one condition for each chosen mode. Generators consume the current observation and original global task in the trained formats. The policy receives only the selected fields. Condition IDs are bound to their GUI session and attempt; refreshing a modality invalidates its previous ID. Changing the subset requires `retry` and a new attempt. Semantic labels conflicting with the active letter cannot execute.

The final selected generation now supplies a `reasoning_review` bundle: all selected condition IDs, their source frames/images, full semantic/spatial text, a PaliGemma trajectory overlay on its own source image, and the FLUX target image when selected. Current real cameras are delivered alongside it. Generators can use different observations; the bundle preserves each source rather than implying they saw one simultaneous frame. The overlay only visualizes native trajectory tokens; it performs no letter detection or geometric success assessment.

Before executing a new set of conditions the main agent calls `review_reasoning(review_id, condition_ids, observed_frame, verdict, evidence)`. Evidence must contain `scene` and every selected mode; multi-mode subsets additionally require `cross_modal`. The agent checks the active letter, relevant sticks/locations, trajectory-to-target alignment and preservation of completed letters. `consistent` permits execution; `conflict` and `uncertain` block it. Format validation alone never approves a bundle. The bridge independently enforces the gate, so direct RPC execution cannot bypass the registered tool's check. These are agent assessments, not independently verified semantic consistency scores.

A submitted verdict is immutable for its review ID. Refreshing any selected condition invalidates the whole approval, including otherwise unchanged modalities. New attempts, explicit `observe`, and detected scene/pose drift during execution admission also require a new review. Use `observe` for a fresh scene/review bundle when visibility is insufficient; refresh a problematic condition or `retry` before changing the subset. A pre-execution condition conflict is not a failed robot rollout: `retry(..., failure_kind="condition_conflict")` receives no combination success/failure credit.

An approval remains reusable at later chunk checkpoints while those conditions remain valid. Normal chunk execution does not invoke another reviewer or regenerate overlays; the main agent still assesses progress at its configured interval. A one-mode subset only needs scene-to-condition alignment, with no assumptions about absent modes. Review verdicts, per-mode evidence, source frames and exact condition IDs are logged. Model-facing evidence is bounded; complete submitted evidence remains in the audit journal and RPent step records.

Omitting `chunks` uses the initial interval, default **4**. The main agent can choose `chunks=2` or `chunks=8` on its next call. The bridge caps execution by the remaining 64-chunk attempt and 192-chunk session budgets. A chunk is one 50-by-14 native prediction; the GUI executes its configured horizon, as before. It is not a single timestep or a fixed number of seconds. Ordinary image/gripper changes do not call the agent during a tool. At the return boundary, current cameras, previous assessment, attempt-start view, task ledger and execution feedback reach the main agent. It alone judges progress, completion and retries.

Each execution first resamples the GUI observation. If the image or pose changed substantially during planning, it returns an error/new observation without releasing actions. Source/receipt freshness, CAN faults and recorded target/feedback faults stop locally, including between chunk boundaries. Publication and a completed GUI window are not motor acknowledgements or contact truth. The baseline's EAI-only right-gripper adapter remains unchanged. Cancellation interrupts a pending multi-chunk tool; stale-session commands cannot reach a new GUI run.

Letter completion and `finish(status="success")` require visible evidence with the exact current frame. The first call returns a new confirmation image without motion. The agent must inspect it and repeat with `confirm=true`. Final live completion additionally checks fresh sensors, measured open grippers and settled joint feedback. Agent-claimed completion is recorded separately: RPent `StepRecord.terminated` remains false because this integration does not expose independent environment/operator success. Measure task SR with the existing evaluation/annotation procedure.

## Installation and startup

Install once into an isolated environment:

```bash
bash scripts/setup_eai_rpent.sh
```

`EAI_RPENT_BOOTSTRAP_PYTHON` selects a Python 3.10-3.12 interpreter; its default is the existing model Python. `EAI_RPENT_VENV` defaults to `.venv-rpent-eai`. Installation uses the official PyPI index because some mirrors lack the native Codex SDK packages; override `EAI_RPENT_INDEX_URL` if needed. No simulator assets or additional model weights are required by the RPent planner environment.

Use separate terminals for the model bridge, existing GUI and native planner:

```bash
# Model environment: bridge only, GUI WebSocket 8004 and local RPent RPC 8005.
bash scripts/start_eai_harness_server.sh

# ROS environment: disconnected GUI; dry-run suppresses reset/action publication.
bash scripts/start_eai_harness_gui.sh --dry_run

# Connect/start the GUI, then start RPent in its own environment.
bash scripts/start_eai_rpent_agent.sh
```

The agent script defaults to native RPent `codex`, model `gpt-6.2-astra`, with the native Codex sandbox set to read-only. Configure the planner host's native Codex login or its supported API credentials first. RPent handles model interaction and tools directly; `ASTRA_CHAT_URL`, the old `astra_bridge`, and the old JSON decision loop are not used by this launch path.

For native RPent's API planner, configure its provider and select it explicitly, for example:

```bash
EAI_RPENT_PLANNER=api EAI_RPENT_MODEL=openai-chat:YOUR_MODEL \
  bash scripts/start_eai_rpent_agent.sh --base-url http://YOUR_MODEL_SERVICE/v1
```

Use that provider's normal environment credentials; never put them in source or command-line arguments. The RPC endpoint accepts loopback addresses only; use an SSH local forward when the RPent planner is on another machine. `--env-endpoint` selects the forwarded endpoint. The server binds loopback and does not stop borrowed model or GUI processes when the planner closes.

The native robot uses persistent local EAI memory at `logs/eai_rpent/memory` across runs. Override `--memory-dir` for a separate experiment corpus. It does not import LIBERO/Franka action recipes. Operator-selected live execution still uses the GUI's existing mode and controls; this integration does not automatically connect, reset or actuate hardware. The baseline on port 8003 remains independent.

Model-side options retain `--check-every` (`--verify-every` alias), `--max-chunks`, `--max-total-chunks`, `--fixed-modes`, `--foreact-host` and `--foreact-port`. `EAI_INFERENCE_DEVICE=cpu` keeps the GPU available for the baseline. Model checkpoints, native condition fields and action postprocessing are unchanged by this framework migration.

## Feedback from previous attempts

`observe` and post-tool camera captures now include `reasoning_experience`; `reasoning_history` rereads it without motion. Before each `start_attempt`, the planner must supply the report's current `experience_version` and a brief `selection_reason`. An unseen or stale version is rejected before starting an attempt. The main agent combines these statistics with current images; the adapter does not force an argmax or change any model weights.

The private SQLite store is `<memory-dir>/_internal/eai_reasoning.sqlite`. After each closed attempt the adapter imports immutable, deduplicated evidence from the bridge's journal. It reports all seven whole combinations independently for each E/A/I letter, including raw success/failure counts, excluded counts and up to three recent examples. The advisory posterior mean is `(successes + 1) / (successes + failures + 2)` from a Beta(1,1) prior. Untried combinations remain unknown; joint-combination results are never attributed to their individual modalities. Selection reasons and the history version are recorded with each attempt.

Only a two-frame-confirmed visual success or an evidenced semantic failure after at least one completed GUI execution window counts. On `retry(failed=true)`, supported failures use `failure_kind=grasp_miss`, `placement_error`, `no_progress`, `wrong_target` or `other_semantic`. Transport/sensor faults, budget exhaustion, condition conflicts, unknown causes, abandoned attempts and zero-execution completion receive no success/failure credit. They remain in the audit evidence. These labels are the main agent's visual assessments, not independently verified task SR or causal comparisons; a real SR evaluation still needs the original annotation procedure.

Scope is the exact original task, GUI execution mode (live/shadow), and model profile. The profile hashes loaded model metadata, the action adapter version and optional model-side `--experience-profile EXPERIMENT_LABEL`. Change that label when replacing weights in-place or changing execution settings that affect comparability. Shadow runs never improve live priors. An automatically derived, agent-read-only summary is published at `global/eai_reasoning_experience.md`; the private database remains authoritative.

For controlled comparisons:

```bash
# Default: read prior attempts and keep learning from newly closed attempts.
bash scripts/start_eai_rpent_agent.sh --experience-mode learn

# Read a fixed startup snapshot of an existing corpus; do not update it.
bash scripts/start_eai_rpent_agent.sh --experience-mode frozen --memory-dir /path/to/eai-corpus

# Supply empty historical statistics and do not persist feedback.
bash scripts/start_eai_rpent_agent.sh --experience-mode off --memory-dir /path/to/empty-control-corpus
```

Use a separate empty memory corpus for `off` so unrelated hand-written/published memory cannot supply historical hints through RPent's standard file tools. Frozen statistics are copied into memory at startup; use an unchanged corpus for its ordinary file notes as well. The model bridge and planner must both run this revision: the local RPC health protocol is now `eai_rpent_bridge_v3`; the existing GUI wire protocol is unchanged. Restart only the dedicated harness bridge/planner when deploying; no baseline restart is needed.

## Validation

Native RPent tests run with real upstream Planner/Toolkit/CLI classes and loopback transports; only the LLM, generators and hardware edges are faked:

```bash
export PYTHONPATH="$PWD:/home/agilex/agentic-openpi/packages/openpi-client/src"
.venv-rpent-eai/bin/python -m pip install pytest
.venv-rpent-eai/bin/python -m pytest -q examples/aloha_real/eai_harness/test_rpent.py \
  examples/aloha_real/eai_harness/test_experience.py

# Existing model-side regressions use the original model environment.
/home/agilex/agentic-openpi/.venv/bin/python -m pytest -q \
  examples/aloha_real/eai_harness/test_harness.py examples/aloha_real/eai_harness/test_events.py

# With conda aloha and ROS/catkin setup sourced, fake hardware only:
python -m unittest examples.aloha_real.eval_gui.harness_mode_test \
  examples.aloha_real.eval_gui.automatic_thinking_test examples.aloha_real.eval_gui.can_transport_test
```

The previous `Harness.infer`/JSON-agent loop and `serving.py` are retained for earlier replay tools and baseline comparisons, not started by the default launch scripts. The bridge reuses their tested attempt bookkeeping, native hint validation, prediction adapter and fresh-frame confirmation helpers with `agent=None`; it never calls `infer` or `ask`. Native tests explicitly fail if the legacy agent is invoked. Old geometric audit artifacts remain historical evidence and are unrelated to this runtime.

2026-12-01 validation: 23 native RPent integration tests, 46 original framework regressions and 26 ROS/GUI fake-I/O tests passed. An additional audit passed 20 distinct saved top-camera images through the native Toolkit and loopback RPC, checked delivered pixels and 4-to-2 chunk scheduling, and made zero real model API calls or robot commands. Reports and the resolved dependency list are under `logs/offline_main_events_rpent_20261201/`. The tested RPent environment is a clean editable checkout of the pinned revision; the setup script installs the same revision as a VCS dependency.

2026-12-01 feedback validation: 27 native RPent integration tests and 25 experience-store tests passed, alongside the 46 original framework and 26 ROS/GUI regressions (124 total). Coverage includes a new independent planner reading a prior run's failed combination and choosing another in a scripted decision model, confirmation-only success credit, stale/unseen history rejection, fault exclusions, restart deduplication, model/task/live-shadow isolation, frozen/off modes and bounded multilingual evidence. Reports are under `logs/offline_main_events_learning_20261201/`. All feedback tests use temporary memory corpora; they do not seed the deployment's history.

2026-12-01 consistency validation: 42 native RPent tests and 25 experience-store tests passed, plus 46 original framework and 26 ROS/GUI regressions (139 total). Coverage includes all seven subsets blocking unreviewed execution, conflict/uncertain verdicts, source/FLUX/overlay delivery, exact-ID/frame/per-mode evidence requirements, refresh/attempt/observe invalidation, scene-drift recovery, approval reuse across 4-to-2 chunk checkpoints and native Planner/CLI dispatch. An additional audit passed 20 distinct saved top-camera images through the native Toolkit/RPC, checked source pixels and overlays, and exercised scripted positive/negative review gates. It used fake generators/VLA/GUI and placeholder wrist images, with zero real model API calls or robot commands. Reports are under `logs/offline_main_events_consistency_20261201/`; scripted verdicts do not measure semantic consistency accuracy.

Offline/scripted tests do not establish real-agent visual accuracy, closed-loop recovery success, robot task SR or live latency. Those require a separately scheduled run with the configured real planner and robot.

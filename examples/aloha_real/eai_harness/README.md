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

The remaining robot tools are `observe`, `start_attempt`, `retry`, `complete_letter` and guarded `finish`. RPent supplies its standard memory/file tools. The extension registers no `move_to`, `rotate_wrist`, `release`, direct control arrays, SAM or letter geometry tools. External MCP additions and RPent Dashboard controls are disabled for this integration; the existing evaluation GUI remains the operator interface.

The main agent starts an E/A/I attempt and locks a nonempty subset of `subtask`, `traj`, `subgoal`. Generate one condition for each chosen mode. Generators consume the current observation and original global task in the trained formats. The policy receives only the selected fields. Condition IDs are bound to their GUI session and attempt; refreshing a modality invalidates its previous ID. Changing the subset requires `retry` and a new attempt. Semantic labels conflicting with the active letter cannot execute.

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

The native robot uses local EAI memory, initially empty, rather than importing LIBERO/Franka action recipes. Set `--memory-dir` to a shared EAI corpus if desired. Operator-selected live execution still uses the GUI's existing mode and controls; this migration does not automatically connect, reset or actuate hardware. The baseline on port 8003 remains independent.

Model-side options retain `--check-every` (`--verify-every` alias), `--max-chunks`, `--max-total-chunks`, `--fixed-modes`, `--foreact-host` and `--foreact-port`. `EAI_INFERENCE_DEVICE=cpu` keeps the GPU available for the baseline. Model checkpoints, native condition fields and action postprocessing are unchanged by this framework migration.

## Validation

Native RPent tests run with real upstream Planner/Toolkit/CLI classes and loopback transports; only the LLM, generators and hardware edges are faked:

```bash
export PYTHONPATH="$PWD:/home/agilex/agentic-openpi/packages/openpi-client/src"
.venv-rpent-eai/bin/python -m pip install pytest
.venv-rpent-eai/bin/python -m pytest -q examples/aloha_real/eai_harness/test_rpent.py

# Existing model-side regressions use the original model environment.
/home/agilex/agentic-openpi/.venv/bin/python -m pytest -q \
  examples/aloha_real/eai_harness/test_harness.py examples/aloha_real/eai_harness/test_events.py

# With conda aloha and ROS/catkin setup sourced, fake hardware only:
python -m unittest examples.aloha_real.eval_gui.harness_mode_test \
  examples.aloha_real.eval_gui.automatic_thinking_test examples.aloha_real.eval_gui.can_transport_test
```

The previous `Harness.infer`/JSON-agent loop and `serving.py` are retained for earlier replay tools and baseline comparisons, not started by the default launch scripts. The bridge reuses their tested attempt bookkeeping, native hint validation, prediction adapter and fresh-frame confirmation helpers with `agent=None`; it never calls `infer` or `ask`. Native tests explicitly fail if the legacy agent is invoked. Old geometric audit artifacts remain historical evidence and are unrelated to this runtime.

2026-12-01 validation: 23 native RPent integration tests, 46 original framework regressions and 26 ROS/GUI fake-I/O tests passed. An additional audit passed 20 distinct saved top-camera images through the native Toolkit and loopback RPC, checked delivered pixels and 4-to-2 chunk scheduling, and made zero real model API calls or robot commands. Reports and the resolved dependency list are under `logs/offline_main_events_rpent_20261201/`. The tested RPent environment is a clean editable checkout of the pinned revision; the setup script installs the same revision as a VCS dependency.

Offline/scripted tests do not establish real-agent visual accuracy, closed-loop recovery success, robot task SR or live latency. Those require a separately scheduled run with the configured real planner and robot.

# EAI reasoning harness

This branch adds an opt-in `eai_harness` GUI mode and a model-only WebSocket endpoint. The native evaluation runner owns robot transport. Astra chooses the current letter-level goal, a nonempty subset and its tools. Every attempt locks the subset. Refresh replaces contents within that subset. Retry opens a new attempt. The action policy and generators keep their trained weights.

## Deployment layout

The deployed GUI base is `aloha-real-robot-eval@3f4642d`. This worktree is `/home/agilex/workspace/xiahongyu/agentic-openpi-eai-harness`. The trained model code and checkpoints live in `/home/agilex/agentic-openpi`. The development and training checkout on 180 uses `openpi-RL@465dc3f`. The launcher imports the deployed policy loaders and retains the model repo’s cache and GPU lease. The existing automatic baseline uses port 8003. The harness uses 8004. When 8003 holds the 4090, use the CPU path for recorded-observation testing, or schedule the GPU for the harness separately.

| Tool | Native contract |
| --- | --- |
| Semantic, `subtask` | Final EAI Pali Subtask model. Its string is one of `construct letter 'E'`, `'A'`, `'I'` with the same prefix. |
| Spatial, `traj` | Final EAI Pali Traj with native constrained decoding. `traj_cot` has separate Left/Right paths in the top camera, paired location tokens and gripper events. |
| Visual, `subgoal` | The configured visual generator receives the current full-resolution top RGB and global task. Its predicted RGB becomes `subgoal_images["cam_high"]`. Legacy client names use `foreact`; those names do not establish the deployed model backbone. |
| Unified policy | Current three CHW camera views, native 14D state, original global prompt, and only selected fields. Uses the existing fourth image slot and mask. Returns 50 absolute 14D actions. The GUI keeps its configured execution horizon. |

`generate` and `refresh` use the loaded model instances. `check` presents source/current observations, text and the trajectory overlay to the **main agent**, without another checker-model call. The main agent directly inspects real images to assess progress, choose execution/refresh/retry, confirm letters and finish the task. No geometric letter detector, SAM, automatic no-progress detector or independent monitor agent is used. The original global task and native hint formats remain unchanged; a semantic E/A/I label conflicting with the active goal cannot reach the action model.

The protocol is `eai_harness_v2`; both server and GUI must use this revision. Metadata identifies `assessment_policy=main_visual_chunk_checkpoints`. At a checkpoint the main agent receives current camera images (full-resolution top view), the previous main-agent assessment image, the attempt-start image, task memory, hint revision and execution evidence. Completion needs explicit visual evidence and a second fresh camera observation with no intervening action. The main agent decides whether visibility is sufficient; no geometric visibility flag gates its judgment. Live final completion additionally requires fresh sensors, open grippers and settled joint feedback. Slow reasoning triggers resampling before action inference; generic full-image/state drift returns to the main agent without fitting letter geometry.

The action adapter `eai_right_open_20261127_v1` matches the active baseline's EAI-only right-gripper opening correction. Raw and postprocessed action chunks are both logged; the adapter never changes the other 13 dimensions. Existing 8003 source and services are not changed by this branch.

## Model and GUI entry points

Astra can use a configured chat-completions endpoint (`ASTRA_CHAT_URL`, `ASTRA_MODEL`, optional `ASTRA_API_KEY`), or `ASTRA_TRANSPORT=codex` and `ASTRA_MODEL=gpt-6.2-astra` on a host with an authenticated Codex CLI. Set these on the **server**. The first command starts the model listener only. The second selects the GUI mode in the existing robot/ROS environment.

```bash
bash scripts/start_eai_harness_server.sh
bash scripts/start_eai_harness_gui.sh --dry_run
```

The GUI launcher opens a disconnected window. In dry-run mode both the initial reset and predicted actions suppress command publication. Omit `--dry_run` for a scheduled live experiment. The native reset pose, gripper calibration and CAN fault stop apply to both EAI modes. The runner waits for foreground planning without issuing additional commands. The first chunk uses the same observation as planning. A pause, reset or operator replan invalidates pending actions.

When Astra runs on a workstation, use the same harness revision on both hosts. Create a private temporary file containing a random bridge token and place a copy on AgileX with mode 0600. The workstation needs Python, NumPy, Pillow and an authenticated Codex CLI. Example workstation commands in separate terminals:

```bash
python -m examples.aloha_real.eai_harness.astra_bridge --model gpt-6.2-astra --token-file "$BRIDGE_TOKEN_FILE"
ssh -NT -o ExitOnForwardFailure=yes -R 127.0.0.1:8127:127.0.0.1:8127 -J 10.1.119.72 agilex
```

On AgileX, point the HTTP client at this loopback forward. The optional CPU setting loads the native policy and both text generators on CPU and leaves the 4090 available to the baseline.

```bash
export ASTRA_CHAT_URL=http://127.0.0.1:8127/v1/chat/completions ASTRA_MODEL=gpt-6.2-astra
export ASTRA_API_KEY="$(cat "$BRIDGE_TOKEN_FILE")"
EAI_INFERENCE_DEVICE=cpu bash scripts/start_eai_harness_server.sh
```

The model root defaults to the deployed model repo. Set `EAI_MODEL_ROOT` and `EAI_MEMORY_DIR` to override. The visual client retains legacy `--foreact-host`/`--foreact-port` options (default `10.2.152.17:5118`). The current deployment is reported as FLUX; the earlier ForeAct implementation and these retained transport names should not be used to infer its backbone. This scheduling change does not migrate or reload visual generators. Service errors return tool feedback so Astra may retry or choose another subset on a new attempt.

For a matched fixed-subset control pass e.g. `--fixed-modes traj` or `--fixed-modes subtask traj subgoal`. This locks the allowed selection on every attempt and uses the same generators, checkpoint, main-agent assessment and execution path. Keep budgets and horizon equal and use separate fresh memory directories (or copies of one frozen starting memory) across compared conditions. Keep the saved original `eai_auto` mode available for replicating the historical baseline.

## Evidence and skills

SQLite stores the selected subset, source images, tool calls, latency, generated hints, predictions and verdicts. PNGs are content-addressed. Recall ranks prior attempts within the same task and execution mode by letter, camera similarity and joint state. Live, shadow and recorded evidence have separate namespaces. A successful attempt records the tried combination only.

The initial **main-agent checkpoint interval is four action chunks**. Set `--check-every N` to change the initial/fallback interval; `--verify-every N` remains a compatible alias. A chunk is one native prediction handed to the GUI for its configured execution horizon, not one action timestep or a fixed number of seconds. After the first four chunks, the next observation goes to the main agent before another chunk is issued. Ordinary gripper changes, image changes and stationary objects do not wake the agent between checkpoints.

The main agent can return, for example, `{"action":"execute","next_check_in_chunks":8,"assessment":{"status":"progressing","evidence":"The target stick is being transported toward the A region"}}`. This schedules the next assessment eight chunks after the inspected snapshot, including the chunk returned by this call. A positive integer overrides the interval for that continuation; invalid or omitted values use the configured initial interval. The runtime caps it at the remaining attempt budget. A new attempt resets the interval. `assessment_checkpoint` events record the observed frame and chunk counts; `choice` events retain the main agent's visual assessment and decision.

The main agent may request a fresh observation or a two-frame completion confirmation without issuing actions. Hint-goal contract errors and observation drift during a slow, paused planning call can request reassessment outside the routine schedule. Execution faults stop locally. There is no background semantic verifier. Default caps remain 64 chunks per attempt and 192 per session, including retries; these are engineering budgets, not success/failure criteria. At a cap, dispatch stops or the attempt times out without inventing a semantic failure. Main-agent `retry outcome=failed` needs current-frame evidence.

The GUI passes source/receive sensor ages, velocity validity, the CAN snapshot and a bounded trace of targets actually published to ROS with measured feedback. Publication is not a motor acknowledgement. Freshness/CAN checks remain local; a half-second window of genuinely published targets with flat feedback also stops dispatch for transport/feedback diagnosis. Merely unchanged query states do not constitute this fault. These checks remain active on every observation, including between main-agent checkpoints. The old `--scene-config` option and geometric/grasp/release candidate events have been removed.

Offline review can propose a bounded sequence of `check` and `refresh` calls and stores evidence with the proposal. Trial a candidate by passing `--trial-skill ID` to the model launcher. A reviewer can publish the version after checking an independently recorded successful live attempt that exercised that exact candidate. Held-out trials are still needed to measure a routing benefit.

```bash
python -m examples.aloha_real.eai_harness.review MEMORY_DIR propose ATTEMPT_ID
python -m examples.aloha_real.eai_harness.review MEMORY_DIR validate SKILL_ID VALIDATION_ATTEMPT_ID
```

## Deployment checks

The server suite runs with the model Python. The runner and CAN regressions run with the ROS/Qt environment from the GUI launcher. They use fake hardware.

```bash
/home/agilex/agentic-openpi/.venv/bin/python -m pytest -q examples/aloha_real/eai_harness/test_harness.py examples/aloha_real/eai_harness/test_events.py
python -m unittest examples.aloha_real.eval_gui.harness_mode_test examples.aloha_real.eval_gui.automatic_thinking_test examples.aloha_real.eval_gui.can_transport_test
```

2026-11-30 checkpoint-only validation: 46 model-side tests and 26 GUI/CAN fake-I/O tests passed. Logs are in `logs/offline_main_events_checkpoint_20261130/validation/`. `saved_image_replay.json` records checks with 20 distinct saved real top-camera images: scripted main-agent/fake-VLA execution assessed at chunks 0, 4 and 6 after changing the interval to 2. This validates scheduling and image delivery, not real-agent recognition, recovery or task success. It made zero real model API calls, native VLA inferences and robot commands.

## Training checkout replay checks

The former geometric observer and `offline_events` audit command have been removed. Historical reports under `logs/offline_main_events_20261130/` remain development evidence for the earlier implementation; their detector metrics do not describe the current visual-checkpoint policy. Regression tests use scripted main-agent decisions to verify scheduling, visual evidence delivery, retries and fresh-frame completion. They do not measure the real agent's visual accuracy or task success. A prerecorded stream cannot demonstrate improved task success under changed actions.

Set `PYTHONPATH=$PWD/src:$PWD/packages/openpi-client/src:$PWD` in the original policy environment. Use its managed GPU launcher for the two checkpoint commands. The seven-subset check reads reference conditions solely to test the trained input contract. The rollout path uses logged automatic hints and their corresponding recorded video frames. Video frames are compressed GUI recordings. Subsequent observations follow the recorded trial irrespective of the newly selected action.

```bash
python -m examples.aloha_real.eai_harness.checkpoint_check DATASET ACTION_CHECKPOINT
python -m examples.aloha_real.eai_harness.rollout TRIAL_ARCHIVE OUTPUT_DIR 0 1
python -m examples.aloha_real.eai_harness.replay_plan OUTPUT_DIR/0 REPLAY_MEMORY SELECTION.json
python -m examples.aloha_real.eai_harness.replay_action OUTPUT_DIR/0 SELECTION.json ACTION_CHECKPOINT
python -m pytest -q examples/aloha_real/eai_harness/test_harness.py src/openpi/training/eai_thinking_dropout_test.py examples/aloha_real/eval_gui/eval_runner_tailrl_test.py
```

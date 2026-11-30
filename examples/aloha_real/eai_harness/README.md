# EAI reasoning harness

This branch adds an opt-in `eai_harness` GUI mode and a model-only WebSocket endpoint. The native evaluation runner owns robot transport. Astra chooses the current letter-level goal, a nonempty subset and its tools. Every attempt locks the subset. Refresh replaces contents within that subset. Retry opens a new attempt. The action policy and generators keep their trained weights.

## Deployment layout

The deployed GUI base is `aloha-real-robot-eval@3f4642d`. This worktree is `/home/agilex/workspace/xiahongyu/agentic-openpi-eai-harness`. The trained model code and checkpoints live in `/home/agilex/agentic-openpi`. The development and training checkout on 180 uses `openpi-RL@465dc3f`. The launcher imports the deployed policy loaders and retains the model repo’s cache and GPU lease. The existing automatic baseline uses port 8003. The harness uses 8004. When 8003 holds the 4090, use the CPU path for recorded-observation testing, or schedule the GPU for the harness separately.

| Tool | Native contract |
| --- | --- |
| Semantic, `subtask` | Final EAI Pali Subtask model. Its string is one of `construct letter 'E'`, `'A'`, `'I'` with the same prefix. |
| Spatial, `traj` | Final EAI Pali Traj with native constrained decoding. `traj_cot` has separate Left/Right paths in the top camera, paired location tokens and gripper events. |
| Visual, `subgoal` | ForeAct receives the current full-resolution top RGB and global task. Its short-horizon RGB becomes `subgoal_images["cam_high"]`. |
| Unified policy | Current three CHW camera views, native 14D state, original global prompt, and only selected fields. Uses the existing fourth image slot and mask. Returns 50 absolute 14D actions. The GUI keeps its configured execution horizon. |

`generate` and `refresh` use the loaded model instances. `check` presents source/current observations, text and the trajectory overlay to the **main agent**, without another checker-model call. Programmatic observers return line hypotheses, per-stroke geometric candidates and manipulation checkpoints. The main agent alone chooses execution, refresh, retry, letter completion and final task completion. Geometry/occlusion cannot independently close an attempt. The original global task and native hint formats remain unchanged; a semantic E/A/I label conflicting with the active goal cannot reach the action model.

The protocol is now `eai_harness_v2`; both server and GUI must use this revision. The main context includes task memory, event history, current imagery, hint revision and execution evidence. Completion needs explicit visual evidence, a second fresh camera observation with no intervening action, and for live final completion fresh sensors, open grippers and a settled joint observation. Slow main-agent reasoning triggers resampling before action inference. A changed scene returns to the main agent.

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

The model root defaults to the deployed model repo. Set `EAI_MODEL_ROOT` and `EAI_MEMORY_DIR` to override. The lab ForeAct endpoint is `10.2.152.17:5118` with the original 5090 deployment at `/media/raid/workspace/xiahongyu/transfer_from_liyan/foreact_2/scripts/serve_eai_foreact.py` and `checkpoints/checkpoint-7510`. The server options `--foreact-host` and `--foreact-port` select a confirmed active service. ForeAct errors return tool feedback so Astra may retry or choose another subset on a new attempt.

For a matched fixed-subset control pass e.g. `--fixed-modes traj` or `--fixed-modes subtask traj subgoal`. This locks the allowed selection on every attempt and uses the same generators, checkpoint, verifier and execution path. Keep budgets and horizon equal and use separate fresh memory directories (or copies of one frozen starting memory) across compared conditions. Keep the saved original `eai_auto` mode available for replicating the historical baseline.

## Evidence and skills

SQLite stores the selected subset, source images, tool calls, latency, generated hints, predictions and verdicts. PNGs are content-addressed. Recall ranks prior attempts within the same task and execution mode by letter, camera similarity and joint state. Live, shadow and recorded evidence have separate namespaces. A successful attempt records the tried combination only.

The first **main-agent checkpoint** starts after four chunks (`--verify-every` retains its CLI name). Candidate events can wake it sooner. `execute` can set `next_check_in_chunks`; the interval is capped at the remaining budget. There is no background verifier-model worker and no independent semantic verdict. Default caps are 64 predicted chunks per attempt and 192 per session, including retries; these are engineering budgets, not calibrated success/failure criteria. At a cap, dispatch stops or the attempt times out without inventing a semantic failure. Main-agent `retry outcome=failed` needs current-frame evidence. Hardware faults stay interruptions.

The GUI passes source/receive sensor ages, velocity validity, the CAN snapshot and a bounded trace of targets actually published to ROS with measured feedback. Publication is not a motor acknowledgement. Freshness/CAN checks remain local; a half-second window of genuinely published targets with flat feedback also stops dispatch for transport/feedback diagnosis. Merely unchanged query states do not constitute this fault. Release/grasp events only request inspection; they never assert contact or placement success.

`SceneConfig` defaults to the recorded scene4-1 tabletop ROI. Pass `--scene-config JSON` to review/calibrate it for another layout. Segment identities are image-line hypotheses, not guaranteed physical-stick identities. Missing geometry means **not confirmed**, not failed. Near-vertical or deformed A crossbars can be recognized by the main agent even when this conservative geometry does not confirm them. The observer cannot authorize task completion.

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

## Training checkout replay checks

For the already recorded real-robot videos (CPU only, no ROS, policy inference or model API calls), use a fresh output directory:

```bash
PYTHONPATH="$PWD:/home/agilex/agentic-openpi/packages/openpi-client/src" \
 /home/agilex/agentic-openpi/.venv/bin/python -m examples.aloha_real.eai_harness.offline_events \
 /home/agilex/agentic-openpi/logs/eai_doubao_eval_stats.json logs/offline_main_events_audit
```

The audit decodes each matched top-camera video, records source frame/time for events, compares conservative final geometric candidates against the historical Doubao end labels, and saves source hashes/configuration. Those labels are weak references. Older VLA-input logs lack per-publication receipt telemetry, so the audit cannot validate tracking/contact faults and never fabricates that evidence. Main-agent ownership/confirmation is tested with scripted decisions separately. A prerecorded stream cannot demonstrate improved task success under changed actions.

### 2026-11-30 retrospective validation

The finalized run is `logs/offline_main_events_20261130/full_03/report.json`: 20 distinct recorded trials, 101,590 decoded frames, and 6,783 samples at 2 Hz. Source matching uses execution counts before timestamps (maximum difference one published-step counter), because a slow Finish judge can return after the next trial starts. `full_01` is superseded for its timestamp-only alignment; earlier runs remain as development evidence.

All 20 Finish frames were observable. Geometry proposed a full EAI in 5 of the 16 historically positive Finish frames and none of the 4 negative frames (9/20 agreement with the weak reference; 11 positive frames unconfirmed). This conservative geometry is **not a standalone completion detector**. Slanted/deformed crossbars and connected strokes still require the main agent to inspect real images. Candidates cannot commit success or failure.

The sampled videos produced 147 letter candidates, 207 release checkpoints, 168 grasp checkpoints, 74 placement-review candidates, 440 uncertain-visibility notices and 22 task candidates. These are candidate/checkpoint counts, not contact truth or counted successful operations. The replay has no main-confirmed stroke ledger, so protected-stroke changes are checked with annotated-state unit tests rather than claimed as video-validated events.

40 model-side tests and 26 ROS/GUI fake-I/O tests pass, including main-only decisions, fresh-frame/settling confirmation, stale-plan resampling, semantic-goal conflicts, CAN stop behavior, sensor ages, tracking evidence and exact parity with the baseline gripper adapter. Validation logs are in `logs/offline_main_events_20261130/validation/`. The audit made zero policy inferences, model API calls and robot commands. It is a retrospective development check, not held-out performance or a real-VLM routing evaluation.

Set `PYTHONPATH=$PWD/src:$PWD/packages/openpi-client/src:$PWD` in the original policy environment. Use its managed GPU launcher for the two checkpoint commands. The seven-subset check reads reference conditions solely to test the trained input contract. The rollout path uses logged automatic hints and their corresponding recorded video frames. Video frames are compressed GUI recordings. Subsequent observations follow the recorded trial irrespective of the newly selected action.

```bash
python -m examples.aloha_real.eai_harness.checkpoint_check DATASET ACTION_CHECKPOINT
python -m examples.aloha_real.eai_harness.rollout TRIAL_ARCHIVE OUTPUT_DIR 0 1
python -m examples.aloha_real.eai_harness.replay_plan OUTPUT_DIR/0 REPLAY_MEMORY SELECTION.json
python -m examples.aloha_real.eai_harness.replay_action OUTPUT_DIR/0 SELECTION.json ACTION_CHECKPOINT
python -m pytest -q examples/aloha_real/eai_harness/test_harness.py src/openpi/training/eai_thinking_dropout_test.py examples/aloha_real/eval_gui/eval_runner_tailrl_test.py
```

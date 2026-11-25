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

`generate` and `refresh` use the loaded model instances. `check` presents source/current observations, text, trajectory overlay and goal image when present. A content check is requested by the planner or a skill, including when several modalities are present. With a subgoal, it records next-step usefulness, unexplained changes in black-stick inventory and preservation of established strokes. Occlusion can yield an uncertain result. Format checks run at the packing boundary. A separate verifier call reads before/after images and joint evidence. The planner receives its verdict and can change its next tool call.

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

The first progress check starts after four chunks (configurable with `--verify-every`), with a default 16-chunk attempt budget. While a progress check runs in a background worker the action policy continues with the locked hints. The worker sees a camera snapshot, joint evidence, previous checks and similar past attempts including their check schedules. Astra proposes `next_check_in_chunks` counted from the observed chunk; the harness caps it at the remaining budget and uses the initial interval if the value is invalid. A result that arrives past its proposed deadline can trigger a check at the current chunk boundary. The next boundary consumes available results. On a delayed terminal verdict or at the hard budget, motion waits for a verdict grounded in the observation already at that boundary. A finished task still requires its final verifier verdict. Reset, retry and a change in conditioning retire outstanding checks. The per-arm flat-feedback heuristic is an initial engineering setting. A live transport suspicion interrupts the attempt. It does not create a failed modality label. The original robot transport diagnostics still apply.

Offline review can propose a bounded sequence of `check` and `refresh` calls and stores evidence with the proposal. Trial a candidate by passing `--trial-skill ID` to the model launcher. A reviewer can publish the version after checking an independently recorded successful live attempt that exercised that exact candidate. Held-out trials are still needed to measure a routing benefit.

```bash
python -m examples.aloha_real.eai_harness.review MEMORY_DIR propose ATTEMPT_ID
python -m examples.aloha_real.eai_harness.review MEMORY_DIR validate SKILL_ID VALIDATION_ATTEMPT_ID
```

## Deployment checks

The server suite runs with the model Python. The runner and CAN regressions run with the ROS/Qt environment from the GUI launcher. They use fake hardware.

```bash
/home/agilex/agentic-openpi/.venv/bin/python -m pytest -q examples/aloha_real/eai_harness/test_harness.py
python -m unittest examples.aloha_real.eval_gui.harness_mode_test examples.aloha_real.eval_gui.automatic_thinking_test examples.aloha_real.eval_gui.can_transport_test
```

## Training checkout replay checks

Set `PYTHONPATH=$PWD/src:$PWD/packages/openpi-client/src:$PWD` in the original policy environment. Use its managed GPU launcher for the two checkpoint commands. The seven-subset check reads reference conditions solely to test the trained input contract. The rollout path uses logged automatic hints and their corresponding recorded video frames. Video frames are compressed GUI recordings. Subsequent observations follow the recorded trial irrespective of the newly selected action.

```bash
python -m examples.aloha_real.eai_harness.checkpoint_check DATASET ACTION_CHECKPOINT
python -m examples.aloha_real.eai_harness.rollout TRIAL_ARCHIVE OUTPUT_DIR 0 1
python -m examples.aloha_real.eai_harness.replay_plan OUTPUT_DIR/0 REPLAY_MEMORY SELECTION.json
python -m examples.aloha_real.eai_harness.replay_action OUTPUT_DIR/0 SELECTION.json ACTION_CHECKPOINT
python -m pytest -q examples/aloha_real/eai_harness/test_harness.py src/openpi/training/eai_thinking_dropout_test.py examples/aloha_real/eval_gui/eval_runner_tailrl_test.py
```

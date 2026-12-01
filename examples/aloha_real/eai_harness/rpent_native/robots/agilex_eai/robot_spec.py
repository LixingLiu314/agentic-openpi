"""Native RPent RobotSpec for an externally owned AgileX GUI/model service."""

from datetime import datetime
from pathlib import Path
import uuid

from rpent.memory import MemoryManager
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig

from .client import EaiClient
from .prompt_bundle import system_prompt, user_prompt

TASK = 'Construct the letters "EAI" using sticks'


def _add_args(parser, use_dashboard):
    parser.add_argument("--env-endpoint", default="http://127.0.0.1:8005")
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--experience-mode", choices=("learn", "frozen", "off"), default="learn")


def _parse(args):
    output = Path(
        args.output_dir
        or Path.cwd()
        / "logs/eai_rpent"
        / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
    ).resolve()
    return RunConfig(
        recipe_tag="agilex_eai",
        output_dir=output,
        prompt_vars=dict(
            instruction=args.task, output_dir=str(output), experience_mode=args.experience_mode
        ),
        task_desc=dict(
            task=args.task,
            runtime="native_rpent",
            environment_success="not_exposed",
            experience_mode=args.experience_mode,
        ),
    )


def _validate(args):
    EaiClient(args.env_endpoint)
    if args.mcp_config is not None:
        raise ValueError(
            "The EAI integration exposes only its registered model and bookkeeping tools"
        )
    if args.dashboard:
        raise ValueError(
            "Use the existing AgileX evaluation GUI; RPent Dashboard controls are not connected"
        )


def _prepare_memory(args, config):
    if args.memory_profile != "local":
        raise ValueError("Use --memory-profile local with an EAI-specific memory directory")
    root = Path(args.memory_dir or Path.cwd() / "logs/eai_rpent/memory").resolve()
    if args.experience_mode != "frozen":
        for name in ("global", "task-family", "task-specific"):
            (root / name).mkdir(parents=True, exist_ok=True)
    config.prompt_vars["memory_dir"] = str(root)


def _init(args, output_dir, dashboard_events, components):
    client = EaiClient(args.env_endpoint)
    client.health()
    # Both model server and robot GUI are borrowed endpoints, never spawned/stopped here.
    return [], dict(client=client)


def get_robot_spec():
    return RobotSpec(
        name="agilex_eai",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=_add_args,
        parse_config=_parse,
        init_runtime=_init,
        validate_args=_validate,
        prepare_memory=_prepare_memory,
        is_real_robot=True,
        resolve_dashboard=lambda args: {"external_env": True},
    )


def get_toolkit(*, runtime_kwargs, dashboard_events, config):
    from .toolkit import AgilexEaiToolkit

    toolkit = AgilexEaiToolkit(
        client=runtime_kwargs["client"],
        output_dir=config.output_dir,
        dashboard_events=dashboard_events,
        memory=MemoryManager(config.prompt_vars["memory_dir"]),
        experience_mode=config.prompt_vars["experience_mode"],
    )
    if toolkit.state.latest_record().state["task"] != config.prompt_vars["instruction"]:
        toolkit.close()
        raise ValueError("Connected GUI task does not match the configured original task")
    return toolkit

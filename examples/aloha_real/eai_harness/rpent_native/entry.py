"""Extend robot discovery, then run RPent's native CLI and planner loop."""

from pathlib import Path
import sys


def verify_runtime():
    """Reject unpinned RPent code before starting its CLI or connecting services."""
    import json
    import subprocess
    from importlib.metadata import distribution
    from urllib.parse import unquote, urlsplit

    from . import RPENT_REVISION

    source = json.loads(distribution("rpent").read_text("direct_url.json") or "{}")
    revision = source.get("vcs_info", {}).get("commit_id")
    if revision is None and source.get("dir_info", {}).get("editable"):
        root = Path(unquote(urlsplit(source["url"]).path))
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        if subprocess.run(["git", "-C", str(root), "diff", "--quiet"]).returncode:
            raise RuntimeError("The editable RPent checkout has tracked modifications")
    if revision != RPENT_REVISION:
        raise RuntimeError("Install the pinned RPent requirements before starting the EAI planner")


def register_robot():
    """Add the external robot namespace without modifying installed RPent."""
    extension = Path(__file__).parent
    try:
        import robots
    except ModuleNotFoundError as exc:
        if exc.name != "robots":
            raise
        sys.path.insert(0, str(extension))
        import robots
    location = str(extension / "robots")
    if location not in robots.__path__:
        robots.__path__.append(location)


def main():
    verify_runtime()
    register_robot()
    from rpent.cli.main import main as native_main

    return native_main()


if __name__ == "__main__":
    raise SystemExit(main())

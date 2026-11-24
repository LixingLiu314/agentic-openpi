"""Optional model transport for a signed-in Astra Codex runtime on the planner host."""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from PIL import Image
from .tools import rgb


class CodexAstra:
    def __init__(self, model):
        self.model = model

    def ask(self, instruction, evidence, images):
        exe = shutil.which("codex")
        if not exe:
            raise RuntimeError("codex executable missing")
        with TemporaryDirectory(prefix="eai-astra-") as work:
            root = Path(work)
            out = root / "response.json"
            args = [
                exe,
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--model",
                self.model,
                "--output-last-message",
                str(out),
            ]
            for i, image in enumerate(images.values()):
                path = root / f"view-{i}.jpg"
                thumb = Image.fromarray(rgb(image))
                thumb.thumbnail((640, 480))
                thumb.save(path, quality=90)
                args += ["--image", str(path)]
            contents = {"instruction": instruction, "evidence": evidence, "attached_images_in_order": list(images)}
            prompt = (
                "Answer as a robot reasoning module. Use only supplied evidence. Do not invoke tools. "
                "Return exactly one JSON object without markdown.\n" + json.dumps(contents, ensure_ascii=False)
            )
            proc = subprocess.run(
                args + ["-"],
                input=prompt,
                text=True,
                encoding="utf-8",
                cwd=root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=150,
            )
            if proc.returncode:
                raise RuntimeError("Astra Codex inference failed (exit %d)" % proc.returncode)
            result = json.loads(out.read_text(encoding="utf-8-sig"))
            if not isinstance(result, dict):
                raise ValueError("Expected a JSON object")
            return result

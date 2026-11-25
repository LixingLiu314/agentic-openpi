"""Loopback chat-completions adapter for an authenticated Astra workstation."""

import argparse
import base64
import hmac
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
from .agent import PLANNER, CHECK, VERIFY, REVIEW
from .astra_cli import CodexAstra


def unpack(body, model):
    if body["model"] != model:
        raise ValueError("Unknown model")
    system, user = body["messages"]
    roles = {v + " Return a single JSON object.": v for v in (PLANNER, CHECK, VERIFY, REVIEW)}
    if system["role"] != "system" or user["role"] != "user":
        raise ValueError("Unexpected message roles")
    instruction = roles[system["content"]]
    content = user["content"]
    if content[0]["type"] != "text" or len(content) % 2 != 1 or len(content) > 23:
        raise ValueError("Invalid evidence")
    evidence = json.loads(content[0]["text"])
    views = {}
    for label, part in zip(content[1::2], content[2::2]):
        if label["type"] != "text" or part["type"] != "image_url":
            raise ValueError("Expected named JPEG evidence")
        header, data = part["image_url"]["url"].split(",", 1)
        if header != "data:image/jpeg;base64":
            raise ValueError("Expected a JPEG")
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as im:
            if im.format != "JPEG" or im.width > 640 or im.height > 480:
                raise ValueError("Unexpected image dimensions")
            views[label["text"]] = np.array(im.convert("RGB"))
    return instruction, evidence, views


def serve(model, token, port):
    if len(token) < 32:
        raise ValueError("Use a random bridge token of at least 32 characters")
    agent = CodexAstra(model)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied, "Bearer " + token):
                return self.send_error(403)
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 8 * 1024 * 1024:
                    return self.send_error(413)
                args = unpack(json.loads(self.rfile.read(length)), model)
            except (ValueError, TypeError, IndexError, KeyError, OSError):
                return self.send_error(400, "Invalid harness request")
            try:
                value = agent.ask(*args)
            except Exception:
                return self.send_error(502, "Astra inference failed")
            result = json.dumps({"choices": [{"message": {"content": json.dumps(value)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8127)
    options = parser.parse_args()
    serve(options.model, options.token_file.read_text(encoding="utf-8-sig").strip(), options.port)

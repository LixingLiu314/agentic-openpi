"""Session-bound client for the existing model/GUI process boundary."""

from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import uuid

from openpi_client import msgpack_numpy
from examples.aloha_real.eai_harness.protocol import RPENT_BRIDGE_PROTOCOL


class EaiClient:
    def __init__(self, endpoint: str, timeout: float = 200):
        parsed = urlsplit(endpoint)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Use a loopback HTTP endpoint; forward remote connections over SSH")
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.session = None
        self.planner = uuid.uuid4().hex

    def health(self):
        with urlopen(self.endpoint + "/healthz", timeout=10) as response:
            result = msgpack_numpy.unpackb(response.read())
        if result.get("protocol") != RPENT_BRIDGE_PROTOCOL:
            raise ValueError("Endpoint is not the native RPent EAI bridge")
        return result

    def call(self, method: str, **params):
        payload = dict(method=method, params=params, session=self.session, planner=self.planner)
        request = Request(
            self.endpoint + "/call",
            data=msgpack_numpy.Packer().pack(payload),
            headers={"Content-Type": "application/msgpack"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            result = msgpack_numpy.unpackb(response.read())
        if result.get("error"):
            raise RuntimeError(result["error"])
        if self.session is None:
            self.session = result["session"]
        elif result["session"] != self.session:
            raise RuntimeError("GUI session changed; start a new RPent run")
        return result

    def abort(self):
        if self.session is not None:
            return self.call("abort")
